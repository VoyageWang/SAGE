"""SubAgent: executes a single subtask using code_interpreter in an independent context."""

import json
import os
import re

from PIL import Image as PILImage

from sage.components import component_menu
from sage.orchestration.actions import worker_action
from sage.orchestration.conversation import SubtaskConversation
from sage.orchestration.protocol import ICMTPackage, SubTaskResult
from sage.orchestration.prompts import (
    SUBAGENT_BASE_PROMPT,
    SUBAGENT_TOOL_SECTION,
    SUBAGENT_COMPONENT_SECTION,
    SUBAGENT_SKILL_SECTION,
    SUBAGENT_EVIDENCE_CONTRACT,
    SUBAGENT_INSTRUCTIONS,
    SUBAGENT_USER_FORMAT_REMINDER,
)
from sage.runtime.api import call_vision_api, prepare_final_turn_request
from sage.runtime.images import pil_to_base64_data_uri
from sage.runtime.workspace import WorkerWorkspace
from sage.settings import preserve_thinking, runtime_setting

_workspace = WorkerWorkspace()


def clear_workspace():
    """Release transient files after all delegations for one question finish."""
    _workspace.clear_outputs()


def _build_tools_schema():
    """Build OpenAI function calling schema for code_interpreter only."""
    from sage.runtime.schema import build_openai_tools_schema
    return build_openai_tools_schema(["code_interpreter"])


def _normalize_code(code: str) -> set:
    """Extract a structural token set from code, ignoring numeric literals and comments."""
    lines = [l for l in code.split('\n') if l.strip() and not l.strip().startswith('#')]
    normalized = re.sub(r'\b\d+\b', 'NUM', '\n'.join(lines))
    tokens = set(re.findall(r'[a-zA-Z_]\w*', normalized))
    return tokens


def _extract_crop_coords(code: str) -> list:
    """Extract crop bounding box coordinates from code. Returns list of (x1,y1,x2,y2) tuples."""
    coords = []
    for m in re.finditer(r'\.crop\(\s*\(([^)]+)\)', code):
        nums = re.findall(r'\b\d+(?:\.\d+)?\b', m.group(1))
        if len(nums) >= 4:
            try:
                coords.append(tuple(float(n) for n in nums[:4]))
            except ValueError:
                continue
    return coords


def _is_progressive_crop(recent_codes: list) -> bool:
    """Check if recent crops are progressively zooming in (area strictly shrinking)."""
    areas = []
    for code in recent_codes[-3:]:
        for (x1, y1, x2, y2) in _extract_crop_coords(code):
            areas.append(abs(x2 - x1) * abs(y2 - y1))
    if len(areas) < 2:
        return False
    return all(areas[i] > areas[i + 1] for i in range(len(areas) - 1))


def _codes_are_repetitive(recent_codes: list, threshold: float = 0.75) -> bool:
    """Check if the last 3 code snippets are truly repetitive (not progressive zoom)."""
    if len(recent_codes) < 3:
        return False
    if _is_progressive_crop(recent_codes):
        return False
    last3 = [_normalize_code(c) for c in recent_codes[-3:]]
    for i in range(len(last3)):
        for j in range(i + 1, len(last3)):
            a, b = last3[i], last3[j]
            if not a or not b:
                continue
            jaccard = len(a & b) / len(a | b)
            if jaccard < threshold:
                return False
    return True


def _repetition_feedback_message(force_answer: bool = False) -> str:
    """System feedback for repetitive code loops."""
    if force_answer:
        return (
            "[System] You are still repeating nearly identical tool code or visual operations. Do NOT call more tools. "
            "Provide your final subtask result NOW using <answer>...</answer> tags. "
            "Use exactly one fixed format: final: FOUND | answer: <observation> | evidence: <visual reason>, final: NOT_FOUND | answer: not found | evidence: searched <where>, or final: UNCERTAIN | answer: <best observation or unknown> | evidence: <why insufficient>. Do not return A/B/C/D unless the delegated instruction explicitly asks you to map to options."
        )
    return (
        "[System] You appear to be repeating nearly identical tool code or visual operations. On your next turn, change strategy "
        "(for example, use a different tool action, component, evidence source, parameters, comparison method, or stop and answer if the current evidence is sufficient). "
        "If you still cannot obtain reliable evidence, use final: UNCERTAIN with the best visible observation or unknown and explain why evidence is insufficient."
    )


def _looks_like_tool_call_attempt(text: str) -> bool:
    """Return True when a malformed response appears to be a tool-call attempt."""
    if not isinstance(text, str):
        return False
    lower = text.lower()
    return "<tool_call" in lower or "code_interpreter" in lower or "tool_call" in lower


def _answer_contract_status(answer: str) -> str:
    """Extract FOUND / NOT_FOUND / UNCERTAIN from the compact SubAgent answer contract."""
    if not isinstance(answer, str):
        return ""
    match = re.match(r"\s*final:\s*([A-Za-z_]+)\b", answer, re.IGNORECASE)
    return match.group(1).upper() if match else ""


_MINIMAL_CROP_TOOL_CALL = (
    '<tool_call>{"name":"code_interpreter","arguments":{"code":'
    '"from components.text_reader import zoom_and_show; enlarged = zoom_and_show(image, (100, 100, 900, 900))"'
    '}}</tool_call>'
)


def _forced_uncertain_answer(reason: str) -> str:
    """Canonical inconclusive answer used only to close invalid final-turn protocol."""
    reason = (reason or "no reliable valid final response was produced").strip()
    return f"final: UNCERTAIN | answer: unknown | evidence: {reason}"


def _append_protocol_closure(conversation: SubtaskConversation, reason: str, final_answer: str) -> None:
    """Close a final-turn protocol failure with an explicit system intervention.

    This avoids saving a trajectory that ends with a correction prompt but no
    following assistant response.
    """
    _append_user_feedback(
        conversation.messages,
        (
            "[System] Invalid final-turn SubAgent protocol. "
            f"{reason} Closing this subtask with a canonical UNCERTAIN answer."
        ),
    )
    forced = f"<answer>{final_answer}</answer>"
    conversation.messages.append({"role": "assistant", "content": forced})
    conversation.transcript.append({"role": "assistant", "content": forced})


def _format_error_feedback(error: str, response_text: str, tool_calls_executed: int, is_final_turn: bool) -> str:
    """Build turn-aware format correction feedback for SubAgent outputs."""
    attempted_tool = _looks_like_tool_call_attempt(response_text)
    if is_final_turn:
        if tool_calls_executed > 0:
            return (
                f"[System] Invalid final-turn output format: {error}. Do NOT call more tools. "
                "Use the tool observations already available and respond with exactly one <answer>...</answer> tag. "
                "Use final: FOUND only if the observed evidence identifies the target; otherwise use final: UNCERTAIN with the best visible observation."
            )
        return (
            f"[System] Invalid final-turn output format: {error}. Do NOT call tools on the final turn. "
            "Because no successful tool observation is available, do NOT claim final: FOUND. "
            "Respond with exactly <answer>final: UNCERTAIN | answer: unknown | evidence: no reliable tool observation was obtained</answer>."
        )

    if attempted_tool:
        return (
            f"[System] Invalid tool_call format: {error}. You attempted to call code_interpreter. "
            "Re-emit exactly one corrected textual tool call and nothing else. "
            f"Use a short public-component call like: {_MINIMAL_CROP_TOOL_CALL}. "
            "Do not answer yet. Do not include <answer>. Keep code as one JSON string; no real newlines, markdown, trailing commas, or extra text after </tool_call>."
        )

    if tool_calls_executed > 0:
        return (
            f"[System] Invalid output format: {error}. Use exactly one canonical response. "
            "If the existing tool evidence is sufficient, answer with <answer>final: FOUND | answer: <observation> | evidence: <visual reason></answer>. "
            "If more evidence is needed, call code_interpreter with exactly one textual <tool_call>...</tool_call>."
        )

    return (
        f"[System] Invalid output format: {error}. Use exactly one canonical response. "
        "For tool use, adapt this minimal crop/read format: "
        f"{_MINIMAL_CROP_TOOL_CALL}. "
        "If you can answer directly from a clearly visible full-image observation, use <answer>final: FOUND | answer: <observation> | evidence: <visual reason></answer>; otherwise inspect with code_interpreter first."
    )


def _found_after_format_without_tool_feedback(is_final_turn: bool) -> str:
    """Reject format-repair paths that jump to FOUND without a successful tool observation."""
    if is_final_turn:
        return (
            "[System] You repaired the format by claiming final: FOUND, but no successful tool observation exists after the format error. "
            "Do not mark FOUND without reliable evidence. Respond with exactly "
            "<answer>final: UNCERTAIN | answer: unknown | evidence: no reliable tool observation was obtained</answer>."
        )
    return (
        "[System] You repaired the format by jumping to final: FOUND, but no successful code_interpreter observation exists after the format error. "
        "Use exactly one corrected <tool_call>...</tool_call> to inspect the image. Do not answer yet unless the next turn is final."
    )


def _parse_answer_contract(answer: str) -> dict:
    """Extract optional Evidence Contract fields from a SubAgent final answer."""
    if not isinstance(answer, str) or not answer.strip():
        return {}

    fields = {}
    current_key = None
    for raw_line in answer.strip().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = re.match(r"^(final|answer|evidence|locations?)\s*:\s*(.*)$", line, re.IGNORECASE)
        if m:
            key = m.group(1).lower()
            if key == "location":
                key = "locations"
            fields[key] = m.group(2).strip()
            current_key = key
        elif current_key:
            fields[current_key] = (fields[current_key] + " " + line).strip()

    # Also support compact one-line answers such as:
    # final: FOUND | answer: blue | evidence: ... | locations: ...
    if len(fields) <= 1 and "|" in answer:
        for part in answer.split("|"):
            m = re.match(r"\s*(final|answer|evidence|locations?)\s*:\s*(.*?)\s*$", part, re.IGNORECASE)
            if m:
                key = m.group(1).lower()
                if key == "location":
                    key = "locations"
                fields[key] = m.group(2).strip()

    if not fields:
        fields["final"] = answer.strip()
    return fields


def _classify_output_status(answer: str, structured: dict, error_msg: str | None) -> tuple[bool, str, str]:
    """Classify SubAgent output status without judging evidence correctness."""
    if error_msg:
        if "format" in error_msg.lower():
            return False, "format_error", error_msg
        return False, "failed", error_msg
    if not isinstance(answer, str) or not answer.strip():
        return False, "no_answer", "empty_answer"

    final = str(structured.get("final") or "").strip()
    answer_field = str(structured.get("answer") or "").strip()
    evidence = str(structured.get("evidence") or "").strip()
    combined = f"{final} {answer_field} {evidence} {answer}".lower()
    inconclusive_markers = (
        "not found", "not_found", "not-found", "not visible", "cannot determine", "can't determine",
        "cannot see", "can't see", "unclear", "unknown", "unsure",
        "uncertain", "no clear", "not enough evidence", "unable to",
    )
    if any(marker in combined for marker in inconclusive_markers):
        return False, "inconclusive", "explicit_inconclusive_or_not_found"
    return True, "completed", "candidate_answer_returned"


def _append_user_feedback(history: list, content):
    """Append system feedback without consecutive user turns."""
    if history and history[-1].get("role") == "user":
        previous = history[-1].get("content", "")
        if isinstance(previous, str) and isinstance(content, str):
            history[-1]["content"] = previous.rstrip() + "\n\n" + content.lstrip()
            return
        if isinstance(previous, list) and isinstance(content, str):
            feedback = content if content.startswith("\n") else "\n\n" + content
            previous.append({"type": "text", "text": feedback})
            return
        if isinstance(previous, list) and isinstance(content, list):
            previous.extend(content)
            return
    history.append({"role": "user", "content": content})


def _build_system_prompt(package: ICMTPackage) -> str:
    """Dynamically assemble SubAgent system prompt based on tools, skill, and components."""
    parts = [SUBAGENT_BASE_PROMPT]

    # Tool section
    if "code_interpreter" in package.tools:
        parts.append(SUBAGENT_TOOL_SECTION)

    menu = component_menu(package.prompt_component_dirs or [])
    if menu:
        parts.append(SUBAGENT_COMPONENT_SECTION.format(component_list=menu))

    # Skill section
    if package.skill:
        parts.append(SUBAGENT_SKILL_SECTION.format(skill_content=package.skill))

    # Evidence contract and instructions are always last so they override loose skill output examples.
    parts.append(SUBAGENT_EVIDENCE_CONTRACT)
    parts.append(SUBAGENT_INSTRUCTIONS)

    return "".join(parts)


def _build_user_content(package: ICMTPackage) -> list:
    """Build the initial user message content (images + instruction + context)."""
    content = []
    # Add images
    image_info_parts = []
    for img_name, img in package.images.items():
        b64 = pil_to_base64_data_uri(img)
        content.append({"type": "image_url", "image_url": {"url": b64}})
        image_info_parts.append(f"- `{img_name}`: {img.size[0]}x{img.size[1]} pixels")
    # Add instruction + context + coordinate system note
    text_parts = []
    if image_info_parts:
        text_parts.append("Image info:\n" + "\n".join(image_info_parts))
        text_parts.append("COORDINATE SYSTEM: When specifying bounding boxes or regions, use 0-1000 normalized coordinates where (0,0)=top-left and (1000,1000)=bottom-right. The component functions handle pixel conversion internally.")
    if package.context:
        text_parts.append(f"Context: {package.context}")
    text_parts.append(f"Task: {package.instruction}")
    text_parts.append(SUBAGENT_USER_FORMAT_REMINDER)
    content.append({"type": "text", "text": "\n\n".join(text_parts)})
    return content


def _execute_tool_call(tool_name: str, parameters: dict, conversation: SubtaskConversation, save_dir: str) -> str:
    """Execute a tool call and return the result text. Updates conversation.images with produced images."""
    if tool_name != "code_interpreter":
        return f"Error: Tool '{tool_name}' is not available. Only code_interpreter is allowed."

    try:
        result = _workspace.execute(parameters, conversation.images, save_dir)
    except Exception as e:
        return f"Error executing code: {e}"

    # Process images from tool output
    if isinstance(result, str):
        # Extract markdown images from result: ![alt](path)
        img_pattern = re.compile(r'!\[([^\]]*)\]\(([^)]+)\)')
        for match in img_pattern.finditer(result):
            alt_text, img_path = match.group(1), match.group(2)
            if os.path.exists(img_path):
                try:
                    from PIL import Image
                    img = Image.open(img_path).convert("RGB")
                    # Generate a name
                    img_count = len([k for k in conversation.images if k.startswith("tool_image_")])
                    img_name = f"tool_image_{img_count + 1}"
                    conversation.images[img_name] = img
                except Exception:
                    pass
    return result if isinstance(result, str) else str(result)


def _strip_markdown_image_links(text: str) -> str:
    """Remove markdown image file links from text-only model/tool messages."""
    if not isinstance(text, str):
        return str(text)
    text = re.sub(r'!\[[^\]]*\]\([^\)]+\)', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()



def _serialize_subagent_history_content(content, image_names: list[str], image_counter: int) -> tuple[str, int]:
    """Serialize SubAgent API message content without normalizing model outputs."""
    if isinstance(content, str):
        return _strip_markdown_image_links(content), image_counter

    if isinstance(content, list):
        text_blob = "\n".join(
            item.get("text", "") for item in content
            if isinstance(item, dict) and item.get("type") == "text"
        )
        referenced_images = re.findall(r'<image=([^>]+)>', text_blob)
        ref_idx = 0
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "image_url":
                    if image_counter < len(image_names):
                        image_id = image_names[image_counter]
                    elif ref_idx < len(referenced_images):
                        image_id = referenced_images[ref_idx]
                        ref_idx += 1
                    else:
                        image_id = f"image_{image_counter}"
                    parts.append(f"<image={image_id}>")
                    image_counter += 1
                elif item.get("type") == "text":
                    parts.append(_strip_markdown_image_links(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(_strip_markdown_image_links(item))
        return "".join(parts), image_counter

    return _strip_markdown_image_links(str(content)), image_counter


def _add_tool_result_to_history(conversation: SubtaskConversation, tool_name: str, tool_call_id: str,
                                result_text: str, save_dir: str):
    """Add code_interpreter feedback to the model-visible conversation.

    The textual tool result and the visual tool output are separate modalities.
    Markdown image links in stdout are file paths, not image inputs, so strip
    them from text and send only the final produced image as an actual image_url.
    """
    new_images = []
    img_pattern = re.compile(r'!\[([^\]]*)\]\(([^)]+)\)')
    for match in img_pattern.finditer(result_text):
        alt_text = match.group(1)
        img_name = os.path.splitext(alt_text)[0] if alt_text else None
        if img_name and img_name in conversation.images:
            new_images.append((img_name, conversation.images[img_name]))

    text_result = _strip_markdown_image_links(result_text)
    if not text_result and new_images:
        text_result = "Tool produced an image output."
    wrapped = f"<tool_response>\n{text_result}\n</tool_response>"

    conversation.messages.append({
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": text_result,
    })
    conversation.transcript.append({
        "role": "tool",
        "content": wrapped,
    })

    if new_images:
        last_name, last_img = new_images[-1]
        b64 = pil_to_base64_data_uri(last_img)
        img_content = [
            {"type": "image_url", "image_url": {"url": b64}},
            {"type": "text", "text": "<tool_response>\nOutput image attached. Use this visual observation together with the tool text above.\n</tool_response>"},
        ]
        conversation.messages.append({"role": "user", "content": img_content})


class SubAgent:
    """Executes a subtask with code_interpreter in an independent context."""

    def __init__(self, default_model: str = None, default_endpoint: str = None,
                 default_sampling_params: dict = None, strict_output: bool = True,
                 max_retries: int | None = None,
                 preserve_assistant_thinking: bool | None = None):
        self.default_model = default_model or os.environ.get("REASONING_MODEL_NAME", "qwen3.5-9b")
        self.default_endpoint = default_endpoint or os.environ.get("REASONING_END_POINT", "http://localhost:8006/v1")
        self.default_sampling_params = default_sampling_params or {
            "temperature": 0.6, "top_p": 0.95, "max_tokens": 8192,
        }
        self.strict_output = strict_output
        self.max_retries = max_retries
        self.preserve_assistant_thinking = (
            preserve_thinking()
            if preserve_assistant_thinking is None
            else bool(preserve_assistant_thinking)
        )
        self._tools_schema = None

    @property
    def tools_schema(self):
        if self._tools_schema is None:
            self._tools_schema = _build_tools_schema()
        return self._tools_schema

    def execute(self, package: ICMTPackage, save_dir: str) -> SubTaskResult:
        """Execute a subtask and return the result."""
        os.makedirs(save_dir, exist_ok=True)

        model = package.model or self.default_model
        endpoint = package.endpoint or self.default_endpoint
        sampling_params = package.sampling_params or self.default_sampling_params
        max_turns = package.max_turns
        max_context_tokens = package.max_context_tokens or int(runtime_setting("SUBAGENT_MAX_CONTEXT_TOKENS", 65536))
        _workspace.mount(package.skill_component_dirs, replace=False)

        # Limit decoded pixels before handing an image to the kernel's PNG transport.
        MAX_PIXELS = 4096 * 4096
        safe_images = {}
        for name, img in package.images.items():
            w, h = img.size
            if w * h > MAX_PIXELS:
                scale = (MAX_PIXELS / (w * h)) ** 0.5
                new_w, new_h = int(w * scale), int(h * scale)
                img = img.resize((new_w, new_h), PILImage.LANCZOS)
                print(f"  [SubAgent] Resized {name}: {w}x{h} → {new_w}x{new_h}")
            safe_images[name] = img

        system_prompt = _build_system_prompt(package)
        user_content = _build_user_content(package)

        conversation = SubtaskConversation(
            images=safe_images,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            transcript=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": package.instruction},
            ],
        )

        icmt_info = {
            "instruction": package.instruction,
            "context": package.context,
            "model": model,
            "endpoint": endpoint,
            "tools": package.tools,
            "skill": package.skill,
            "max_turns": max_turns,
            "max_context_tokens": max_context_tokens,
        }
        with open(os.path.join(save_dir, "icmt_package.json"), "w", encoding="utf-8") as f:
            json.dump(icmt_info, f, indent=2, ensure_ascii=False)

        final_answer, error_msg = self._run_turns(
            conversation, save_dir, model, endpoint, sampling_params, max_turns, max_context_tokens
        )

        summary = final_answer if final_answer is not None else ""
        if final_answer is None:
            for msg in reversed(conversation.transcript):
                if msg["role"] == "assistant" and msg.get("content"):
                    summary = msg["content"][:500]
                    break

        # Earlier subtasks already have their own evidence files on disk.
        inherited_images = set(package.images)
        images_dir = os.path.join(save_dir, "images")
        os.makedirs(images_dir, exist_ok=True)
        for img_name, img in conversation.images.items():
            if img_name in inherited_images and img_name.startswith("tool_image_"):
                continue
            try:
                img.save(os.path.join(images_dir, f"{img_name}.jpg"), "JPEG")
            except Exception:
                try:
                    img.save(os.path.join(images_dir, f"{img_name}.png"))
                except Exception:
                    pass

        # Archive all local observations and return the last generated image to the planner.
        new_images_list = []
        evidence_images = {}
        own_tool_images = sorted(
            [k for k in conversation.images if k.startswith("tool_image_") and k not in inherited_images],
            key=lambda x: int(re.search(r'\d+', x).group()) if re.search(r'\d+', x) else 0,
        )
        if own_tool_images:
            last_img = own_tool_images[-1]
            img_path = os.path.join(images_dir, f"{last_img}.jpg")
            new_images_list.append({
                "image_id": last_img,
                "path": img_path,
                "description": "Final result image from subtask execution",
            })
            evidence_images[last_img] = conversation.images[last_img]

        self._save_subagent_history(conversation, package, save_dir)

        has_nonempty_answer = isinstance(final_answer, str) and bool(final_answer.strip())
        answer_contract = _parse_answer_contract(final_answer) if has_nonempty_answer else {}
        execution_success = has_nonempty_answer and error_msg is None
        semantic_success, evidence_status, status_reason = _classify_output_status(
            final_answer or "", answer_contract, error_msg
        )

        return SubTaskResult(
            task_id=0,
            instruction=package.instruction,
            answer=final_answer,
            summary=summary,
            success=semantic_success,
            error=error_msg,
            execution_success=execution_success,
            evidence_status=evidence_status,
            status_reason=status_reason,
            images_produced=evidence_images,
            turns_used=conversation.turn + 1,
            conversation_history=conversation.transcript,
            new_images=new_images_list,
            structured=answer_contract or ({"answer": final_answer} if has_nonempty_answer else {}),
            confidence=0.0,
            skill_used=package.skill[:80] if package.skill else None,
            requested_model=package.model_alias or package.model,
            resolved_model=model,
            endpoint=endpoint,
            model_cost=package.model_cost,
        )

    def _run_turns(
        self, conversation: SubtaskConversation, save_dir: str, model: str, endpoint: str,
        sampling_params: dict, max_turns: int, max_context_tokens: int,
    ) -> tuple[str | None, str | None]:
        """Advance one subtask until an answer, API failure or turn limit."""
        final_answer = None
        error_msg = None
        recent_codes = []  # for loop detection
        no_action_count = 0  # consecutive turns without code execution or answer
        repetition_warning_count = 0
        force_answer_next_turn = False
        format_error_count = 0
        tool_calls_executed = 0

        for turn in range(max_turns):
            conversation.turn = turn
            remaining = max_turns - turn

            context_len = conversation.estimated_context_tokens()
            approaching_limit = context_len > max_context_tokens * 0.75

            # Force answer on last turn or approaching token limit
            is_final_turn = force_answer_next_turn or remaining <= 1 or approaching_limit
            if is_final_turn:
                if approaching_limit and remaining > 1:
                    print(f"  [SubAgent] Context approaching limit ({context_len} est. tokens), forcing answer")
                if not force_answer_next_turn:
                    _append_user_feedback(conversation.messages, (
                        "[System] You MUST provide your final subtask result NOW using <answer>...</answer> tags. "
                        "Do NOT call any more tools. Use exactly one fixed format: "
                        "final: FOUND | answer: <observation> | evidence: <visual reason>, "
                        "final: NOT_FOUND | answer: not found | evidence: searched <where>, or "
                        "final: UNCERTAIN | answer: <best observation or unknown> | evidence: <why insufficient>. "
                        "Do not return A/B/C/D unless the delegated instruction explicitly asks you to map to options."
                    ))

            try:
                # The worker protocol encodes actions in the response text.
                request_history = conversation.messages
                request_sampling = sampling_params
                if is_final_turn:
                    request_history, request_sampling = prepare_final_turn_request(
                        conversation.messages,
                        sampling_params,
                        log_prefix="SubAgent",
                    )

                response = call_vision_api(
                    model,
                    request_history,
                    request_sampling,
                    max_retries=self.max_retries,
                    tools=None,
                    api_key=os.environ.get("REASONING_API_KEY", "dummy"),
                    retry_context_overflow=is_final_turn,
                    endpoint=endpoint,
                )
            except Exception as e:
                error_msg = f"API call failed: {e}"
                break

            if response is None:
                error_msg = "Empty response from model"
                print("[SubAgent LLM] Empty response (None) from API")
                break

            if isinstance(response, str) and not response.strip():
                error_msg = "Empty string response from model"
                print("[SubAgent LLM] Empty string response from API")
                break

            if isinstance(response, str) and response.startswith("Error:"):
                error_msg = response
                break

            response_text, native_calls = conversation.record_reply(response, self.preserve_assistant_thinking)
            # Keep rejected native calls in the trace so the next turn sees the correction.
            if native_calls:
                no_action_count += 1
                format_error_count += 1
                if is_final_turn:
                    final_answer = _forced_uncertain_answer(
                        "structured API tool call was produced instead of the required textual protocol"
                    )
                    _append_protocol_closure(
                        conversation,
                        "Structured API tool calls are not accepted on the final turn.",
                        final_answer,
                    )
                    break
                _append_user_feedback(
                    conversation.messages,
                    _format_error_feedback(
                        "structured API tool_calls are not accepted",
                        response_text or "code_interpreter",
                        tool_calls_executed,
                        is_final_turn,
                    ),
                )
                continue

            action, data = worker_action(response_text, strict=self.strict_output)
            if action == "error":
                print(f"  [SubAgent] Format error: {data}")
                no_action_count += 1
                format_error_count += 1
                if is_final_turn:
                    final_answer = _forced_uncertain_answer(
                        f"invalid final-turn output format ({data})"
                    )
                    _append_protocol_closure(
                        conversation,
                        f"Invalid final-turn output format: {data}.",
                        final_answer,
                    )
                    break
                _append_user_feedback(
                    conversation.messages,
                    _format_error_feedback(data, response_text, tool_calls_executed, is_final_turn),
                )
                continue
            if action == "answer":
                candidate_answer = data.strip() if isinstance(data, str) else data
                if (
                    format_error_count > 0
                    and tool_calls_executed == 0
                    and _answer_contract_status(candidate_answer) == "FOUND"
                ):
                    print("  [SubAgent] Rejecting FOUND after format repair without tool evidence")
                    no_action_count += 1
                    if is_final_turn:
                        final_answer = _forced_uncertain_answer(
                            "format repair claimed FOUND without a successful tool observation"
                        )
                        _append_protocol_closure(
                            conversation,
                            "Rejected final FOUND because no successful tool observation exists after format repair.",
                            final_answer,
                        )
                        break
                    _append_user_feedback(
                        conversation.messages,
                        _found_after_format_without_tool_feedback(is_final_turn),
                    )
                    continue
                final_answer = candidate_answer
                break

            if action == "function_call":
                tool_name = data["tool_name"]
                arguments = data["parameters"]
                # Saved trajectories distinguish object replies from plain text.
                call_id = f"call_{turn}_tc" if isinstance(response, dict) else f"call_{turn}"
                result_text = _execute_tool_call(tool_name, arguments, conversation, save_dir)
                _add_tool_result_to_history(conversation, tool_name, call_id, result_text, save_dir)
                recent_codes.append(arguments["code"])
                tool_calls_executed += 1
                no_action_count = 0
                if _codes_are_repetitive(recent_codes):
                    repetition_warning_count += 1
                    force_now = repetition_warning_count >= 2
                    if force_now:
                        print("  [SubAgent] Repetitive code persists, forcing final answer")
                        force_answer_next_turn = True
                    else:
                        print("  [SubAgent] Repetitive code detected, requiring strategy switch")
                    _append_user_feedback(
                        conversation.messages,
                        _repetition_feedback_message(force_answer=force_now),
                    )
                else:
                    repetition_warning_count = 0
                continue

            # Give untagged prose one more turn before issuing a format reminder.
            no_action_count += 1
            if no_action_count >= 2:
                print(f"  [SubAgent] No-action detected ({no_action_count} turns without code), forcing answer")
                if is_final_turn:
                    final_answer = _forced_uncertain_answer(
                        "final turn produced no valid tool call or final subtask answer"
                    )
                    _append_protocol_closure(
                        conversation,
                        "No valid action was produced on the final turn.",
                        final_answer,
                    )
                    break
                _append_user_feedback(conversation.messages, (
                    '[System] You must either call code_interpreter using exactly one textual '
                    f'{_MINIMAL_CROP_TOOL_CALL}, '
                    "or provide your final subtask result NOW using exactly one <answer>...</answer> tag. "
                    "Use exactly one fixed format: final: FOUND | answer: <observation> | evidence: <visual reason>, final: NOT_FOUND | answer: not found | evidence: searched <where>, or final: UNCERTAIN | answer: <best observation or unknown> | evidence: <why insufficient>. Do not return A/B/C/D unless the delegated instruction explicitly asks you to map to options."
                ))

        return final_answer, error_msg

    def _save_subagent_history(self, conversation: SubtaskConversation, package: ICMTPackage, save_dir: str):
        """Save the messages that reached the model, including corrections and tool evidence."""
        image_names = list(package.images.keys())
        image_counter = 0
        history = []

        for msg_idx, msg in enumerate(conversation.messages):
            role = msg.get("role", "")
            content, image_counter = _serialize_subagent_history_content(
                msg.get("content", ""),
                image_names=image_names,
                image_counter=image_counter,
            )

            entry = {"role": role, "content": content}
            if role == "assistant":
                reasoning = conversation.reasoning.get(msg_idx, msg.get("reasoning", ""))
                if reasoning:
                    entry["reasoning"] = reasoning
            if msg.get("tool_calls"):
                entry["tool_calls"] = msg.get("tool_calls")
            if msg.get("tool_call_id"):
                entry["tool_call_id"] = msg.get("tool_call_id")
            history.append(entry)

        metadata = {
            "history_schema": "model_visible_runtime",
            "assistant_reasoning": (
                "preserved_in_content_and_reasoning_field"
                if self.preserve_assistant_thinking
                else "stored_in_reasoning_field_not_content"
            ),
            "preserve_assistant_thinking": self.preserve_assistant_thinking,
            "instruction": package.instruction,
            "context": package.context,
            "model": package.model,
            "model_alias": package.model_alias,
            "endpoint": package.endpoint,
            "model_cost": package.model_cost,
            "tools": package.tools,
            "skill_used": package.skill[:80] if package.skill else None,
            "max_turns": package.max_turns,
            "max_context_tokens": package.max_context_tokens,
            "strict_output": self.strict_output,
        }
        with open(os.path.join(save_dir, "subagent_metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        with open(os.path.join(save_dir, "subagent_history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
