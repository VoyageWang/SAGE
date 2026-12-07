"""Orchestrator: decomposes visual tasks and delegates to SubAgent."""

import json
import os
import re
import time

from PIL import Image

from sage.settings import preserve_thinking, project_root
from sage.runtime.api import call_vision_api, prepare_final_turn_request
from sage.runtime.images import pil_to_base64_data_uri

from sage.orchestration.actions import answer_text, delegate_context, planner_action
from sage.orchestration.conversation import with_reasoning
from sage.orchestration.protocol import ICMTPackage, SubTaskResult, ImageRegistry
from sage.orchestration.subagent import SubAgent, clear_workspace
from sage.library import SkillLoader, SkillSelection
from sage.orchestration.model_router import ResolvedSubAgentModel, SubAgentModelRouter
from sage.orchestration.prompts import (
    ORCHESTRATOR_REVIEW_PROMPT,
    build_orchestrator_system_prompt,
    build_orchestrator_user_format_reminder,
)


def _build_subagent_context(question_text: str, delegated_context: str = "") -> str:
    """Build SubAgent context from the original request plus orchestrator-written context.

    Prior SubAgent results are shown to the orchestrator, but are not automatically
    copied into the next SubAgent. The orchestrator must compress relevant history
    into arguments.context when it delegates.
    """
    parts = []
    if question_text:
        parts.append(
            "Original user request for reference only:\n"
            f"{question_text.strip()}\n\n"
            "Use this only to preserve target objects, constraints, relationship "
            "dimensions, and answer vocabulary. Your current task is the delegated "
            "subtask, not the full original request. Do not answer the full original "
            "request or choose an original option unless the delegated subtask explicitly asks you to."
        )
    if delegated_context:
        parts.append(f"Orchestrator-provided context for this subtask:\n{delegated_context.strip()}")
    return "\n\n".join(parts)


def _append_user_message(messages: list, content):
    """Append user/system feedback without creating consecutive user text turns."""
    if messages and messages[-1].get("role") == "user":
        previous = messages[-1].get("content", "")
        if isinstance(previous, str) and isinstance(content, str):
            messages[-1]["content"] = previous.rstrip() + "\n\n" + content.lstrip()
            return
    messages.append({"role": "user", "content": content})


def _replace_history_image_refs(text: str, img_id_map: dict | None = None) -> str:
    """Replace internal tool image ids with serialized registry ids in saved histories."""
    if not isinstance(text, str):
        return str(text)
    for tool_id, reg_id in (img_id_map or {}).items():
        text = text.replace(f"<image={tool_id}>", f"<image={reg_id}>")
        text = text.replace(f'"image_id": "{tool_id}"', f'"image_id": "{reg_id}"')
        text = re.sub(rf"\b{re.escape(tool_id)}\b", reg_id, text)
    return text


def _serialize_history_content(content, image_counter: int = 0, img_id_map: dict | None = None) -> tuple[str, int]:
    """Serialize API message content while preserving the model-visible message shape.

    OpenAI-style image_url items are represented as <image=image_N> tags in the
    saved history. For multimodal feedback turns, local tool image names in the
    text are rewritten to the just-emitted image_N tags for that same message;
    this avoids global collisions such as every subtask producing tool_image_2.
    """
    if isinstance(content, str):
        return _replace_history_image_refs(content, img_id_map), image_counter
    if isinstance(content, list):
        text_items = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_items.append(item.get("text", ""))
            elif isinstance(item, str):
                text_items.append(item)
        text_blob = "\n".join(text_items)
        local_refs = []
        for ref in re.findall(r'\btool_image_\d+\b|\bsubtask_\d+_tool_image_\d+\b', text_blob):
            if ref not in local_refs:
                local_refs.append(ref)

        parts = []
        local_ref_map = {}
        image_idx = 0
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "image_url":
                    image_id = f"image_{image_counter}"
                    parts.append(f"<image={image_id}>")
                    if image_idx < len(local_refs):
                        local_ref_map[local_refs[image_idx]] = image_id
                    image_idx += 1
                    image_counter += 1
                elif item.get("type") == "text":
                    parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)

        text = "".join(parts)
        for src, dst in local_ref_map.items():
            text = re.sub(rf"\b{re.escape(src)}\b", dst, text)
        return text, image_counter
    return _replace_history_image_refs(str(content), img_id_map), image_counter


def _delegate_format_example(include_skill: bool = True, include_model: bool = False, model_name: str = "strong_9b") -> str:
    args = '"instruction":"..."'
    if include_skill:
        args += ',"skill":"region_crop_read"'
    if include_model:
        args += f',"model":"{model_name}"'
    return (
        '<tool_call>{"call_id":"call_001","tool_name":"delegate_agent",'
        f'"arguments":{{{args}}}}}</tool_call>'
    )


class Orchestrator:
    """Decomposes visual tasks into subtasks and delegates to SubAgent."""

    def __init__(self, model: str = None, endpoint: str = None,
                 sampling_params: dict = None, skill_loader: SkillLoader = None,
                 subagent: SubAgent = None, max_orchestrator_turns: int = 3,
                 max_subtasks: int = 5, max_subagent_turns: int = 10,
                 subagent_sampling_params: dict = None,
                 subtask_history_image_topk: int = 0,
                 verifier_model: str = None, verifier_endpoint: str = None,
                 verifier_api_key: str = None,
                 subagent_model_router: SubAgentModelRouter = None,
                 subagent_max_context_tokens: int | None = None,
                 preserve_assistant_thinking: bool | None = None,
                 verifier_sampling: dict | None = None):
        self.model = model or os.environ.get("REASONING_MODEL_NAME", "qwen3.5-9b")
        self.endpoint = endpoint or os.environ.get("REASONING_END_POINT", "http://localhost:8006/v1")
        self.sampling_params = sampling_params or {
            "temperature": 0.6, "top_p": 0.95, "max_tokens": 8192,
        }
        self.skill_loader = skill_loader
        self.subagent = subagent or SubAgent()
        self.max_orchestrator_turns = max_orchestrator_turns
        self.max_subtasks = max_subtasks
        self.max_subagent_turns = max_subagent_turns
        self.subagent_sampling_params = subagent_sampling_params
        self.subtask_history_image_topk = max(0, int(subtask_history_image_topk or 0))
        self.verifier_model = verifier_model or os.environ.get("VERIFIER_MODEL_NAME", "qwen3.5-4b")
        self.verifier_endpoint = verifier_endpoint or os.environ.get("VERIFIER_END_POINT")
        self.verifier_api_key = verifier_api_key or os.environ.get("VERIFIER_API_KEY", "dummy")
        self.verifier_sampling = verifier_sampling
        self.subagent_model_router = subagent_model_router
        self.subagent_max_context_tokens = subagent_max_context_tokens
        self.preserve_assistant_thinking = (
            preserve_thinking()
            if preserve_assistant_thinking is None
            else bool(preserve_assistant_thinking)
        )

    def _delegate_example(self) -> str:
        return _delegate_format_example(
            include_skill=bool(self.skill_loader and self.skill_loader.enabled),
            include_model=bool(self.subagent_model_router and self.subagent_model_router.enabled),
            model_name=(self.subagent_model_router.default_name if self.subagent_model_router else "strong_9b"),
        )

    def _skill_choices_text(self) -> str:
        if not (self.skill_loader and self.skill_loader.enabled):
            return 'none'
        names = sorted(self.skill_loader.packages.keys())
        return ', '.join([f'"{name}"' for name in names] + ['"none"'])

    def _validate_delegate_skill(self, subtask: dict):
        if not (self.skill_loader and self.skill_loader.enabled):
            return None

        if "skill" not in subtask:
            return (
                'Missing arguments.skill. When skills are enabled, every delegate_agent call must include '
                'arguments.skill. Use one listed skill name, or "none" only when no listed skill applies.'
            )

        raw_skill = subtask.get("skill")
        if not isinstance(raw_skill, str) or not raw_skill.strip():
            return (
                'Invalid arguments.skill. It must be a non-empty string: one listed skill name, or "none" '
                'only when no listed skill applies.'
            )

        skill_name = raw_skill.strip()
        if skill_name.lower() == "none":
            subtask["skill"] = "none"
            return None
        if skill_name not in self.skill_loader.packages:
            return (
                f'Invalid arguments.skill "{skill_name}". Must be one of: {self._skill_choices_text()}.'
            )
        subtask["skill"] = skill_name
        return None

    def _user_format_reminder(self) -> str:
        return build_orchestrator_user_format_reminder(
            has_skills=bool(self.skill_loader and self.skill_loader.enabled),
            subagent_model_router=self.subagent_model_router,
        )

    def _build_system_prompt(self) -> str:
        catalog = None
        meta_skill = ""
        if self.skill_loader and self.skill_loader.enabled:
            catalog = self.skill_loader.get_catalog()
            meta_skill = self.skill_loader.get_meta_skill()
        return build_orchestrator_system_prompt(
            skill_catalog=catalog,
            meta_skill=meta_skill,
            subagent_model_router=self.subagent_model_router,
        )

    def _call_llm(self, messages: list, final_turn: bool = False) -> tuple:
        """Call the orchestrator LLM. Returns (visible_text, thinking_text)."""
        request_messages = messages
        sampling_params = self.sampling_params
        if final_turn:
            request_messages, sampling_params = prepare_final_turn_request(
                messages, self.sampling_params, log_prefix="Orchestrator"
            )

        response = call_vision_api(
            self.model,
            request_messages,
            sampling_params,
            tools=None,
            api_key=os.environ.get("REASONING_API_KEY", "dummy"),
            retry_context_overflow=final_turn,
            endpoint=self.endpoint,
        )
        if response is None:
            print("[Orchestrator LLM] Empty response from API")
            return "", ""
        if isinstance(response, str):
            if not response.strip():
                print("[Orchestrator LLM] Empty string response from API")
            return response, ""
        if isinstance(response, dict):
            content = response.get("content") or ""
            reasoning = response.get("reasoning") or response.get("reasoning_content") or ""
            return content, reasoning
        return str(response), ""

    @staticmethod
    def _resolve_feedback_image_path(path: str) -> str:
        """Resolve a returned image path to an existing file path."""
        if not path:
            return ""
        if os.path.isabs(path) and os.path.exists(path):
            return path
        # Try cwd-relative first
        if os.path.exists(path):
            return path
        # Fallback to repo-root relative
        repo_relative = os.path.join(project_root(), path)
        if os.path.exists(repo_relative):
            return repo_relative
        return ""

    @staticmethod
    def _sort_tool_image_key(img_name: str):
        """Sort tool_image names by numeric suffix when present."""
        m = re.search(r"(\d+)$", img_name or "")
        return int(m.group(1)) if m else 0

    def _select_subtask_history_images(self, all_subtask_results: list) -> dict:
        """
        Select prior evidence images for the next subtask.

        Policy controlled by self.subtask_history_image_topk:
        - 0: do not pass prior subtask evidence images (original image only)
        - k>0: pass up to k most-recent evidence images across prior subtasks

        Returned dict keys are image variable names injected into the next subtask's
        code interpreter context. If name collisions occur (e.g., multiple subtasks
        all produce "tool_image_1"), names are disambiguated.
        """
        topk = self.subtask_history_image_topk
        if topk <= 0 or not all_subtask_results:
            return {}

        # Collect up to top-k most recent images, newest-first.
        selected = []  # [(task_id, image_name, PIL.Image)]
        for r in reversed(all_subtask_results):
            if not r.images_produced:
                continue
            # Within one subtask, prefer larger suffix first (e.g., tool_image_6 before tool_image_5)
            sorted_names = sorted(
                r.images_produced.keys(),
                key=self._sort_tool_image_key,
                reverse=True,
            )
            task_id = getattr(r, "task_id", 0)
            for img_name in sorted_names:
                selected.append((task_id, img_name, r.images_produced[img_name]))
                if len(selected) >= topk:
                    break
            if len(selected) >= topk:
                break

        # Inject older→newer so conversation context reads naturally.
        selected.reverse()

        merged = {}
        for task_id, img_name, img in selected:
            key = img_name
            if key in merged:
                key = f"subtask_{task_id}_{img_name}"
                dedup_idx = 2
                while key in merged:
                    key = f"subtask_{task_id}_{img_name}_{dedup_idx}"
                    dedup_idx += 1
            merged[key] = img
        return merged

    def _package_for_subtask(
        self, task: dict, question: str, original_images: dict, previous: list[SubTaskResult],
        model: ResolvedSubAgentModel | None,
    ) -> ICMTPackage:
        """Assemble the context a delegated worker is allowed to see.

        The planner writes the text handoff explicitly. Its image budget controls
        how many earlier visual observations accompany the original images.
        """
        skill = SkillSelection()
        if self.skill_loader and self.skill_loader.enabled:
            skill = self.skill_loader.select_for_delegation(task)
            print(f"    → skill: {skill.name or 'none'}")
        images = {**original_images, **self._select_subtask_history_images(previous)}
        return ICMTPackage(
            instruction=task["instruction"],
            context=_build_subagent_context(question, delegate_context(task.get("context"))),
            model=model.model if model else self.subagent.default_model,
            endpoint=model.endpoint if model else self.subagent.default_endpoint,
            images=images,
            skill=skill.content,
            skill_component_dirs=skill.mount_dirs,
            prompt_component_dirs=skill.prompt_dirs,
            max_turns=self.max_subagent_turns,
            max_context_tokens=self.subagent_max_context_tokens,
            sampling_params=self.subagent_sampling_params or self.subagent.default_sampling_params,
            model_alias=model.requested_name if model else None,
            model_cost=model.cost if model else 1.0,
        )

    def _review_message(self, result: SubTaskResult) -> str | list:
        """Return the worker report and its final evidence image in a single planner turn."""
        review_prompt = ORCHESTRATOR_REVIEW_PROMPT.format(subtask_results=result.to_orchestrator_context())
        if self.skill_loader and self.skill_loader.enabled:
            review_prompt += (
                "\n\nIf you delegate another subtask, arguments.skill is required. "
                "Use one listed skill, or \"none\" only when no listed skill applies. "
                f"Valid skill choices: {self._skill_choices_text()}. "
                f"Canonical format: {self._delegate_example()}"
            )
        if self.subagent_model_router and self.subagent_model_router.enabled:
            review_prompt += (
                "\n\nIf you delegate another subtask, arguments.model is required. "
                f"Use one of: {', '.join(self.subagent_model_router.names())}. "
                f"Canonical format: {self._delegate_example()}"
            )

        if not result.new_images:
            return review_prompt
        last = result.new_images[-1]
        raw_path = last.get("path", "")
        path = self._resolve_feedback_image_path(raw_path)
        if not path:
            return review_prompt
        try:
            with Image.open(path) as image:
                uri = pil_to_base64_data_uri(image.convert("RGB"))
        except Exception as exc:
            print(f"[Orchestrator] Failed to load feedback image {raw_path}: {exc}")
            return review_prompt
        hint = (
            "Subtask returned evidence images for review:\n"
            f"- SubTask {result.task_id}: {last.get('image_id', 'unknown_image')}\n"
            "Use these images together with the tool_response text.\n\n"
        )
        return [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": hint + review_prompt}]

    def run(self, sample: dict, args, save_dir: str) -> dict:
        """
        Run the full orchestrator pipeline for one sample.

        Args:
            sample: Dataset sample with 'problem', 'images', 'solution', 'doc_id'
            args: Namespace with image_folder, etc.
            save_dir: Directory to save all outputs

        Returns:
            Result dict with accuracy_score, final_answer, etc.
        """
        os.makedirs(save_dir, exist_ok=True)

        question_id = sample.get("doc_id", sample.get("question_id", "unknown"))
        question = sample.get("problem", sample.get("question", ""))
        ground_truth = sample.get("solution", "")
        image_paths = sample.get("images", [])

        # Load images
        images = {}
        image_api_content = []
        image_registry = ImageRegistry()
        for i, img_rel_path in enumerate(image_paths):
            img_path = os.path.join(args.image_folder, img_rel_path)
            if not os.path.exists(img_path):
                print(f"[Orchestrator] Image not found: {img_path}")
                continue
            try:
                img = Image.open(img_path).convert("RGB")
                img_name = f"original_image" if i == 0 else f"original_image_{i}"
                images[img_name] = img
                b64 = pil_to_base64_data_uri(img)
                image_api_content.append({"type": "image_url", "image_url": {"url": b64}})
                saved_path = os.path.join(save_dir, f"{img_name}.jpg")
                img.save(saved_path)
                image_registry.register(
                    path=f"{img_name}.jpg",
                    source="original_input",
                    description=f"Original input image {i}",
                )
            except Exception as e:
                print(f"[Orchestrator] Error loading image {img_path}: {e}")

        if not images:
            return self._build_error_result(question_id, question, ground_truth, "No images loaded")

        # Remove <image> placeholders from question
        question_text = re.sub(r'<image>', '', question, flags=re.IGNORECASE).strip()
        question_text = re.sub(r'\n+', '\n', question_text).strip()

        # Build orchestrator conversation
        system_prompt = self._build_system_prompt()
        user_content = list(image_api_content) + [{"type": "text", "text": question_text + self._user_format_reminder()}]

        orch_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        all_subtask_results = []
        subtask_counter = 0
        final_answer = None
        turn_thinking = {}  # msg_index -> thinking_text (local to this call, thread-safe)
        img_id_map = {}  # tool_image_N -> image_N (SubAgent id -> registry id)

        # Orchestrator loop
        for orch_turn in range(self.max_orchestrator_turns):
            print(f"[Orchestrator] Turn {orch_turn + 1}/{self.max_orchestrator_turns} for {question_id}")

            # Force answer on last turn
            is_final_orch_turn = orch_turn == self.max_orchestrator_turns - 1 and not final_answer
            if is_final_orch_turn:
                _append_user_message(orch_messages, (
                    "[System] This is your last turn. You MUST provide the final answer "
                    "using <answer>...</answer> tags. Answer the original question exactly as requested. "
                    "For multiple-choice tasks, choose one original option letter or option text; do not output not found, none, or not enough evidence unless it is an explicit option. "
                    "Use only SubAgent observations whose evidence identifies the requested target(s), visual cue/location anchor, answer dimension, and option mapping. Treat bare relations, underspecified FOUND reports, and inconclusive/not-found reports as weak signals, then combine them with your own direct reasoning from the original image/question."
                ))

            response_text, thinking_text = self._call_llm(orch_messages, final_turn=is_final_orch_turn)
            if not response_text:
                # Retry up to 3 times on empty response (may be transient timeout/network issue)
                for _retry in range(3):
                    print(f"[Orchestrator] Empty response on turn {orch_turn + 1}, retry {_retry + 1}/3")
                    time.sleep(2 * (_retry + 1))
                    response_text, thinking_text = self._call_llm(orch_messages, final_turn=is_final_orch_turn)
                    if response_text:
                        break
                if not response_text:
                    print(f"[Orchestrator] Empty response after 3 retries, giving up")
                    break

            assistant_content = with_reasoning(
                response_text, thinking_text, self.preserve_assistant_thinking
            )
            orch_messages.append({"role": "assistant", "content": assistant_content})
            # Store thinking separately for training data (local variable, thread-safe)
            if thinking_text:
                turn_thinking[len(orch_messages) - 1] = thinking_text

            # Save orchestrator turn
            turn_info = {"turn": orch_turn, "response": response_text[:5000],
                         "thinking": thinking_text[:5000] if thinking_text else ""}
            with open(os.path.join(save_dir, f"orch_turn_{orch_turn}.json"), "w", encoding="utf-8") as f:
                json.dump(turn_info, f, indent=2, ensure_ascii=False)

            action, data = planner_action(response_text, self._delegate_example())
            if action == "error":
                _append_user_message(orch_messages, data)
                continue
            if action == "answer":
                final_answer = data
                break

            task = data
            if subtask_counter >= self.max_subtasks:
                _append_user_message(orch_messages, "[System] Maximum subtask limit reached. Provide your final answer using <answer>...</answer> tags. Answer the original question exactly as requested. For multiple-choice tasks, choose one original option letter or option text; do not output not found, none, or not enough evidence unless it is an explicit option. Use only SubAgent observations whose evidence identifies the requested target(s), visual cue/location anchor, answer dimension, and option mapping. Treat bare relations, underspecified FOUND reports, and inconclusive/not-found reports as weak signals, then combine the evidence with your own direct reasoning from the original image/question.")
                continue

            skill_error = self._validate_delegate_skill(task)
            if skill_error:
                _append_user_message(orch_messages, (
                    f"Invalid delegate_agent arguments: {skill_error} "
                    "Re-emit exactly one complete delegate_agent call with a valid arguments.skill value. "
                    f"Valid skill choices: {self._skill_choices_text()}.\n"
                    f"{self._delegate_example()}"
                ))
                continue

            resolved_subagent_model = None
            if self.subagent_model_router and self.subagent_model_router.enabled:
                resolved_subagent_model, model_error = self.subagent_model_router.resolve(task.get("model"))
                if model_error:
                    _append_user_message(orch_messages, (
                        f"Invalid delegate_agent arguments: {model_error}. "
                        "Re-emit exactly one complete delegate_agent call with a valid arguments.model value:\n"
                        f"{self._delegate_example()}"
                    ))
                    continue

            subtask_counter += 1

            model_log = f" model={resolved_subagent_model.requested_name}" if resolved_subagent_model else ""
            print(f"  [SubTask {subtask_counter}]{model_log} {task['instruction'][:80]}...")
            package = self._package_for_subtask(task, question_text, images, all_subtask_results, resolved_subagent_model)
            subtask_dir = os.path.join(save_dir, f"subtask_{subtask_counter}")
            result = self.subagent.execute(package, subtask_dir)
            result.task_id = subtask_counter
            all_subtask_results.append(result)

            # Register subtask-produced images in the registry and build id mapping
            for img_info in result.new_images:
                reg_id = image_registry.register(
                    path=img_info.get("path", ""),
                    source="generated_by_tool",
                    description=img_info.get("description", f"Produced by subtask {subtask_counter}"),
                )
                # Map SubAgent's tool_image_N to registry's image_N
                tool_img_id = img_info.get("image_id", "")
                if tool_img_id:
                    img_id_map[tool_img_id] = reg_id

            print(
                f"  [SubTask {subtask_counter}] {result.evidence_status.upper()}: "
                f"{(result.answer or result.error or '')[:80]}"
            )

            _append_user_message(orch_messages, self._review_message(result))

        # If no answer was emitted after SubAgent evidence, ask the orchestrator
        # for one final canonical answer. Do not silently promote a SubAgent
        # candidate/not-found report to the final task answer.
        if not final_answer and all_subtask_results:
            _append_user_message(orch_messages, (
                "[System] You have SubAgent observations but no final answer yet. "
                "Choose the best answer for the original question by combining original options, your own direct reasoning from the original image/question, and only SubAgent observations whose evidence identifies the requested target(s), visual cue/location anchor, answer dimension, and option mapping. "
                "Do not treat bare relations, underspecified FOUND reports, or inconclusive/not-found reports as verified facts. For multiple-choice tasks, choose one original option letter or option text; do not output not found, none, or not enough evidence unless it is an explicit option. Respond only with <answer>...</answer>."
            ))
            response_text, thinking_text = self._call_llm(orch_messages, final_turn=True)
            if response_text:
                assistant_content = with_reasoning(
                    response_text, thinking_text, self.preserve_assistant_thinking
                )
                orch_messages.append({"role": "assistant", "content": assistant_content})
                if thinking_text:
                    turn_thinking[len(orch_messages) - 1] = thinking_text
                with open(os.path.join(save_dir, "orch_final_retry.json"), "w", encoding="utf-8") as f:
                    json.dump({
                        "response": response_text[:5000],
                        "thinking": thinking_text[:5000] if thinking_text else "",
                    }, f, indent=2, ensure_ascii=False)
                final_answer = answer_text(response_text)

        # If still no answer, keep it empty. Do not use raw assistant text as a
        # final answer, otherwise non-canonical outputs are hidden as successes.
        if not final_answer:
            final_answer = ""

        # Evaluate
        accuracy_score = self._evaluate(question_text, final_answer, ground_truth)

        # Save final result
        result = {
            "question_id": question_id,
            "question": question_text,
            "final_answer": final_answer,
            "ground_truth": ground_truth,
            "accuracy_score": accuracy_score,
            "num_subtasks": len(all_subtask_results),
            "subtask_success_rate": (
                sum(1 for r in all_subtask_results if r.success) / len(all_subtask_results)
                if all_subtask_results else 0
            ),
            "subtask_execution_success_rate": (
                sum(1 for r in all_subtask_results if r.execution_success) / len(all_subtask_results)
                if all_subtask_results else 0
            ),
            "subtask_evidence_status_counts": {
                status: sum(1 for r in all_subtask_results if r.evidence_status == status)
                for status in sorted({r.evidence_status for r in all_subtask_results})
            } if all_subtask_results else {},
            "subtask_output_status_counts": {
                status: sum(1 for r in all_subtask_results if getattr(r, "output_status", r.evidence_status) == status)
                for status in sorted({getattr(r, "output_status", r.evidence_status) for r in all_subtask_results})
            } if all_subtask_results else {},
            "orchestrator_turns": min(orch_turn + 1, self.max_orchestrator_turns),
            "subtask_model_counts": {
                name: sum(1 for r in all_subtask_results if r.requested_model == name)
                for name in sorted({r.requested_model for r in all_subtask_results if r.requested_model})
            } if all_subtask_results else {},
            "subtask_model_cost": sum(getattr(r, "model_cost", 1.0) for r in all_subtask_results),
        }

        with open(os.path.join(save_dir, "final_result.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        # Save training data in ICMTS schema format
        self._save_training_data(
            orch_messages, all_subtask_results, question_text,
            image_registry, save_dir, turn_thinking, img_id_map,
        )

        clear_workspace()

        return result

    def _save_training_data(self, orch_messages: list, all_subtask_results: list,
                            question_text: str, image_registry, save_dir: str,
                            turn_thinking: dict = None, img_id_map: dict = None):
        """Save model-visible trajectories and keep runtime metadata separate.

        `orchestrator_history.json` should represent what the orchestrator model
        actually saw and emitted, with images serialized as <image=image_N> tags.
        Runtime/debug fields such as concrete endpoints, resolved model names,
        and costs are written to `subtask_metadata.json` instead of being injected
        into the conversation history.
        """
        turn_thinking = turn_thinking or {}
        img_id_map = img_id_map or {}

        with open(os.path.join(save_dir, "image_registry.json"), "w", encoding="utf-8") as f:
            json.dump({"images": image_registry.to_list()}, f, indent=2, ensure_ascii=False)

        metadata = {
            "history_schema": "model_visible_runtime",
            "assistant_reasoning": (
                "preserved_in_content_and_reasoning_field"
                if self.preserve_assistant_thinking
                else "stored_in_reasoning_field_not_content"
            ),
            "preserve_assistant_thinking": self.preserve_assistant_thinking,
            "question": question_text,
            "subtasks": [r.to_metadata() for r in all_subtask_results],
        }
        with open(os.path.join(save_dir, "subtask_metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        orch_history = []
        image_counter = 0
        for msg_idx, msg in enumerate(orch_messages):
            role = msg.get("role", "")
            content, image_counter = _serialize_history_content(
                msg.get("content", ""),
                image_counter=image_counter,
                img_id_map=img_id_map,
            )

            entry = {"role": role, "content": content}
            if role == "assistant":
                thinking = turn_thinking.get(msg_idx, "")
                if thinking:
                    entry["reasoning"] = thinking
            if msg.get("tool_calls"):
                entry["tool_calls"] = msg.get("tool_calls")
            if msg.get("tool_call_id"):
                entry["tool_call_id"] = msg.get("tool_call_id")
            orch_history.append(entry)

        with open(os.path.join(save_dir, "orchestrator_history.json"), "w", encoding="utf-8") as f:
            json.dump(orch_history, f, indent=2, ensure_ascii=False)

    def _evaluate(self, question: str, prediction: str, ground_truth: str) -> float:
        """Score the final prediction using the configured answer verifier."""
        if not ground_truth or not prediction:
            return 0.0

        verifier_key = self.verifier_api_key or os.environ.get("VERIFIER_API_KEY")
        verifier_endpoint = self.verifier_endpoint or os.environ.get("VERIFIER_END_POINT")
        if verifier_key and verifier_endpoint:
            try:
                from sage.runtime.judge import compute_score
                score, analysis = compute_score(
                    prompt=question,
                    predict_str_list=[prediction],
                    ground_truth=ground_truth,
                    extra_info={
                        "acc_reward_weight": 1.0,
                        "gpt_extract_answer": True,
                        "extract_answer_tags": "strict",
                        "verifier_endpoint": verifier_endpoint,
                        "verifier_api_key": verifier_key,
                        "verifier_model": self.verifier_model,
                        "verifier_sampling": self.verifier_sampling,
                    },
                )
                return score
            except Exception as e:
                print(f"[Orchestrator] Verifier error: {e}, falling back to string match")

        # Fallback: normalized string match
        pred_clean = prediction.strip().lower()
        gt_clean = ground_truth.strip().lower()
        # Normalize MC format: "(A)" / "A." / "A)" → "a"
        pred_norm = re.sub(r'[\(\)\.\s]', '', pred_clean).strip()
        gt_norm = re.sub(r'[\(\)\.\s]', '', gt_clean).strip()
        pred_letter = re.search(r'\b([a-d])\b', pred_norm)
        gt_letter = re.search(r'\b([a-d])\b', gt_norm)
        if pred_norm == gt_norm:
            return 1.0
        if pred_letter and gt_letter and pred_letter.group(1) == gt_letter.group(1):
            return 1.0
        # MC content match: strip leading letter prefix, compare content only
        pred_content = re.sub(r'^[a-d][\.\)]\s*', '', pred_clean).strip()
        gt_content = re.sub(r'^[a-d][\.\)]\s*', '', gt_clean).strip()
        if pred_content and gt_content and pred_content == gt_content:
            return 1.0
        if pred_clean == gt_clean:
            return 1.0
        if gt_clean in pred_clean or pred_clean in gt_clean:
            return 0.5
        return 0.0

    def _build_error_result(self, question_id, question, ground_truth, error):
        return {
            "question_id": question_id,
            "question": question,
            "final_answer": None,
            "ground_truth": ground_truth,
            "accuracy_score": 0.0,
            "error": error,
            "num_subtasks": 0,
        }
