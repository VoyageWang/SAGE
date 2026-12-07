"""Single-Agent + Code Interpreter baseline: one model does everything in a single conversation."""

import argparse
import json
import os
import re
import time
from functools import partial
from datetime import datetime
from PIL import Image

from sage.baselines.evaluation import add_baseline_arguments, evaluate_questions, prepare_run
from sage.settings import add_skill_argument, configure_verifier, validate_skill_library
from sage.runtime.api import call_vision_api, prepare_final_turn_request
from sage.runtime.images import pil_to_base64_data_uri
from sage.baselines.prompts import (
    SINGLE_AGENT_BASE_PROMPT,
    SINGLE_AGENT_COMPONENT_SECTION,
    SINGLE_AGENT_SKILL_SECTION,
    SINGLE_AGENT_USER_FORMAT_REMINDER,
    SINGLE_AGENT_FORMAT_ERROR_FEEDBACK,
    SINGLE_AGENT_EMPTY_FEEDBACK,
    SINGLE_AGENT_NO_CODE_FEEDBACK,
)

from sage.components import component_menu
from sage.library import SkillLoader, SkillSelection
from sage.runtime.workspace import WorkerWorkspace
from sage.orchestration.conversation import visible_text, with_reasoning

_workspace = WorkerWorkspace()


def _build_system_prompt(max_turns: int, skill_content: str = None, component_dirs=None):
    """Build system prompt, optionally injecting skill guide and component list."""
    parts = [SINGLE_AGENT_BASE_PROMPT.format(max_turns=max_turns)]

    if component_dirs:
        comp_list = component_menu(component_dirs)
        if comp_list:
            parts.append(SINGLE_AGENT_COMPONENT_SECTION.format(component_list=comp_list))

    if skill_content:
        parts.append(SINGLE_AGENT_SKILL_SECTION.format(skill_content=skill_content))

    return "\n".join(parts)


def _env_flag(name: str, default: bool = True) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _parse_response(text: str):
    """Parse single-agent response: <tool_call> or <answer>."""
    visible = visible_text(text)
    if not visible:
        return "empty", ""

    # Check for answer
    answer_match = re.search(r'<answer>(.*?)</answer>', visible, re.DOTALL | re.IGNORECASE)
    if answer_match:
        return "answer", answer_match.group(1).strip()

    # Check for tool_call
    tool_match = re.search(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', visible, re.DOTALL | re.IGNORECASE)
    if tool_match:
        try:
            payload = json.loads(tool_match.group(1).strip())
            return "tool_call", payload
        except json.JSONDecodeError:
            return "error", "Invalid JSON in <tool_call>"

    # No valid tag found
    return "text", visible


def _execute_code(code: str, save_dir: str, image_map: dict):
    """Run Python and collect the new images for the next single-agent turn."""
    try:
        result = _workspace.execute({"code": code}, image_map, save_dir)
    except Exception as e:
        return f"Error executing code: {e}", {}

    if not isinstance(result, str):
        result = str(result)

    # Parse markdown images from result: ![alt](path) → load as PIL and add to new_images
    new_images = {}
    img_pattern = re.compile(r'!\[([^\]]*)\]\(([^)]+)\)')
    existing_tool_img_count = sum(1 for k in image_map if k.startswith("tool_image_"))
    for match in img_pattern.finditer(result):
        alt_text, img_path = match.group(1), match.group(2)
        if not os.path.exists(img_path):
            continue
        try:
            pil_img = Image.open(img_path).convert("RGB")
        except Exception:
            continue
        existing_tool_img_count += 1
        img_name = f"tool_image_{existing_tool_img_count}"
        new_images[img_name] = pil_img
        # Also save to save_dir for debugging
        try:
            pil_img.save(os.path.join(save_dir, f"{img_name}.png"))
        except Exception:
            pass

    return result, new_images


def _evaluate(final_answer: str, ground_truth: str, question: str) -> float:
    """Evaluate answer using LLM judge."""
    from sage.runtime.judge import compute_score
    try:
        score, _ = compute_score(
            prompt=question,
            predict_str_list=[final_answer],
            ground_truth=ground_truth,
            extra_info={"acc_reward_weight": 1.0},
        )
        return score
    except Exception:
        # Fallback: exact match
        if final_answer and ground_truth:
            ans_clean = re.sub(r'^[A-D][\.\)]\s*', '', final_answer).strip().lower()
            gt_clean = re.sub(r'^[A-D][\.\)]\s*', '', ground_truth).strip().lower()
            if ans_clean == gt_clean:
                return 1.0
            # Letter match
            ans_letter = re.match(r'^([A-D])', final_answer.strip())
            gt_letter = re.match(r'^([A-D])', ground_truth.strip())
            if ans_letter and gt_letter and ans_letter.group(1) == gt_letter.group(1):
                return 1.0
        return 0.0


def process_sample(sample, args, skill_loader=None, endpoint: str | None = None):
    """Process a single sample with single-agent approach."""
    question_id = sample.get("doc_id", sample.get("question_id", "unknown"))
    save_dir = os.path.join(args.output_dir, str(question_id))

    if args.skip_completed and os.path.exists(os.path.join(save_dir, "final_result.json")):
        with open(os.path.join(save_dir, "final_result.json"), "r") as f:
            return json.load(f)

    os.makedirs(save_dir, exist_ok=True)

    question = sample.get("problem", sample.get("question", ""))
    ground_truth = sample.get("solution", sample.get("answer", ""))
    image_paths = sample.get("images", [])

    # Load images
    images = {}
    image_api_content = []
    for i, img_rel_path in enumerate(image_paths):
        img_path = os.path.join(args.image_folder, img_rel_path)
        if not os.path.exists(img_path):
            continue
        try:
            img = Image.open(img_path).convert("RGB")
            img_name = "original_image" if i == 0 else f"original_image_{i}"
            images[img_name] = img
            b64 = pil_to_base64_data_uri(img)
            image_api_content.append({"type": "image_url", "image_url": {"url": b64}})
            img.save(os.path.join(save_dir, f"{img_name}.jpg"))
        except Exception as e:
            print(f"[SingleAgent] Error loading image {img_path}: {e}")

    if not images:
        return _build_error_result(question_id, question, ground_truth, "No images loaded")

    question_text = re.sub(r'<image>', '', question, flags=re.IGNORECASE).strip()
    selected = skill_loader.select_for_question(question_text) if skill_loader else SkillSelection()
    _workspace.mount(selected.mount_dirs, replace=True)
    system_prompt = _build_system_prompt(args.max_turns, selected.content, selected.prompt_dirs)

    user_content = list(image_api_content) + [{"type": "text", "text": question_text + SINGLE_AGENT_USER_FORMAT_REMINDER}]
    conversation = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    # Sampling params
    sampling_params = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
    }
    if os.environ.get("REASONING_EXTRA_BODY"):
        try:
            sampling_params["extra_body"] = json.loads(os.environ["REASONING_EXTRA_BODY"])
        except json.JSONDecodeError as exc:
            print(f"[SingleAgent] Invalid REASONING_EXTRA_BODY: {exc}")
    else:
        sampling_params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}

    # Multi-turn loop
    final_answer = None
    num_code_executions = 0
    image_map = dict(images)  # track all images (original + generated)
    history = []  # for saving

    request_endpoint = endpoint or args.endpoint
    request_api_key = os.environ.get("REASONING_API_KEY", "dummy")

    for turn in range(args.max_turns):
        t0 = time.time()

        is_final_turn = (turn == args.max_turns - 1)

        # Align with the orchestrator: on the last turn, ask for a final
        # answer instead of allowing another tool call to consume the turn.
        request_conversation = conversation
        request_sampling = sampling_params
        if is_final_turn:
            request_conversation = conversation + [{
                "role": "user",
                "content": (
                    "[System] This is your last turn. You MUST provide the final answer "
                    "using <answer>...</answer> tags based on all information gathered so far. "
                    "Do NOT call code_interpreter or any other tool. "
                    "Answer the original question exactly as requested."
                ),
            }]
            request_conversation, request_sampling = prepare_final_turn_request(
                request_conversation, sampling_params, log_prefix="SingleAgent",
            )

        response = call_vision_api(
            args.model,
            request_conversation,
            request_sampling,
            tools=None,
            retry_context_overflow=is_final_turn,
            endpoint=request_endpoint,
            api_key=request_api_key,
        )

        if response is None:
            # Force answer on last turn
            if turn == args.max_turns - 1:
                final_answer = ""
            break

        # Extract response text
        if isinstance(response, dict):
            response_text = response.get("content") or ""
            reasoning = response.get("reasoning") or response.get("reasoning_content") or ""
        else:
            response_text = str(response)
            reasoning = ""

        assistant_content = with_reasoning(
            response_text, reasoning, args.preserve_assistant_thinking
        )

        # Save turn
        turn_data = {
            "turn": turn,
            "response": response_text,
            "reasoning": reasoning,
            "assistant_content": assistant_content,
            "time": time.time() - t0,
        }
        with open(os.path.join(save_dir, f"turn_{turn}.json"), "w", encoding="utf-8") as f:
            json.dump(turn_data, f, indent=2, ensure_ascii=False)

        # Add to conversation
        conversation.append({"role": "assistant", "content": assistant_content})
        history.append({"role": "assistant", "content": assistant_content, "visible_content": response_text, "reasoning": reasoning})

        # Parse response
        action, data = _parse_response(assistant_content)

        if action == "answer":
            final_answer = data
            break
        elif action == "tool_call":
            # Execute code
            code = ""
            if isinstance(data, dict):
                args_field = data.get("arguments", data.get("parameters", {}))
                if isinstance(args_field, dict):
                    code = args_field.get("code", "")
                elif isinstance(args_field, str):
                    try:
                        code = json.loads(args_field).get("code", "")
                    except:
                        code = args_field

            if code:
                result_text, new_images = _execute_code(code, save_dir, image_map)
                image_map.update(new_images)
                num_code_executions += 1

                # Build tool response with images
                tool_content = []
                for img_name, img in new_images.items():
                    b64 = pil_to_base64_data_uri(img)
                    tool_content.append({"type": "image_url", "image_url": {"url": b64}})

                tool_content.append({
                    "type": "text",
                    "text": f"<tool_response>{result_text}</tool_response>"
                })

                conversation.append({"role": "user", "content": tool_content})
                history.append({"role": "tool", "content": result_text})
            else:
                # No code to execute
                conversation.append({
                    "role": "user",
                    "content": SINGLE_AGENT_NO_CODE_FEEDBACK
                })
        elif action == "empty":
            conversation.append({
                "role": "user",
                "content": SINGLE_AGENT_EMPTY_FEEDBACK
            })
        else:
            # Plain text without tags
            conversation.append({
                "role": "user",
                "content": SINGLE_AGENT_FORMAT_ERROR_FEEDBACK
            })

    # If no answer after all turns, extract from last response
    if final_answer is None:
        # Try to extract answer from last assistant message
        for msg in reversed(history):
            if msg.get("role") == "assistant":
                text = msg.get("content", "")
                m = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
                if m:
                    final_answer = m.group(1).strip()
                    break
        if final_answer is None:
            final_answer = ""

    # Evaluate
    score = _evaluate(final_answer, ground_truth, question_text)

    # Save result
    result = {
        "question_id": question_id,
        "question": question_text,
        "final_answer": final_answer,
        "ground_truth": ground_truth,
        "accuracy_score": score,
        "num_turns": len([h for h in history if h.get("role") == "assistant"]),
        "num_code_executions": num_code_executions,
        "num_images_generated": len(image_map) - len(images),
        "matched_skill": selected.name,
    }

    with open(os.path.join(save_dir, "final_result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # Save full history
    with open(os.path.join(save_dir, "conversation_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    # Clean up sandbox files after each sample to prevent disk exhaustion
    _workspace.clear_outputs()

    return result


def _build_error_result(question_id, question, ground_truth, error):
    return {
        "question_id": question_id,
        "question": question,
        "final_answer": f"Error: {error}",
        "ground_truth": ground_truth,
        "accuracy_score": 0.0,
        "error": error,
        "num_turns": 0,
        "num_code_executions": 0,
    }



def print_summary(results: list, output_dir: str):
    total = len(results)
    if total == 0:
        print("No results.")
        return

    correct = sum(1 for r in results if r.get("accuracy_score", 0) >= 1.0)
    errors = sum(1 for r in results if r.get("error"))
    avg_turns = sum(r.get("num_turns", 0) for r in results) / total
    avg_code = sum(r.get("num_code_executions", 0) for r in results) / total

    summary = {
        "total_samples": total,
        "correct_ge_1.0": correct,
        "accuracy_ge_1.0": correct / total,
        "avg_turns": avg_turns,
        "avg_code_executions": avg_code,
        "errors": errors,
        "timestamp": datetime.now().isoformat(),
    }

    print(f"\n{'='*50}")
    print("SINGLE-AGENT EVALUATION SUMMARY")
    print(f"{'='*50}")
    print(f"Total samples:    {total}")
    print(f"Accuracy:         {correct}/{total} = {correct/total*100:.1f}%")
    print(f"Avg turns:        {avg_turns:.2f}")
    print(f"Avg code execs:   {avg_code:.2f}")
    print(f"Errors:           {errors}")
    print(f"{'='*50}\n")

    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def main(argv=None, *, mode=None):
    configure_verifier()
    parser = argparse.ArgumentParser(description="Single-Agent + Code Interpreter Baseline")
    add_baseline_arguments(parser, max_tokens=8192)
    parser.add_argument("--max-turns", type=int, default=8, help="Max conversation turns")
    add_skill_argument(parser, mode)
    parser.add_argument("--preserve-assistant-thinking", dest="preserve_assistant_thinking", action="store_true", default=None)
    parser.add_argument("--no-preserve-assistant-thinking", dest="preserve_assistant_thinking", action="store_false")
    args = parser.parse_args(argv)
    validate_skill_library(parser, args)

    if args.preserve_assistant_thinking is None:
        args.preserve_assistant_thinking = _env_flag("PRESERVE_ASSISTANT_THINKING", True)
    data, endpoint_pool = prepare_run(args)

    # Initialize SkillLoader (optional)
    skill_loader = SkillLoader(args.skill_library)
    if skill_loader.enabled:
        print(f"Skills enabled: {list(skill_loader.packages.keys())}")
    else:
        print("Skills disabled (no --skill-library)")

    print(f"Model: {args.model}, Max turns: {args.max_turns}")

    # Save config
    config = {
        "input_file": args.input_file,
        "model": args.model,
        "endpoint": args.endpoint,
        "endpoints": endpoint_pool,
        "max_turns": args.max_turns,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "preserve_assistant_thinking": args.preserve_assistant_thinking,
        "num_workers": args.num_workers,
        "skill_library": args.skill_library,
    }
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    results = evaluate_questions(
        data, endpoint_pool, args.num_workers,
        partial(process_sample, args=args, skill_loader=skill_loader), correct_at=1.0,
    )
    print_summary(results, args.output_dir)


if __name__ == "__main__":
    main()
