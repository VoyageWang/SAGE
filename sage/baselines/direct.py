"""Zero-shot evaluation: directly ask the model to answer without orchestrator/subagent."""

import argparse
import json
import os
import re
from functools import partial
from datetime import datetime
from PIL import Image

from sage.baselines.evaluation import add_baseline_arguments, evaluate_questions, prepare_run
from sage.runtime.api import call_vision_api
from sage.runtime.images import pil_to_base64_data_uri


_OPTION_PATTERN = re.compile(r"\([A-Z]\)\s*\S")
_ANSWER_FORMAT_PATTERN = re.compile(
    r"(answer|respond|reply|output).{0,100}(option|choice|letter|directly|only)|"
    r"option'?s\s+letter|final\s+answer",
    re.IGNORECASE | re.DOTALL,
)


def _build_zero_shot_user_text(question_text: str) -> str:
    """Keep zero-shot close to Qwen3.5 image-input examples: image + concise user text."""
    text = question_text.strip()
    if not text:
        return text

    if _OPTION_PATTERN.search(text) and not _ANSWER_FORMAT_PATTERN.search(text):
        return f"{text}\n\nAnswer with the option letter only."
    return text


def process_sample(sample, args, endpoint: str | None = None):
    """Process a single sample: send image + question directly to model."""
    question_id = sample.get("doc_id", sample.get("question_id", "unknown"))
    save_dir = os.path.join(args.output_dir, str(question_id))

    if args.skip_completed and os.path.exists(os.path.join(save_dir, "final_result.json")):
        with open(os.path.join(save_dir, "final_result.json"), "r") as f:
            return json.load(f)

    os.makedirs(save_dir, exist_ok=True)

    # Load image
    images_list = sample.get("images", sample.get("image", []))
    if isinstance(images_list, str):
        images_list = [images_list]

    question_text = sample.get("problem", sample.get("question", ""))
    ground_truth = sample.get("solution", sample.get("answer", ""))

    # Build message
    content = []
    for img_path in images_list:
        full_path = os.path.join(args.image_folder, img_path)
        if not os.path.exists(full_path):
            continue
        try:
            img = Image.open(full_path).convert("RGB")
            b64 = pil_to_base64_data_uri(img)
            content.append({"type": "image_url", "image_url": {"url": b64}})
        except Exception as e:
            print(f"[ERROR] Failed to load image {full_path}: {e}")

    user_text = _build_zero_shot_user_text(question_text)
    content.append({"type": "text", "text": user_text})

    messages = [
        {"role": "user", "content": content},
    ]

    sampling_params = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
    }
    if os.environ.get("REASONING_EXTRA_BODY"):
        try:
            sampling_params["extra_body"] = json.loads(os.environ["REASONING_EXTRA_BODY"])
        except:
            pass

    request_endpoint = endpoint or args.endpoint
    request_api_key = os.environ.get("REASONING_API_KEY", "dummy")

    try:
        response = call_vision_api(
            args.model,
            messages,
            sampling_params,
            tools=None,
            endpoint=request_endpoint,
            api_key=request_api_key,
        )
    except Exception as e:
        return {
            "question_id": question_id,
            "final_answer": None,
            "ground_truth": ground_truth,
            "accuracy_score": 0.0,
            "error": str(e),
        }

    if response is None:
        answer = ""
    elif isinstance(response, str):
        answer = response
    elif isinstance(response, dict):
        answer = response.get("content") or ""
        # Do NOT fall back to reasoning — it's thinking process, not the answer
    else:
        answer = str(response)

    # Extract <answer> tag if present
    answer_match = re.search(r'<answer>(.*?)</answer>', answer, re.DOTALL)
    if answer_match:
        answer = answer_match.group(1).strip()
    else:
        # No <answer> tag — try to extract the option letter (A/B/C/D) from the response
        # Look for patterns like "The answer is B" or just a standalone letter
        option_match = re.search(r'(?:answer\s*(?:is|:)\s*)?([A-D])[\.\s\)]', answer)
        if option_match:
            answer = option_match.group(1)
        else:
            # Use the last line or first 200 chars as fallback
            answer = answer.strip().split('\n')[-1][:200] if answer.strip() else ""

    # Evaluate
    accuracy_score = _evaluate(question_text, answer, ground_truth)

    result = {
        "question_id": question_id,
        "question": question_text,
        "final_answer": answer[:500],
        "ground_truth": ground_truth,
        "accuracy_score": accuracy_score,
    }

    with open(os.path.join(save_dir, "final_result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


def _evaluate(question: str, prediction: str, ground_truth: str) -> float:
    if not ground_truth or not prediction:
        return 0.0

    verifier_key = os.environ.get("VERIFIER_API_KEY")
    verifier_endpoint = os.environ.get("VERIFIER_END_POINT")
    if verifier_key and verifier_endpoint:
        try:
            from sage.runtime.judge import compute_score
            score, _ = compute_score(
                prompt=question,
                predict_str_list=[prediction],
                ground_truth=ground_truth,
                extra_info={"acc_reward_weight": 1.0},
            )
            return float(score)
        except:
            pass

    # Fallback: simple string matching
    gt_clean = ground_truth.strip().lower()
    pred_clean = prediction.strip().lower()
    if gt_clean in pred_clean or pred_clean in gt_clean:
        return 1.0
    # Check option letter
    import re
    gt_letter = re.match(r'^([A-D])', gt_clean)
    pred_letter = re.match(r'^([A-D])', pred_clean)
    if gt_letter and pred_letter and gt_letter.group(1) == pred_letter.group(1):
        return 1.0
    return 0.0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Zero-shot VQA evaluation")
    add_baseline_arguments(parser, max_tokens=40960)
    args = parser.parse_args(argv)
    questions, endpoints = prepare_run(args)
    results = evaluate_questions(
        questions, endpoints, args.num_workers, partial(process_sample, args=args), correct_at=0.5
    )

    config = {
        "input_file": args.input_file,
        "model": args.model,
        "endpoints": endpoints,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "num_workers": args.num_workers,
    }
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # Summary
    total = len(results)
    correct = sum(1 for r in results if r.get("accuracy_score", 0) >= 0.5)
    errors = sum(1 for r in results if r.get("error"))
    print("=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    print(f"Total samples:    {total}")
    accuracy = correct / total if total else 0.0
    print(f"Accuracy (>=0.5): {correct}/{total} = {accuracy:.1%}")
    print(f"Errors:           {errors}")
    print("=" * 50)

    # Save
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    summary = {
        "total_samples": total,
        "correct": correct,
        "accuracy": accuracy,
        "errors": errors,
        "timestamp": datetime.now().isoformat(),
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
