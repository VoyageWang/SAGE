"""Batch evaluation shared by the direct and single-agent baselines."""

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from sage.datasets import add_dataset_arguments, load_dataset, resolve_dataset
from sage.settings import parse_endpoints


def add_baseline_arguments(parser, *, max_tokens: int):
    add_dataset_arguments(parser)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model")
    parser.add_argument("--endpoint")
    parser.add_argument("--endpoints", help="Comma-separated endpoint pool. Overrides --endpoint when set.")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=max_tokens)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--skip-completed", action="store_true")


def prepare_run(args) -> tuple[list, list[str]]:
    """Resolve the manifest and default service before workers read the run configuration."""
    resolve_dataset(args)
    args.model = args.model or os.environ.get("REASONING_MODEL_NAME", "qwen3.5-9b")
    endpoints = parse_endpoints(args.endpoints)
    if not endpoints:
        endpoints = [args.endpoint or os.environ.get("REASONING_END_POINT", "http://localhost:8006/v1")]
    args.endpoint = endpoints[0]
    os.makedirs(args.output_dir, exist_ok=True)

    questions = load_dataset(args.input_file)
    if args.max_samples:
        questions = questions[:args.max_samples]
    print(f"Loaded {len(questions)} samples from {args.input_file}")
    return questions, endpoints


def evaluate_questions(questions, endpoints, workers, evaluate, *, correct_at: float) -> list[dict]:
    """Assign endpoints by manifest position and emit results in completion order."""
    results = []
    correct = errors = 0
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        jobs = [
            executor.submit(evaluate, question, endpoint=endpoints[index % len(endpoints)])
            for index, question in enumerate(questions)
        ]
        for job in as_completed(jobs):
            try:
                result = job.result()
            except Exception as exc:
                print(f"[ERROR] {exc}")
                continue
            results.append(result)
            count = len(results)
            score = result.get("accuracy_score", 0)
            correct += score >= correct_at
            errors += bool(result.get("error"))
            details = ""
            if "num_turns" in result:
                details = f" turns={result['num_turns']} code={result.get('num_code_executions', 0)}"
            mark = "✓" if score >= correct_at else "✗"
            print(f"  [{count}/{len(questions)}] {mark} {result.get('question_id')}: "
                  f"score={score:.1f}{details} | acc={correct/count:.1%}({correct}/{count}) | "
                  f"{(time.monotonic()-started)/count:.1f}s/sample err={errors}")
    print(f"\nTotal time: {time.monotonic() - started:.1f}s")
    return results
