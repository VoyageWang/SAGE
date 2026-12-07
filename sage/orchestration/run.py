"""Main entry point for Orchestrator + SubAgent evaluation experiments."""

import argparse
import copy
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from sage.datasets import add_dataset_arguments, load_dataset, resolve_dataset
from sage.settings import (
    AAAI27_VERIFIER_SAMPLING, SKILL_DIRECTORY, add_skill_argument, configure_verifier, preserve_thinking,
    parse_endpoints, runtime_setting, scratch_root, validate_skill_library,
)
from sage.orchestration.controller import Orchestrator
from sage.orchestration.subagent import SubAgent
from sage.library import SkillLoader
from sage.orchestration.model_router import build_default_router
from sage.runtime.interpreter import cleanup_orphaned_kernel_processes, shutdown_all_kernels


def check_completed(save_dir: str) -> bool:
    return os.path.exists(os.path.join(save_dir, "final_result.json"))


def _select_from_pool(pool: list, index: int):
    if not pool:
        return None
    return pool[index % len(pool)]


def _agent_sampling(temperature, top_p, max_tokens, *, thinking, presence_penalty):
    return {
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "extra_body": {
            "chat_template_kwargs": {"enable_thinking": thinking},
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": presence_penalty,
            "repetition_penalty": 1.0,
        },
    }


def _build_orchestrator(args, skill_loader, orchestrator_sampling, subagent_sampling,
                        orchestrator_endpoint=None, subagent_endpoint=None,
                        verifier_endpoint=None, subagent_model_router=None):
    subagent = SubAgent(
        default_model=args.subagent_model,
        default_endpoint=subagent_endpoint or args.subagent_endpoint,
        default_sampling_params=copy.deepcopy(subagent_sampling),
        strict_output=args.subagent_thinking,
        preserve_assistant_thinking=args.preserve_assistant_thinking,
    )

    return Orchestrator(
        model=args.orchestrator_model,
        endpoint=orchestrator_endpoint or args.orchestrator_endpoint,
        sampling_params=copy.deepcopy(orchestrator_sampling),
        skill_loader=skill_loader,
        subagent=subagent,
        max_orchestrator_turns=args.max_orchestrator_turns,
        max_subtasks=args.max_subtasks,
        max_subagent_turns=args.max_subagent_turns,
        subagent_sampling_params=copy.deepcopy(subagent_sampling),
        subtask_history_image_topk=args.subtask_history_image_topk,
        verifier_model=args.verifier_model,
        verifier_endpoint=verifier_endpoint or args.verifier_endpoint,
        verifier_api_key=args.verifier_api_key,
        verifier_sampling=AAAI27_VERIFIER_SAMPLING if args.profile == "aaai27" else None,
        subagent_model_router=subagent_model_router,
        subagent_max_context_tokens=args.subagent_max_context_tokens,
        preserve_assistant_thinking=args.preserve_assistant_thinking,
    )


def process_sample(sample, args, orchestrator):
    """Process a single sample. Thread-safe."""
    question_id = sample.get("doc_id", sample.get("question_id", "unknown"))
    save_dir = os.path.join(args.output_dir, str(question_id))

    if args.skip_completed and check_completed(save_dir):
        # Load existing result
        with open(os.path.join(save_dir, "final_result.json"), "r") as f:
            return json.load(f)

    try:
        return orchestrator.run(sample, args, save_dir)
    except Exception as e:
        print(f"[ERROR] Sample {question_id}: {e}")
        import traceback
        traceback.print_exc()
        return {
            "question_id": question_id,
            "final_answer": None,
            "ground_truth": sample.get("solution", ""),
            "accuracy_score": 0.0,
            "error": str(e),
        }


def print_summary(results: list, output_dir: str):
    total = len(results)
    if total == 0:
        print("No results.")
        return

    correct = sum(1 for r in results if r.get("accuracy_score", 0) >= 0.5)
    perfect = sum(1 for r in results if r.get("accuracy_score", 0) >= 1.0)
    errors = sum(1 for r in results if r.get("error"))
    avg_subtasks = sum(r.get("num_subtasks", 0) for r in results) / total
    avg_score = sum(r.get("accuracy_score", 0) for r in results) / total

    summary = {
        "total_samples": total,
        "correct_ge_0.5": correct,
        "correct_ge_1.0": perfect,
        "accuracy_ge_0.5": correct / total,
        "accuracy_ge_1.0": perfect / total,
        "avg_score": avg_score,
        "avg_subtasks": avg_subtasks,
        "errors": errors,
        "timestamp": datetime.now().isoformat(),
    }

    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    print(f"Total samples:    {total}")
    print(f"Accuracy (>=0.5): {correct}/{total} = {correct/total:.1%}")
    print(f"Accuracy (>=1.0): {perfect}/{total} = {perfect/total:.1%}")
    print(f"Avg score:        {avg_score:.3f}")
    print(f"Avg subtasks:     {avg_subtasks:.1f}")
    print(f"Errors:           {errors}")
    print("=" * 50)

    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Per-ability breakdown if data has 'ability' field
    abilities = {}
    for r in results:
        # Try to find ability from the original data — stored in result if available
        ability = r.get("ability", "all")
        if ability not in abilities:
            abilities[ability] = {"total": 0, "correct": 0, "score_sum": 0}
        abilities[ability]["total"] += 1
        abilities[ability]["correct"] += 1 if r.get("accuracy_score", 0) >= 1.0 else 0
        abilities[ability]["score_sum"] += r.get("accuracy_score", 0)

    if len(abilities) > 1:
        print("\nPer-ability breakdown:")
        for ab, stats in sorted(abilities.items()):
            acc = stats["correct"] / stats["total"] if stats["total"] else 0
            print(f"  {ab}: {stats['correct']}/{stats['total']} = {acc:.1%}")


def main(argv=None, *, mode=None):
    configure_verifier()
    parser = argparse.ArgumentParser(description="Orchestrator + SubAgent evaluation")
    # Data
    add_dataset_arguments(parser)
    parser.add_argument("--output-dir", required=True, help="Output directory")
    # Skill
    add_skill_argument(parser, mode)
    parser.add_argument(
        "--enable-skill-graph",
        action="store_true",
        help="Enable optional skill_graph.json score propagation during skill routing.",
    )
    # Model
    parser.add_argument("--orchestrator-model", default=None, help="Orchestrator model name")
    parser.add_argument("--orchestrator-endpoint", default=None, help="Orchestrator API endpoint")
    parser.add_argument(
        "--orchestrator-endpoints",
        default=None,
        help="Comma-separated orchestrator endpoint pool. Overrides --orchestrator-endpoint when set.",
    )
    parser.add_argument("--subagent-model", default=None, help="SubAgent model name")
    parser.add_argument("--subagent-endpoint", default=None, help="SubAgent API endpoint")
    parser.add_argument(
        "--subagent-model-candidates",
        default=None,
        help=("SubAgent model choices exposed to the orchestrator. JSON/list file or compact "
              "alias=model@endpoint1,endpoint2#cost#description;..."),
    )
    parser.add_argument(
        "--subagent-default-model-alias",
        default=None,
        help="Default alias used in formatting examples when --subagent-model-candidates is set.",
    )
    parser.add_argument(
        "--subagent-endpoints",
        default=None,
        help="Comma-separated SubAgent endpoint pool. Overrides --subagent-endpoint when set.",
    )
    parser.add_argument("--verifier-model", default=None, help="Verifier model name")
    parser.add_argument("--verifier-endpoint", default=None, help="Verifier API endpoint")
    parser.add_argument("--verifier-api-key", default=None, help="Verifier API key")
    parser.add_argument(
        "--verifier-endpoints",
        default=None,
        help="Comma-separated verifier endpoint pool. Overrides --verifier-endpoint when set.",
    )
    # Limits
    parser.add_argument("--max-orchestrator-turns", type=int, default=5)
    parser.add_argument("--max-subtasks", type=int, default=5)
    parser.add_argument("--max-subagent-turns", type=int, default=15)
    parser.add_argument(
        "--subagent-max-context-tokens",
        type=int,
        default=int(runtime_setting("SUBAGENT_MAX_CONTEXT_TOKENS", 65536)),
        help="SubAgent context budget before forcing a final answer (default: 65536).",
    )
    preserve_thinking_group = parser.add_mutually_exclusive_group()
    preserve_thinking_group.add_argument(
        "--preserve-assistant-thinking",
        dest="preserve_assistant_thinking",
        action="store_true",
        default=preserve_thinking(),
        help="Keep prior assistant reasoning_content inside subsequent message context (default).",
    )
    preserve_thinking_group.add_argument(
        "--no-preserve-assistant-thinking",
        dest="preserve_assistant_thinking",
        action="store_false",
        help="Store reasoning separately and keep only visible content in subsequent message context.",
    )

    parser.add_argument(
        "--subtask-history-image-topk",
        type=int,
        default=0,
        help="Number of prior subtask evidence images to pass to each new subtask (0 = original image only).",
    )
    # Execution
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--random-sample", action="store_true", help="Randomly sample instead of taking first N")
    parser.add_argument("--skip-completed", action="store_true")
    # Skill update
    parser.add_argument("--update-skills", action="store_true", help="Update skill library from trajectories after evaluation")
    # Sampling
    parser.add_argument("--profile", choices=("reference", "aaai27"), default="reference",
                        help="Use the frozen runner defaults or the decoding settings in the AAAI supplement")
    parser.add_argument("--temperature", type=float, default=0.6, help="Agent temperature for the aaai27 profile")
    parser.add_argument("--top-p", type=float, default=0.95, help="Agent top-p for the aaai27 profile")
    parser.add_argument("--max-tokens", type=int, default=8192)
    subagent_thinking_group = parser.add_mutually_exclusive_group()
    subagent_thinking_group.add_argument(
        "--subagent-thinking",
        dest="subagent_thinking",
        action="store_true",
        default=True,
        help="Enable Qwen thinking mode for SubAgent and keep strict output parsing (default).",
    )
    subagent_thinking_group.add_argument(
        "--subagent-no-thinking",
        dest="subagent_thinking",
        action="store_false",
        help="Disable Qwen thinking mode for SubAgent and parse only the single output tag.",
    )

    args = parser.parse_args(argv)
    resolve_dataset(args)
    validate_skill_library(parser, args)

    # Clean kernels left behind by previously killed/failed eval processes before
    # starting new workers. Active kernels whose parent eval process still exists
    # are preserved.
    try:
        stale = cleanup_orphaned_kernel_processes(base_dir=scratch_root())
        if stale:
            print(f"[Run] Cleaned {len(stale)} stale CodeInterpreter kernel process(es) before evaluation")
    except Exception as e:
        print(f"[Run] Warning: stale CodeInterpreter cleanup failed: {e}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Load dataset
    data = load_dataset(args.input_file)
    if args.max_samples:
        if args.random_sample:
            import random
            random.seed(42)
            data = random.sample(data, min(args.max_samples, len(data)))
        else:
            data = data[:args.max_samples]
    print(f"Loaded {len(data)} samples from {args.input_file}")

    # The archived planner and worker used different decoding parameters.
    # The supplement specifies the same temperature and penalty for both roles.
    conference = args.profile == "aaai27"
    top_p = args.top_p if conference else 0.95
    orchestrator_sampling = _agent_sampling(
        args.temperature if conference else 1.0, top_p, args.max_tokens,
        thinking=True, presence_penalty=0.0 if conference else 1.5,
    )
    subagent_sampling = _agent_sampling(
        args.temperature if conference else 0.6, top_p, args.max_tokens,
        thinking=args.subagent_thinking, presence_penalty=0.0,
    )
    if conference:
        args.verifier_model = args.verifier_model or "qwen3.5-27b"

    # Initialize components
    skill_loader = SkillLoader(args.skill_library, enable_graph=args.enable_skill_graph)
    if skill_loader.enabled:
        print(f"Skills enabled: {list(skill_loader.skills.keys())}")
        print(f"Skill graph routing: {'enabled' if args.enable_skill_graph else 'disabled'}")
    else:
        print("Skills disabled (no --skill-library)")

    args.verifier_model = args.verifier_model or os.environ.get("VERIFIER_MODEL_NAME", "qwen3.5-4b")
    args.verifier_endpoint = args.verifier_endpoint or os.environ.get("VERIFIER_END_POINT", "http://localhost:8004/v1")
    args.verifier_api_key = args.verifier_api_key or os.environ.get("VERIFIER_API_KEY", "dummy")

    orchestrator_endpoints = parse_endpoints(args.orchestrator_endpoints)
    subagent_endpoints = parse_endpoints(args.subagent_endpoints)
    verifier_endpoints = parse_endpoints(args.verifier_endpoints)
    if orchestrator_endpoints:
        args.orchestrator_endpoint = orchestrator_endpoints[0]
    if subagent_endpoints:
        args.subagent_endpoint = subagent_endpoints[0]
    if verifier_endpoints:
        args.verifier_endpoint = verifier_endpoints[0]

    router_for_config = build_default_router(
        args.subagent_model_candidates,
        default_model=args.subagent_model,
        default_endpoint=args.subagent_endpoint,
        default_endpoints=subagent_endpoints or ([args.subagent_endpoint] if args.subagent_endpoint else []),
        default_name=args.subagent_default_model_alias,
    )

    orchestrator = _build_orchestrator(
        args,
        skill_loader,
        orchestrator_sampling,
        subagent_sampling,
        subagent_model_router=router_for_config,
    )
    subagent = orchestrator.subagent
    endpoint_pool_size = max(len(orchestrator_endpoints), len(verifier_endpoints), 1)
    if not args.subagent_model_candidates:
        endpoint_pool_size = max(endpoint_pool_size, len(subagent_endpoints), 1)
    orchestrator_pool = []
    for i in range(endpoint_pool_size):
        # Share one router across worker pools so each candidate's endpoint
        # round-robin is global instead of restarting from endpoint[0] per pool.
        subagent_router = router_for_config if args.subagent_model_candidates else None
        orchestrator_pool.append(_build_orchestrator(
            args,
            skill_loader,
            orchestrator_sampling,
            subagent_sampling,
            orchestrator_endpoint=_select_from_pool(orchestrator_endpoints, i),
            subagent_endpoint=_select_from_pool(subagent_endpoints, i),
            verifier_endpoint=_select_from_pool(verifier_endpoints, i),
            subagent_model_router=subagent_router,
        ))
    if endpoint_pool_size > 1:
        print("Endpoint pool enabled:")
        for i, orch in enumerate(orchestrator_pool):
            print(
                f"  pool[{i}]: orchestrator={orch.endpoint}, "
                f"subagent={orch.subagent.default_endpoint}, "
                f"verifier={orch.verifier_endpoint}"
            )

    # Save config
    config = {
        "input_file": args.input_file,
        "profile": args.profile,
        "skill_library": args.skill_library,
        "enable_skill_graph": args.enable_skill_graph,
        "orchestrator_model": orchestrator.model,
        "subagent_model": subagent.default_model,
        "subagent_model_candidates": router_for_config.to_config() if router_for_config else [],
        "orchestrator_endpoints": orchestrator_endpoints or [orchestrator.endpoint],
        "subagent_endpoints": subagent_endpoints or [subagent.default_endpoint],
        "verifier_model": orchestrator.verifier_model,
        "verifier_endpoints": verifier_endpoints or [orchestrator.verifier_endpoint],
        "max_orchestrator_turns": args.max_orchestrator_turns,
        "max_subtasks": args.max_subtasks,
        "max_subagent_turns": args.max_subagent_turns,
        "subagent_max_context_tokens": args.subagent_max_context_tokens,
        "preserve_assistant_thinking": args.preserve_assistant_thinking,
        "subtask_history_image_topk": args.subtask_history_image_topk,
        "num_workers": args.num_workers,
        "subagent_thinking": args.subagent_thinking,
        "subagent_output_parser": "strict" if args.subagent_thinking else "tag_only",
        "sampling_params": {"orchestrator": orchestrator_sampling, "subagent": subagent_sampling},
        "timestamp": datetime.now().isoformat(),
    }
    if orchestrator.verifier_sampling is not None:
        config["sampling_params"]["verifier"] = orchestrator.verifier_sampling
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # Process samples
    results = []
    start_time = time.time()
    _correct_count = 0
    _error_count = 0
    _ability_stats = {}  # ability -> {total, correct}

    def _log_progress(result, sample):
        """Print real-time progress with running accuracy."""
        nonlocal _correct_count, _error_count
        score = result.get("accuracy_score", 0)
        if score >= 1.0:
            _correct_count += 1
        if result.get("error"):
            _error_count += 1
        n = len(results)
        acc = _correct_count / n if n else 0
        elapsed = time.time() - start_time
        speed = elapsed / n if n else 0

        # Per-ability tracking
        ability = result.get("ability", "all")
        if ability not in _ability_stats:
            _ability_stats[ability] = {"total": 0, "correct": 0}
        _ability_stats[ability]["total"] += 1
        if score >= 1.0:
            _ability_stats[ability]["correct"] += 1

        ab_parts = []
        for ab in sorted(_ability_stats):
            s = _ability_stats[ab]
            ab_acc = s["correct"] / s["total"] if s["total"] else 0
            ab_parts.append(f"{ab}={ab_acc:.1%}({s['correct']}/{s['total']})")

        qid = result.get("question_id", "?")
        mark = "✓" if score >= 1.0 else ("✗" if score == 0 else "~")
        print(
            f"  [{n}/{len(data)}] {mark} {qid}: score={score:.1f} | "
            f"acc={acc:.1%}({_correct_count}/{n}) {' '.join(ab_parts)} | "
            f"{speed:.1f}s/sample err={_error_count}",
            flush=True,
        )

    if args.num_workers <= 1:
        for i, sample in enumerate(data):
            print(f"\n[{i+1}/{len(data)}] Processing {sample.get('doc_id', '?')}...")
            result = process_sample(sample, args, orchestrator_pool[i % endpoint_pool_size])
            if result:
                if "ability" in sample:
                    result["ability"] = sample["ability"]
                results.append(result)
                _log_progress(result, sample)
    else:
        with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            futures = {}
            for i, sample in enumerate(data):
                sample_orchestrator = orchestrator_pool[i % endpoint_pool_size]
                future = executor.submit(process_sample, sample, args, sample_orchestrator)
                futures[future] = (i, sample)

            for future in as_completed(futures):
                i, sample = futures[future]
                try:
                    result = future.result()
                    if result:
                        if "ability" in sample:
                            result["ability"] = sample["ability"]
                        results.append(result)
                        _log_progress(result, sample)
                except Exception as e:
                    _error_count += 1
                    print(f"  [ERROR] Sample {i}: {e}")

    elapsed = time.time() - start_time
    print(f"\nTotal time: {elapsed:.1f}s")

    # Save all results
    with open(os.path.join(args.output_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print_summary(results, args.output_dir)

    # Skill update (Trace2Skill)
    if args.update_skills and args.skill_library and results:
        import shutil
        import tempfile
        from pathlib import Path
        from sage.skill_creation.update import SkillUpdater
        library = args.skill_library
        if Path(library).resolve() == SKILL_DIRECTORY:
            library = tempfile.mkdtemp(prefix="refined-skills-", dir=args.output_dir)
            shutil.copytree(args.skill_library, library, dirs_exist_ok=True)
            print(f"Writing refined skills to {library}")
        updater = SkillUpdater(
            skill_library_path=library,
            model=args.orchestrator_model or orchestrator.model,
            endpoint=args.orchestrator_endpoint or orchestrator.endpoint,
        )
        # Attach save_dir to results for updater
        for r in results:
            qid = r.get("question_id", "unknown")
            r["save_dir"] = os.path.join(args.output_dir, str(qid))
        updater.batch_update(results)


if __name__ == "__main__":
    try:
        main()
    finally:
        # Deterministically stop this eval process's Jupyter kernels on normal
        # completion, exceptions, KeyboardInterrupt, or handled SIGTERM/SIGINT.
        shutdown_all_kernels()
