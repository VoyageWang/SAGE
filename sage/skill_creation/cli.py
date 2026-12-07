"""Command line interface for reproducible skill creation."""

from __future__ import annotations

from sage.settings import SKILL_DIRECTORY

import argparse
import math
import json
from pathlib import Path

from .adapters import load_codevision_traces, load_minio3_traces
from .builder import build_meta_skill, build_skill_card, load_records, load_skill_card, render_skill_card, write_skill_library
from .candidate_builder import build_candidate_skill_library
from .operation_miner import summarize_traces
from .operations import OPERATION_RULES
from .reflection import summarize_rollout_dirs
from .rollout_refiner import refine_skill_library_from_rollouts
from .llm_skill_writer import write_llm_skill_library
from .ontology_free_writer import write_ontology_free_skill_library
from .sampler import category_quota_sample_traces, stratified_sample_traces, write_sampling_report
from .split_builder import write_stage_b_splits
from .stage_b_step_trainer import StageBStepConfig, write_stage_b_step_training
from .two_stage_trainer import write_two_stage_skill_library


def _existing_skill_cards(skill_library: Path):
    cards = []
    for path in sorted(skill_library.glob("*/SKILL.md")):
        cards.append(load_skill_card(path))
    return cards


def _parse_csv_set(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {item.strip() for item in value.split(",") if item.strip()}


def _load_split_manifest_keys(path: str | None, split_part: str = "train") -> set[tuple[str, str, str]] | None:
    if not path:
        return None
    data = json.loads(Path(path).read_text())
    if split_part == "all":
        rows = list(data.get("train", [])) + list(data.get("dev", []))
    else:
        rows = list(data.get(split_part, []))
    keys: set[tuple[str, str, str]] = set()
    for row in rows:
        dataset = str(row.get("dataset", ""))
        source = str(row.get("source", ""))
        sample_id = str(row.get("sample_id", ""))
        if dataset and source and sample_id:
            keys.add((dataset, source, sample_id))
    return keys


def _filter_traces_by_manifest(traces: list, keys: set[tuple[str, str, str]] | None) -> tuple[list, dict | None]:
    if keys is None:
        return traces, None
    before = len(traces)
    filtered = [t for t in traces if (str(t.dataset), str(t.source), str(t.sample_id)) in keys]
    report = {
        "split_manifest_filter": True,
        "allowed_keys": len(keys),
        "before_filter": before,
        "after_filter": len(filtered),
    }
    if before and not filtered:
        raise SystemExit(
            "split manifest filter matched zero traces; check dataset/source/sample_id alignment"
        )
    return filtered, report


def _load_sft_traces(args) -> list:
    traces = []
    has_codevision = bool(args.codevision)
    has_minio3 = bool(args.minio3)
    num_sources = int(has_codevision) + int(has_minio3)
    sampling = getattr(args, "sampling", "head")
    per_dataset_limit = args.max_records_per_dataset
    if sampling in {"stratified", "category_quota"}:
        # Categorized modes must see the full candidate pool unless the caller
        # explicitly caps each dataset. The final max_records limit is applied
        # after bucket construction.
        per_dataset_limit = args.max_records_per_dataset
    elif per_dataset_limit is None and args.max_records is not None and num_sources > 1:
        per_dataset_limit = math.ceil(args.max_records / num_sources)
    adapter_limit = per_dataset_limit if sampling in {"stratified", "category_quota"} else (per_dataset_limit or args.max_records)
    if args.codevision:
        traces.extend(load_codevision_traces(args.codevision, max_records=adapter_limit))
    if args.minio3:
        traces.extend(
            load_minio3_traces(
                args.minio3,
                max_records=adapter_limit,
                include_sources=_parse_csv_set(args.include_sources),
                exclude_sources=_parse_csv_set(args.exclude_sources),
            )
        )

    split_keys = _load_split_manifest_keys(
        getattr(args, "split_manifest", None),
        getattr(args, "split_part", "train"),
    )
    traces, split_filter_report = _filter_traces_by_manifest(traces, split_keys)

    if sampling == "stratified":
        traces, report = stratified_sample_traces(
            traces,
            max_records=args.max_records,
            fields=getattr(args, "stratify_fields", None),
            dedupe_samples=getattr(args, "dedupe_samples", False),
        )
    elif sampling == "category_quota":
        traces, report = category_quota_sample_traces(
            traces,
            max_records=args.max_records,
            fields=getattr(args, "stratify_fields", None),
            dedupe_samples=getattr(args, "dedupe_samples", False),
            samples_per_bucket=getattr(args, "samples_per_bucket", None),
            min_per_bucket=getattr(args, "min_per_bucket", 1),
        )
    else:
        selected_size = len(traces[: args.max_records] if args.max_records is not None else traces)
        report = {
            "sampling": "head",
            "max_records": args.max_records,
            "selected_size": selected_size,
        }
    if sampling not in {"stratified", "category_quota"} and args.max_records is not None:
        traces = traces[: args.max_records]
    if split_filter_report:
        report["split_manifest_filter"] = split_filter_report
        report["split_part"] = getattr(args, "split_part", "train")
    args._sampling_report = report
    return traces


def _add_sampling_args(parser) -> None:
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--max-records-per-dataset", type=int, default=None)
    parser.add_argument(
        "--sampling",
        choices=["head", "stratified", "category_quota"],
        default="head",
        help="Training-pool sampling mode. 'head' preserves legacy truncation; 'stratified' does round-robin; 'category_quota' enforces per-bucket quotas.",
    )
    parser.add_argument(
        "--stratify-fields",
        default="operation,source",
        help="Comma-separated fields for stratified sampling. Supported: dataset,source,operation.",
    )
    parser.add_argument(
        "--dedupe-samples",
        action="store_true",
        help="For categorized sampling, keep only the first rollout per dataset/source/sample_id.",
    )
    parser.add_argument(
        "--samples-per-bucket",
        type=int,
        default=None,
        help="For category_quota sampling, take up to this many records from every non-empty bucket. Overrides max-records-derived quotas.",
    )
    parser.add_argument(
        "--min-per-bucket",
        type=int,
        default=1,
        help="For category_quota sampling with --max-records, guarantee at least this many records per non-empty bucket.",
    )


def _write_run_sampling_report(args) -> None:
    report = getattr(args, "_sampling_report", None)
    if not report:
        return
    output_dir = getattr(args, "output_dir", None)
    if output_dir:
        write_sampling_report(report, Path(output_dir) / "sampling_report.json")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Build reproducible visual skill drafts from training-side records.")
    sub = parser.add_subparsers(dest="command", required=True)

    induce = sub.add_parser("induce", help="Group successful training records and write SKILL.md drafts.")
    induce.add_argument("--input", nargs="+", required=True, help="Training-side JSON/JSONL record files.")
    induce.add_argument("--output-dir", required=True, help="Directory for induced skill library drafts.")

    meta = sub.add_parser("build-meta", help="Build compact META_SKILL.md from known operation cards.")
    meta.add_argument("--skill-library", default=str(SKILL_DIRECTORY), help="Existing skill library path.")
    meta.add_argument("--output", required=True, help="Output META_SKILL.md path.")

    card = sub.add_parser("render-card", help="Render one deterministic skill card template.")
    card.add_argument("--operation", required=True, choices=[r.name for r in OPERATION_RULES])
    card.add_argument("--output", required=True, help="Output SKILL.md path.")

    inspect = sub.add_parser("inspect-sft", help="Inspect SFT datasets after adapter normalization.")
    inspect.add_argument("--codevision", help="Path to CodeVision codevision_sft.json.")
    inspect.add_argument("--minio3", nargs="*", help="Mini-o3 parquet files or dataset directory.")
    _add_sampling_args(inspect)
    inspect.add_argument("--include-sources", help="Comma-separated Mini-o3 data_source allowlist.")
    inspect.add_argument("--exclude-sources", help="Comma-separated Mini-o3 data_source blocklist.")
    inspect.add_argument("--split-manifest", help="Optional Stage-B split manifest.json; only matching traces from --split-part are kept.")
    inspect.add_argument("--split-part", choices=["train", "dev", "all"], default="train")
    inspect.add_argument("--output", help="Optional JSON summary path.")

    distill = sub.add_parser(
        "distill-sft",
        help="Ablation only: copy a base skill library and append SFT-mined notes/components.",
    )
    distill.add_argument("--codevision", help="Path to CodeVision codevision_sft.json.")
    distill.add_argument("--minio3", nargs="*", help="Mini-o3 parquet files or dataset directory.")
    _add_sampling_args(distill)
    distill.add_argument("--include-sources", help="Comma-separated Mini-o3 data_source allowlist.")
    distill.add_argument("--exclude-sources", help="Comma-separated Mini-o3 data_source blocklist.")
    distill.add_argument("--base-skill-library", default=str(SKILL_DIRECTORY))
    distill.add_argument(
        "--copy-base",
        action="store_true",
        help="Required. This command copies the base library; use train-skills for from-scratch generation.",
    )
    distill.add_argument("--output-dir", required=True, help="Output run dir for the generated skill library.")
    distill.add_argument("--no-synthesize-components", action="store_true", help="Disable deterministic generated_helpers.py synthesis.")

    train = sub.add_parser("train-skills", help="Use an LLM to write a from-scratch skill library from SFT traces.")
    train.add_argument("--codevision", help="Path to CodeVision codevision_sft.json.")
    train.add_argument("--minio3", nargs="*", help="Mini-o3 parquet files or dataset directory.")
    _add_sampling_args(train)
    train.add_argument("--include-sources", help="Comma-separated Mini-o3 data_source allowlist.")
    train.add_argument("--exclude-sources", help="Comma-separated Mini-o3 data_source blocklist.")
    train.add_argument("--split-manifest", help="Optional Stage-B split manifest.json; only matching traces from --split-part are kept for Stage A.")
    train.add_argument("--split-part", choices=["train", "dev", "all"], default="train")
    train.add_argument("--output-dir", required=True, help="Output run dir. Existing dir is replaced.")
    train.add_argument("--model", default="qwen3.5-9b")
    train.add_argument("--endpoints", default="http://localhost:8006/v1", help="Comma-separated OpenAI-compatible endpoints.")
    train.add_argument("--concurrency", type=int, default=1, help="Small value recommended while eval services are running.")
    train.add_argument("--min-count", type=int, default=1, help="Minimum mined traces required to generate a skill.")
    train.add_argument("--max-ops", type=int, default=None, help="Optional cap on number of operations to generate.")
    train.add_argument("--max-tokens-skill", type=int, default=4096)
    train.add_argument("--max-tokens-meta", type=int, default=4096)
    train.add_argument("--enable-thinking", action="store_true", help="Enable model thinking while writing skills. Default is disabled for deterministic document generation.")
    train.add_argument("--include-operations", help="Comma-separated operation seeds to generate even when no trace matched them, e.g. color_identification,object_locator.")
    train.add_argument("--no-synthesize-components", action="store_true", help="Disable deterministic generated_helpers.py synthesis.")

    train_free = sub.add_parser("train-skills-free", help="Ontology-free Stage A: discover skill names/types from SFT traces without fixed operation taxonomy.")
    train_free.add_argument("--codevision", help="Path to CodeVision codevision_sft.json.")
    train_free.add_argument("--minio3", nargs="*", help="Mini-o3 parquet files or dataset directory.")
    _add_sampling_args(train_free)
    train_free.add_argument("--include-sources", help="Comma-separated Mini-o3 data_source allowlist.")
    train_free.add_argument("--exclude-sources", help="Comma-separated Mini-o3 data_source blocklist.")
    train_free.add_argument("--split-manifest", help="Optional Stage-B split manifest.json; only matching traces from --split-part are kept for Stage A.")
    train_free.add_argument("--split-part", choices=["train", "dev", "all"], default="train")
    train_free.add_argument("--output-dir", required=True, help="Output run dir. Existing dir is replaced.")
    train_free.add_argument("--model", default="qwen3.5-9b")
    train_free.add_argument("--endpoints", default="http://localhost:8006/v1", help="Comma-separated OpenAI-compatible endpoints.")
    train_free.add_argument("--concurrency", type=int, default=1, help="Small value recommended while eval services are running.")
    train_free.add_argument("--batch-size", type=int, default=64, help="Number of traces per local discovery prompt.")
    train_free.add_argument("--max-local-candidates", type=int, default=6)
    train_free.add_argument("--final-min-skills", type=int, default=6)
    train_free.add_argument("--final-max-skills", type=int, default=10)
    train_free.add_argument("--max-tokens-discovery", type=int, default=4096)
    train_free.add_argument("--max-tokens-merge", type=int, default=8192)
    train_free.add_argument("--max-tokens-skill", type=int, default=4096)
    train_free.add_argument("--max-tokens-meta", type=int, default=4096)
    train_free.add_argument("--enable-thinking", action="store_true", help="Enable model thinking while writing skills. Default is disabled for deterministic document generation.")
    train_free.add_argument("--no-synthesize-components", action="store_true", help="Disable component synthesis. Ontology-free mode disables initial component synthesis by default.")

    two_stage = sub.add_parser("train-two-stage", help="Legacy SFT two-pass draft: generate then refine from the same SFT trace statistics. Not rollout reflection.")
    two_stage.add_argument("--codevision", help="Path to CodeVision codevision_sft.json.")
    two_stage.add_argument("--minio3", nargs="*", help="Mini-o3 parquet files or dataset directory.")
    _add_sampling_args(two_stage)
    two_stage.add_argument("--include-sources", help="Comma-separated Mini-o3 data_source allowlist.")
    two_stage.add_argument("--exclude-sources", help="Comma-separated Mini-o3 data_source blocklist.")
    two_stage.add_argument("--output-dir", required=True, help="Output run dir. Existing dir is replaced.")
    two_stage.add_argument("--model", default="qwen3.5-9b")
    two_stage.add_argument("--endpoints", default="http://localhost:8006/v1", help="Comma-separated OpenAI-compatible endpoints.")
    two_stage.add_argument("--concurrency", type=int, default=1, help="Small value recommended while eval services are running.")
    two_stage.add_argument("--min-count", type=int, default=1, help="Minimum mined traces required to generate a skill.")
    two_stage.add_argument("--max-ops", type=int, default=None, help="Optional cap on number of operations to generate.")
    two_stage.add_argument("--max-tokens-skill", type=int, default=4096)
    two_stage.add_argument("--max-tokens-meta", type=int, default=4096)
    two_stage.add_argument("--enable-thinking", action="store_true", help="Enable model thinking while writing skills. Default is disabled for deterministic document generation.")
    two_stage.add_argument("--include-operations", help="Comma-separated operation seeds to generate even when no trace matched them.")
    two_stage.add_argument("--synthesize-components", action="store_true", help="Enable deterministic generated_helpers.py synthesis in stage 1. Disabled by default for prompt-only skill training.")

    reflect = sub.add_parser("reflect-rollouts", help="Bucket existing rollout/eval outputs for skill iteration diagnostics.")
    reflect.add_argument("--input", nargs="+", required=True, help="Rollout dirs or final_result.json files to summarize.")
    reflect.add_argument("--output", required=True, help="Output JSON report path.")
    reflect.add_argument("--include-code", action="store_true", help="Also sample subagent code_interpreter snippets for component analysis.")

    split = sub.add_parser("write-stage-b-splits", help="Build orchestrator-ready train/dev eval JSON for Stage-B skill optimization.")
    split.add_argument("--codevision-dir", default="benchmark/CodeVision-SFT", help="Directory containing codevision_sft.json and codevision-images.zip.")
    split.add_argument("--minio3-dir", default="benchmark/Mini-o3-Coldstart-Dataset", help="Directory containing Mini-o3 data/*.parquet.")
    split.add_argument("--output-dir", required=True, help="Output dir for train/dev JSON, images, manifest, and split_report.json.")
    split.add_argument("--train-size", type=int, default=1024)
    split.add_argument("--dev-size", type=int, default=128)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--include-sources", help="Comma-separated Mini-o3 data_source allowlist.")
    split.add_argument("--exclude-sources", help="Comma-separated Mini-o3 data_source blocklist.")
    split.add_argument("--no-codevision", action="store_true", help="Do not include CodeVision-SFT.")
    split.add_argument("--no-minio3", action="store_true", help="Do not include Mini-o3.")
    split.add_argument("--overwrite", action="store_true")

    rollout_refine = sub.add_parser(
        "refine-from-rollouts",
        help="True Stage-B: refine a Stage-1 skill library from current-system train/dev rollout trajectories.",
    )
    rollout_refine.add_argument("--stage1-skill-library", required=True, help="Stage-1 skill_library directory to copy and refine.")
    rollout_refine.add_argument("--rollouts", nargs="+", required=True, help="One or more train/dev rollout output dirs or final_result.json files.")
    rollout_refine.add_argument("--output-dir", required=True, help="Output run dir. Existing dir is replaced.")
    rollout_refine.add_argument("--model", default="qwen3.5-9b")
    rollout_refine.add_argument("--endpoints", default="http://localhost:8006/v1", help="Comma-separated OpenAI-compatible endpoints.")
    rollout_refine.add_argument("--concurrency", type=int, default=1, help="Small value recommended while eval services are running.")
    rollout_refine.add_argument("--max-tokens-skill", type=int, default=4096)
    rollout_refine.add_argument("--max-tokens-meta", type=int, default=4096)
    rollout_refine.add_argument("--enable-thinking", action="store_true", help="Enable model thinking while reflecting skills. Default is disabled for deterministic document generation.")
    rollout_refine.add_argument("--refine-all-skills", action="store_true", help="Refine every skill, not only skills implicated by failures.")
    rollout_refine.add_argument("--no-code", action="store_true", help="Do not sample subagent code snippets from rollout histories.")
    rollout_refine.add_argument("--no-components", action="store_true", help="Do not write rollout-reflected reusable helper components.")

    stage_b_steps = sub.add_parser(
        "train-stage-b-steps",
        help="Step-based Stage-B rollout reflection: sample train batches, run multi-rollout, refine, and dev-validate.",
    )
    stage_b_steps.add_argument("--stage1-skill-library", required=True, help="Initial Stage-A skill_library directory.")
    stage_b_steps.add_argument("--train-input-file", required=True, help="Train dataset JSON/JSONL used for skill updates.")
    stage_b_steps.add_argument("--dev-input-file", help="Held-in dev dataset JSON/JSONL used for accept/reject validation.")
    stage_b_steps.add_argument("--ood-input-file", help="OOD monitor dataset JSON/JSONL. Monitor only; not used for accept/reject.")
    stage_b_steps.add_argument("--ood-image-folder", help="Image folder for OOD monitor. Defaults to --image-folder.")
    stage_b_steps.add_argument("--ood-eval-interval", type=int, default=0, help="Run OOD monitor before Stage-B and after every N steps. 0 disables.")
    stage_b_steps.add_argument("--ood-workers", type=int, default=None, help="Workers for OOD monitor eval. Defaults to --workers.")
    stage_b_steps.add_argument("--ood-runner-template", default=None, help="Optional shell command template for OOD monitor; defaults to dev/train runner template.")
    stage_b_steps.add_argument("--output-dir", required=True, help="Output run dir. Use --overwrite to replace it.")
    stage_b_steps.add_argument("--image-folder", default="benchmark")
    stage_b_steps.add_argument("--step-rollouts", type=int, default=32, help="Total train rollout trajectories per update step.")
    stage_b_steps.add_argument("--rollouts-per-sample", type=int, default=4, help="Independent train rollouts per sampled item.")
    stage_b_steps.add_argument("--max-steps", type=int, default=None, help="Optional number of update steps. If omitted, one pass over train input is used.")
    stage_b_steps.add_argument("--workers", type=int, default=48, help="Workers passed to the rollout runner.")
    stage_b_steps.add_argument("--dev-samples", type=int, default=32, help="Fixed dev-mini size for step accept/reject. Set 0 to skip dev runs.")
    stage_b_steps.add_argument("--dev-eval-interval", type=int, default=1, help="Run dev accept/reject every N Stage-B steps. Final step is always evaluated when dev is enabled.")
    stage_b_steps.add_argument("--stratify-fields", default="ability,source", help="Comma-separated sample fields used for balanced train/dev sampling.")
    stage_b_steps.add_argument("--seed", type=int, default=42)
    stage_b_steps.add_argument("--runner-template", default=None, help="Shell command template for train rollout. Placeholders include {input_file}, {skill_library}, {output_dir}, {log_file}, {workers}, {runner_extra}.")
    stage_b_steps.add_argument("--dev-runner-template", default=None, help="Optional shell command template for dev eval; defaults to --runner-template.")
    stage_b_steps.add_argument("--runner-extra", default="", help="Raw extra args appended inside the default runner template.")
    stage_b_steps.add_argument("--accept-policy", choices=["always", "dev_non_decrease", "dev_improve"], default="dev_non_decrease")
    stage_b_steps.add_argument("--accept-tolerance", type=float, default=0.0)
    stage_b_steps.add_argument("--initial-dev-accuracy", type=float, default=None)
    stage_b_steps.add_argument("--model", default="qwen3.5-9b")
    stage_b_steps.add_argument("--endpoints", default="http://localhost:8006/v1", help="Comma-separated OpenAI-compatible endpoints for skill reflection.")
    stage_b_steps.add_argument("--refine-concurrency", type=int, default=1)
    stage_b_steps.add_argument("--max-tokens-skill", type=int, default=4096)
    stage_b_steps.add_argument("--max-tokens-meta", type=int, default=4096)
    stage_b_steps.add_argument("--enable-thinking", action="store_true")
    stage_b_steps.add_argument("--refine-all-skills", action="store_true")
    stage_b_steps.add_argument("--no-code", action="store_true", help="Do not sample subagent code snippets for component analysis.")
    stage_b_steps.add_argument("--no-components", action="store_true", help="Do not write rollout-reflected components.")
    stage_b_steps.add_argument("--eval-timeout-seconds", type=int, default=0, help="Timeout for each eval/rollout runner script. 0 disables timeout.")
    stage_b_steps.add_argument("--dry-run", action="store_true", help="Write step manifests/scripts only; do not run rollouts or refine.")
    stage_b_steps.add_argument("--overwrite", action="store_true", help="Replace output dir if it already exists.")

    queue = sub.add_parser("write-eval-queue", help="Write a reproducible orchestrator eval queue for a candidate skill library.")
    queue.add_argument("--skill-library", required=True, help="Candidate skill_library directory to evaluate.")
    queue.add_argument("--tag", required=True, help="Output/log tag for this experiment.")
    queue.add_argument("--output", required=True, help="Queue shell script path to write.")
    queue.add_argument("--benches", default="vstar", help="Space/comma separated benches, e.g. 'vstar hr4k hr8k'.")
    queue.add_argument("--runs", type=int, default=1, help="Number of serial runs per bench.")
    queue.add_argument("--workers", type=int, default=12, help="Workers per run.")
    queue.add_argument("--endpoints", default="http://localhost:8006/v1,http://localhost:8007/v1,http://localhost:8008/v1")
    queue.add_argument("--verifier-endpoints", default="http://localhost:8004/v1")
    queue.add_argument("--verifier-model", default="qwen3.5-4b")
    queue.add_argument("--max-samples", default=None, help="Optional max samples passed to run_orchestrator.sh.")

    summarize = sub.add_parser("summarize-evals", help="Summarize eval output dirs for candidate comparisons.")
    summarize.add_argument("--eval", nargs="+", required=True, help="Eval output directories.")
    summarize.add_argument("--logs", nargs="*", default=None, help="Optional log files aligned with --eval.")
    summarize.add_argument("--output", required=True, help="Output JSON report path.")

    args = parser.parse_args(argv)
    if args.command == "induce":
        records = load_records(args.input)
        write_skill_library(records, args.output_dir)
    elif args.command == "build-meta":
        cards = _existing_skill_cards(Path(args.skill_library))
        Path(args.output).write_text(build_meta_skill(cards))
    elif args.command == "render-card":
        Path(args.output).write_text(render_skill_card(build_skill_card(args.operation)))
    elif args.command == "inspect-sft":
        traces = _load_sft_traces(args)
        summary = summarize_traces(traces)
        if getattr(args, "_sampling_report", None):
            summary["sampling_report"] = args._sampling_report
        text = json.dumps(summary, indent=2, ensure_ascii=False)
        if args.output:
            Path(args.output).write_text(text + "\n")
        print(text)
    elif args.command == "distill-sft":
        if not args.copy_base:
            raise SystemExit(
                "distill-sft is a base-library augmentation ablation and copies existing skills. "
                "Pass --copy-base to make that explicit, or use train-skills for from-scratch skill construction."
            )
        traces = _load_sft_traces(args)
        result = build_candidate_skill_library(
            traces,
            args.output_dir,
            base_skill_library=args.base_skill_library,
            copy_base=True,
            synthesize_code_components=not args.no_synthesize_components,
        )
        _write_run_sampling_report(args)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.command == "train-skills-free":
        traces = _load_sft_traces(args)
        result = write_ontology_free_skill_library(
            traces,
            args.output_dir,
            model=args.model,
            endpoints=args.endpoints,
            concurrency=args.concurrency,
            batch_size=args.batch_size,
            max_local_candidates=args.max_local_candidates,
            final_min_skills=args.final_min_skills,
            final_max_skills=args.final_max_skills,
            max_tokens_discovery=args.max_tokens_discovery,
            max_tokens_merge=args.max_tokens_merge,
            max_tokens_skill=args.max_tokens_skill,
            max_tokens_meta=args.max_tokens_meta,
            enable_thinking=args.enable_thinking,
            synthesize_code_components=not args.no_synthesize_components,
        )
        _write_run_sampling_report(args)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.command == "reflect-rollouts":
        result = summarize_rollout_dirs(args.input, include_code=args.include_code)
        Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.command == "write-stage-b-splits":
        codevision_dir = Path(args.codevision_dir)
        minio3_dir = Path(args.minio3_dir)
        result = write_stage_b_splits(
            output_dir=args.output_dir,
            codevision=None if args.no_codevision else codevision_dir / "codevision_sft.json",
            codevision_zip=None if args.no_codevision else codevision_dir / "codevision-images.zip",
            minio3=None if args.no_minio3 else [minio3_dir / "data"],
            train_size=args.train_size,
            dev_size=args.dev_size,
            seed=args.seed,
            include_sources=_parse_csv_set(args.include_sources),
            exclude_sources=_parse_csv_set(args.exclude_sources),
            overwrite=args.overwrite,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.command == "refine-from-rollouts":
        result = refine_skill_library_from_rollouts(
            stage1_skill_library=args.stage1_skill_library,
            rollout_dirs=args.rollouts,
            output_dir=args.output_dir,
            model=args.model,
            endpoints=args.endpoints,
            concurrency=args.concurrency,
            max_tokens_skill=args.max_tokens_skill,
            max_tokens_meta=args.max_tokens_meta,
            enable_thinking=args.enable_thinking,
            refine_all_skills=args.refine_all_skills,
            include_code=not args.no_code,
            write_components=not args.no_components,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.command == "train-stage-b-steps":
        from .stage_b_step_trainer import DEFAULT_RUNNER_TEMPLATE

        config = StageBStepConfig(
            stage1_skill_library=args.stage1_skill_library,
            train_input_file=args.train_input_file,
            dev_input_file=args.dev_input_file,
            ood_input_file=args.ood_input_file,
            ood_image_folder=args.ood_image_folder,
            ood_eval_interval=args.ood_eval_interval,
            ood_workers=args.ood_workers,
            ood_runner_template=args.ood_runner_template,
            output_dir=args.output_dir,
            image_folder=args.image_folder,
            step_rollouts=args.step_rollouts,
            rollouts_per_sample=args.rollouts_per_sample,
            max_steps=args.max_steps,
            workers=args.workers,
            dev_samples=args.dev_samples,
            dev_eval_interval=args.dev_eval_interval,
            stratify_fields=args.stratify_fields,
            seed=args.seed,
            runner_template=args.runner_template or DEFAULT_RUNNER_TEMPLATE,
            dev_runner_template=args.dev_runner_template,
            runner_extra=args.runner_extra,
            accept_policy=args.accept_policy,
            accept_tolerance=args.accept_tolerance,
            initial_dev_accuracy=args.initial_dev_accuracy,
            model=args.model,
            endpoints=args.endpoints,
            refine_concurrency=args.refine_concurrency,
            max_tokens_skill=args.max_tokens_skill,
            max_tokens_meta=args.max_tokens_meta,
            enable_thinking=args.enable_thinking,
            refine_all_skills=args.refine_all_skills,
            include_code=not args.no_code,
            write_components=not args.no_components,
            eval_timeout_seconds=args.eval_timeout_seconds,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
        )
        result = write_stage_b_step_training(config)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.command == "write-eval-queue":
        from .eval_queue import write_eval_queue

        result = write_eval_queue(
            output=args.output,
            skill_library=args.skill_library,
            tag=args.tag,
            benches=args.benches,
            runs=args.runs,
            workers=args.workers,
            endpoints=args.endpoints,
            verifier_endpoints=args.verifier_endpoints,
            verifier_model=args.verifier_model,
            max_samples=args.max_samples,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.command == "summarize-evals":
        from .eval_report import summarize_eval_dirs

        logs = args.logs or []
        pairs = []
        for idx, eval_dir in enumerate(args.eval):
            log_path = logs[idx] if idx < len(logs) else None
            pairs.append((eval_dir, log_path))
        result = summarize_eval_dirs(pairs)
        Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.command == "train-skills":
        traces = _load_sft_traces(args)
        result = write_llm_skill_library(
            traces,
            args.output_dir,
            model=args.model,
            endpoints=args.endpoints,
            concurrency=args.concurrency,
            min_count=args.min_count,
            max_ops=args.max_ops,
            max_tokens_skill=args.max_tokens_skill,
            max_tokens_meta=args.max_tokens_meta,
            synthesize_code_components=not args.no_synthesize_components,
            enable_thinking=args.enable_thinking,
            include_operations=sorted(_parse_csv_set(args.include_operations) or []),
        )
        _write_run_sampling_report(args)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.command == "train-two-stage":
        traces = _load_sft_traces(args)
        result = write_two_stage_skill_library(
            traces,
            args.output_dir,
            model=args.model,
            endpoints=args.endpoints,
            concurrency=args.concurrency,
            min_count=args.min_count,
            max_ops=args.max_ops,
            max_tokens_skill=args.max_tokens_skill,
            max_tokens_meta=args.max_tokens_meta,
            synthesize_code_components=args.synthesize_components,
            enable_thinking=args.enable_thinking,
            include_operations=sorted(_parse_csv_set(args.include_operations) or []),
        )
        _write_run_sampling_report(args)
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
