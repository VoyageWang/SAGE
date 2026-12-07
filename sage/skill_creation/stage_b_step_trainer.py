"""Step-based rollout-reflection training for skill_creator.

This module borrows the batching idea from XSkill's accumulation loop without
copying its runtime memory-bank design. Each step samples a small train batch,
runs multiple rollouts per sample with the current skill library, reflects the
resulting trajectories into SKILL.md / META_SKILL.md / components/*.py, and
optionally accepts the candidate after dev validation.
"""

from __future__ import annotations

import json
import os
import random
import shlex
import shutil
import signal
import sys
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from .eval_report import summarize_eval_dir
from .reflection import summarize_rollout_dirs
from .rollout_refiner import refine_skill_library_from_rollouts


DEFAULT_RUNNER_TEMPLATE = (
    f"{shlex.quote(sys.executable)} -m sage b2 "
    "--input-file {input_file} --image-folder {image_folder} "
    "--skill-library {skill_library} --num-workers {workers} "
    "--output-dir {output_dir} {runner_extra} 2>&1 | tee {log_file}"
)


@dataclass(frozen=True)
class StageBStepConfig:
    stage1_skill_library: str
    train_input_file: str
    output_dir: str
    image_folder: str = "benchmark"
    dev_input_file: str | None = None
    step_rollouts: int = 32
    rollouts_per_sample: int = 4
    max_steps: int | None = None
    workers: int = 48
    dev_samples: int = 32
    dev_eval_interval: int = 1
    stratify_fields: str = "ability,source"
    seed: int = 42
    runner_template: str = DEFAULT_RUNNER_TEMPLATE
    dev_runner_template: str | None = None
    ood_input_file: str | None = None
    ood_image_folder: str | None = None
    ood_eval_interval: int = 0
    ood_workers: int | None = None
    ood_runner_template: str | None = None
    runner_extra: str = ""
    accept_policy: str = "dev_non_decrease"
    accept_tolerance: float = 0.0
    initial_dev_accuracy: float | None = None
    model: str = "qwen3.5-9b"
    endpoints: str = "http://localhost:8006/v1"
    refine_concurrency: int = 1
    max_tokens_skill: int = 4096
    max_tokens_meta: int = 4096
    enable_thinking: bool = False
    refine_all_skills: bool = False
    include_code: bool = True
    write_components: bool = True
    eval_timeout_seconds: int = 0
    dry_run: bool = False
    overwrite: bool = False


@dataclass(frozen=True)
class StageBStepItem:
    index: int
    sample_id: str
    bucket: str
    source: str
    ability: str
    question: str


def _read_dataset(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    data = json.loads(path.read_text())
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("data", "samples", "examples", "items"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    raise ValueError(f"Unsupported dataset format in {path}; expected JSON list, JSONL, or dict with data/samples/examples/items")


def _write_dataset(samples: Sequence[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(list(samples), indent=2, ensure_ascii=False) + "\n")


def _sample_id(sample: dict, index: int) -> str:
    for key in ("doc_id", "question_id", "sample_id", "id"):
        value = sample.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return str(index)


def _question(sample: dict) -> str:
    for key in ("question", "problem", "prompt", "query"):
        value = sample.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _field_value(sample: dict, field: str) -> str:
    value = sample.get(field)
    if value is None and isinstance(sample.get("metadata"), dict):
        value = sample["metadata"].get(field)
    if value is None and field == "source":
        value = sample.get("data_source") or sample.get("dataset")
    if value is None:
        value = "all"
    text = str(value).strip()
    return text or "all"


def _parse_fields(value: str | Sequence[str] | None) -> tuple[str, ...]:
    if value is None:
        return ("ability", "source")
    if isinstance(value, str):
        fields = tuple(item.strip() for item in value.split(",") if item.strip())
    else:
        fields = tuple(str(item).strip() for item in value if str(item).strip())
    return fields or ("ability", "source")


def _bucket(sample: dict, fields: Sequence[str]) -> str:
    return "::".join(_field_value(sample, field) for field in fields)


def _balanced_order(samples: Sequence[dict], fields: Sequence[str], seed: int) -> list[int]:
    buckets: dict[str, list[int]] = {}
    for idx, sample in enumerate(samples):
        buckets.setdefault(_bucket(sample, fields), []).append(idx)

    rng = random.Random(seed)
    for indices in buckets.values():
        rng.shuffle(indices)

    order: list[int] = []
    active = sorted(buckets)
    positions = {name: 0 for name in active}
    while active:
        next_active: list[str] = []
        for name in active:
            pos = positions[name]
            indices = buckets[name]
            if pos < len(indices):
                order.append(indices[pos])
                positions[name] = pos + 1
            if positions[name] < len(indices):
                next_active.append(name)
        active = next_active
    return order


def _make_batches(samples: Sequence[dict], samples_per_step: int, fields: Sequence[str], seed: int, max_steps: int | None) -> list[list[int]]:
    if samples_per_step <= 0:
        raise ValueError("samples_per_step must be positive")
    if not samples:
        return []

    if max_steps is None:
        order = _balanced_order(samples, fields, seed)
        return [order[i:i + samples_per_step] for i in range(0, len(order), samples_per_step)]

    batches: list[list[int]] = []
    epoch = 0
    order: list[int] = []
    cursor = 0
    while len(batches) < max_steps:
        batch: list[int] = []
        while len(batch) < samples_per_step:
            if cursor >= len(order):
                order = _balanced_order(samples, fields, seed + epoch)
                cursor = 0
                epoch += 1
            remaining = samples_per_step - len(batch)
            take = min(remaining, len(order) - cursor)
            batch.extend(order[cursor:cursor + take])
            cursor += take
        batches.append(batch)
    return batches


def _describe_items(samples: Sequence[dict], indices: Sequence[int], fields: Sequence[str]) -> list[StageBStepItem]:
    rows = []
    for local_idx, sample_idx in enumerate(indices):
        sample = samples[sample_idx]
        rows.append(
            StageBStepItem(
                index=sample_idx,
                sample_id=_sample_id(sample, sample_idx),
                bucket=_bucket(sample, fields),
                source=_field_value(sample, "source"),
                ability=_field_value(sample, "ability"),
                question=_question(sample)[:300],
            )
        )
    return rows


def _quote(value: str | Path | int | float | None) -> str:
    return shlex.quote("" if value is None else str(value))


def _render_command(template: str, *, input_file: Path, image_folder: str, skill_library: Path, output_dir: Path, log_file: Path, workers: int, step: int, rollout: str, tag: str, runner_extra: str) -> str:
    mapping = {
        "input_file": _quote(input_file),
        "image_folder": _quote(image_folder),
        "skill_library": _quote(skill_library),
        "output_dir": _quote(output_dir),
        "log_file": _quote(log_file),
        "workers": _quote(workers),
        "step": _quote(step),
        "rollout": _quote(rollout),
        "tag": _quote(tag),
        "runner_extra": runner_extra.strip(),
    }
    return template.format(**mapping).strip()


def _write_run_script(path: Path, command: str, cwd: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        f"cd {_quote(cwd)}\n"
        f"{command}\n"
    )
    path.chmod(0o755)


def _run_script(path: Path, timeout_seconds: int = 0) -> dict:
    proc = subprocess.Popen(["bash", str(path)], start_new_session=True)
    try:
        return_code = proc.wait(timeout=timeout_seconds if timeout_seconds > 0 else None)
        return {"returncode": return_code, "timed_out": False}
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        return {"returncode": proc.returncode, "timed_out": True}


def _summarize_eval_with_status(
    output_dir: Path,
    log_file: Path,
    run_status: dict,
    *,
    expected_total: int | None = None,
) -> dict:
    summary = summarize_eval_dir(output_dir, log_file)
    if expected_total is not None:
        summary["expected_total"] = expected_total
        summary["complete"] = summary.get("total") == expected_total
        summary["missing"] = max(0, expected_total - int(summary.get("total") or 0))
    summary["runner_returncode"] = run_status.get("returncode")
    summary["runner_timed_out"] = bool(run_status.get("timed_out"))
    return summary


def _copytree_replace(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _should_accept(policy: str, candidate_accuracy: float | None, previous_accuracy: float | None, tolerance: float) -> tuple[bool, str]:
    if policy == "always":
        return True, "accept_policy_always"
    if candidate_accuracy is None:
        return False, "missing_dev_accuracy"
    if previous_accuracy is None:
        return True, "first_dev_score"
    if policy == "dev_non_decrease":
        ok = candidate_accuracy + tolerance >= previous_accuracy
        return ok, "dev_non_decrease" if ok else "dev_regression"
    if policy == "dev_improve":
        ok = candidate_accuracy > previous_accuracy + tolerance
        return ok, "dev_improve" if ok else "dev_not_improved"
    raise ValueError(f"Unknown accept_policy={policy}")


def _accuracy_from_eval(eval_summary: dict | None) -> float | None:
    if not eval_summary:
        return None
    if eval_summary.get("complete") is False:
        return None
    value = eval_summary.get("accuracy")
    return float(value) if value is not None else None


def _run_monitor_eval(
    *,
    template: str,
    input_file: Path,
    image_folder: str,
    skill_library: Path,
    output_dir: Path,
    log_file: Path,
    workers: int,
    step: int | str,
    rollout: str,
    tag: str,
    runner_extra: str,
    script_path: Path,
    repo_root: Path,
    dry_run: bool,
    timeout_seconds: int = 0,
    expected_total: int | None = None,
) -> dict:
    command = _render_command(
        template,
        input_file=input_file,
        image_folder=image_folder,
        skill_library=skill_library,
        output_dir=output_dir,
        log_file=log_file,
        workers=workers,
        step=step,
        rollout=rollout,
        tag=tag,
        runner_extra=runner_extra,
    )
    _write_run_script(script_path, command, repo_root)
    summary = None
    run_status = {"returncode": None, "timed_out": False}
    if not dry_run:
        run_status = _run_script(script_path, timeout_seconds)
        summary = _summarize_eval_with_status(output_dir, log_file, run_status, expected_total=expected_total)
    return {
        "script": str(script_path),
        "output_dir": str(output_dir),
        "log_file": str(log_file),
        "summary": summary,
        "runner_status": run_status,
    }


def write_stage_b_step_training(config: StageBStepConfig) -> dict:
    if config.step_rollouts <= 0 or config.rollouts_per_sample <= 0:
        raise ValueError("step_rollouts and rollouts_per_sample must be positive")
    if config.step_rollouts % config.rollouts_per_sample != 0:
        raise ValueError("step_rollouts must be divisible by rollouts_per_sample")
    if config.accept_policy != "always" and not config.dev_input_file and not config.dry_run:
        raise ValueError("dev_input_file is required for dev-based accept policies; use accept_policy=always to skip dev validation")
    if config.dev_eval_interval < 0:
        raise ValueError("dev_eval_interval must be non-negative")
    if config.accept_policy != "always" and config.dev_input_file and config.dev_samples and config.dev_eval_interval <= 0:
        raise ValueError("dev_eval_interval must be positive for dev-based accept policies")
    if config.ood_eval_interval < 0:
        raise ValueError("ood_eval_interval must be non-negative")
    if config.ood_eval_interval > 0 and not config.ood_input_file:
        raise ValueError("ood_input_file is required when ood_eval_interval > 0")

    out = Path(config.output_dir)
    if out.exists():
        if not config.overwrite:
            raise FileExistsError(f"{out} already exists; pass overwrite=True/--overwrite to replace it")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    train_samples = _read_dataset(config.train_input_file)
    dev_samples = _read_dataset(config.dev_input_file) if config.dev_input_file else []
    fields = _parse_fields(config.stratify_fields)
    desired_samples_per_step = config.step_rollouts // config.rollouts_per_sample
    samples_per_step = min(desired_samples_per_step, len(train_samples)) if train_samples else desired_samples_per_step
    train_batches = _make_batches(train_samples, samples_per_step, fields, config.seed, config.max_steps)

    dev_indices = _balanced_order(dev_samples, fields, config.seed + 10_000)[: max(0, config.dev_samples)] if dev_samples and config.dev_samples else []
    dev_batch = [dev_samples[idx] for idx in dev_indices]
    if dev_batch:
        _write_dataset(dev_batch, out / "dev_fixed.json")

    current_skill_library = out / "skill_library"
    _copytree_replace(Path(config.stage1_skill_library), current_skill_library)
    dev_selected_skill_library = out / "dev_selected_skill_library"
    _copytree_replace(current_skill_library, dev_selected_skill_library)

    report = {
        "mode": "stage_b_step_rollout_reflection",
        "config": asdict(config),
        "desired_samples_per_step": desired_samples_per_step,
        "samples_per_step": samples_per_step,
        "train_total": len(train_samples),
        "dev_total": len(dev_samples),
        "dev_fixed_size": len(dev_batch),
        "dev_eval_interval": config.dev_eval_interval,
        "steps": [],
        "final_skill_library": str(current_skill_library),
        "dev_selected_skill_library": str(dev_selected_skill_library),
    }
    (out / "train_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    previous_dev_accuracy = config.initial_dev_accuracy
    repo_root = Path.cwd()
    logs_dir = out / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    ood_monitor_enabled = bool(config.ood_input_file) and config.ood_eval_interval > 0
    ood_image_folder = config.ood_image_folder or config.image_folder
    ood_workers = int(config.ood_workers or config.workers)
    ood_template = config.ood_runner_template or config.dev_runner_template or config.runner_template
    ood_expected_total = len(_read_dataset(config.ood_input_file)) if ood_monitor_enabled and config.ood_input_file else None
    ood_records: list[dict] = []
    if ood_monitor_enabled:
        report["ood_monitor"] = ood_records
        report["ood_monitor_config"] = {
            "input_file": config.ood_input_file,
            "image_folder": ood_image_folder,
            "eval_interval": config.ood_eval_interval,
            "workers": ood_workers,
            "selection_role": "monitor_only_not_used_for_acceptance",
        }

    baseline_dev_summary = None
    if (
        dev_batch
        and previous_dev_accuracy is None
        and config.accept_policy != "always"
        and not config.dry_run
    ):
        baseline_template = config.dev_runner_template or config.runner_template
        baseline_out = out / "baseline_dev_eval"
        baseline_log = logs_dir / "baseline_dev.log"
        baseline_command = _render_command(
            baseline_template,
            input_file=out / "dev_fixed.json",
            image_folder=config.image_folder,
            skill_library=current_skill_library,
            output_dir=baseline_out,
            log_file=baseline_log,
            workers=config.workers,
            step="baseline",
            rollout="dev",
            tag="stageb_baseline_dev",
            runner_extra=config.runner_extra,
        )
        baseline_script = out / "run_baseline_dev.sh"
        _write_run_script(baseline_script, baseline_command, repo_root)
        baseline_run_status = _run_script(baseline_script, config.eval_timeout_seconds)
        baseline_dev_summary = _summarize_eval_with_status(
            baseline_out,
            baseline_log,
            baseline_run_status,
            expected_total=len(dev_batch),
        )
        previous_dev_accuracy = _accuracy_from_eval(baseline_dev_summary)
        (out / "baseline_dev_summary.json").write_text(
            json.dumps(baseline_dev_summary, indent=2, ensure_ascii=False) + "\n"
        )
        report["baseline_dev_summary"] = baseline_dev_summary
        report["baseline_dev_accuracy"] = previous_dev_accuracy
        report["best_or_current_dev_accuracy"] = previous_dev_accuracy
        (out / "train_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    if ood_monitor_enabled:
        ood_entry = _run_monitor_eval(
            template=ood_template,
            input_file=Path(config.ood_input_file),
            image_folder=ood_image_folder,
            skill_library=current_skill_library,
            output_dir=out / "ood_monitor" / "baseline",
            log_file=logs_dir / "ood_baseline.log",
            workers=ood_workers,
            step="baseline",
            rollout="ood",
            tag="stageb_baseline_ood",
            runner_extra=config.runner_extra,
            script_path=out / "run_ood_baseline.sh",
            repo_root=repo_root,
            dry_run=config.dry_run,
            timeout_seconds=config.eval_timeout_seconds,
            expected_total=ood_expected_total,
        )
        ood_entry.update({"step": "baseline", "library": "current_before_stage_b", "selection_role": "monitor_only_not_used_for_acceptance"})
        ood_records.append(ood_entry)
        (out / "ood_baseline_summary.json").write_text(json.dumps(ood_entry.get("summary"), indent=2, ensure_ascii=False) + "\n")
        (out / "train_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    for step_idx, batch_indices in enumerate(train_batches):
        step_dir = out / f"step_{step_idx:04d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        skill_before = step_dir / "skill_before"
        _copytree_replace(current_skill_library, skill_before)

        batch_samples = [train_samples[idx] for idx in batch_indices]
        train_input = step_dir / "train_batch.json"
        _write_dataset(batch_samples, train_input)
        step_manifest = [asdict(item) for item in _describe_items(train_samples, batch_indices, fields)]
        (step_dir / "manifest.json").write_text(json.dumps(step_manifest, indent=2, ensure_ascii=False) + "\n")

        rollout_dirs: list[str] = []
        commands: list[dict] = []
        for rollout_idx in range(config.rollouts_per_sample):
            rollout_tag = f"rollout_{rollout_idx}"
            rollout_out = step_dir / "rollouts" / rollout_tag
            rollout_log = logs_dir / f"step_{step_idx:04d}_{rollout_tag}.log"
            command = _render_command(
                config.runner_template,
                input_file=train_input,
                image_folder=config.image_folder,
                skill_library=current_skill_library,
                output_dir=rollout_out,
                log_file=rollout_log,
                workers=config.workers,
                step=step_idx,
                rollout=rollout_tag,
                tag=f"stageb_step{step_idx:04d}_{rollout_tag}",
                runner_extra=config.runner_extra,
            )
            script_path = step_dir / f"run_{rollout_tag}.sh"
            _write_run_script(script_path, command, repo_root)
            command_record = {"kind": "train_rollout", "rollout": rollout_idx, "script": str(script_path), "output_dir": str(rollout_out), "log_file": str(rollout_log)}
            commands.append(command_record)
            rollout_dirs.append(str(rollout_out))
            if not config.dry_run:
                command_record["runner_status"] = _run_script(script_path, config.eval_timeout_seconds)

        train_reflection = summarize_rollout_dirs(rollout_dirs, include_code=config.include_code) if not config.dry_run else {}
        (step_dir / "train_reflection.json").write_text(json.dumps(train_reflection, indent=2, ensure_ascii=False) + "\n")

        candidate_dir = step_dir / "candidate"
        refine_report = {}
        if not config.dry_run:
            refine_report = refine_skill_library_from_rollouts(
                stage1_skill_library=current_skill_library,
                rollout_dirs=rollout_dirs,
                output_dir=candidate_dir,
                model=config.model,
                endpoints=config.endpoints,
                concurrency=config.refine_concurrency,
                max_tokens_skill=config.max_tokens_skill,
                max_tokens_meta=config.max_tokens_meta,
                enable_thinking=config.enable_thinking,
                refine_all_skills=config.refine_all_skills,
                include_code=config.include_code,
                write_components=config.write_components,
            )

        candidate_skill_library = candidate_dir / "skill_library"
        if not config.dry_run and candidate_skill_library.exists():
            # Provisional working update. It is committed only at dev intervals;
            # otherwise it can be rolled back to the last dev-selected library.
            _copytree_replace(candidate_skill_library, current_skill_library)

        dev_summary = None
        is_last_step = step_idx == len(train_batches) - 1
        should_run_dev = bool(dev_batch) and config.dev_eval_interval > 0 and (
            ((step_idx + 1) % config.dev_eval_interval == 0) or is_last_step
        )
        if should_run_dev:
            dev_template = config.dev_runner_template or config.runner_template
            dev_out = step_dir / "dev_eval"
            dev_log = logs_dir / f"step_{step_idx:04d}_dev.log"
            dev_command = _render_command(
                dev_template,
                input_file=out / "dev_fixed.json",
                image_folder=config.image_folder,
                skill_library=current_skill_library,
                output_dir=dev_out,
                log_file=dev_log,
                workers=config.workers,
                step=step_idx,
                rollout="dev",
                tag=f"stageb_step{step_idx:04d}_dev",
                runner_extra=config.runner_extra,
            )
            dev_script = step_dir / "run_dev.sh"
            _write_run_script(dev_script, dev_command, repo_root)
            commands.append({"kind": "dev_eval", "script": str(dev_script), "output_dir": str(dev_out), "log_file": str(dev_log)})
            if not config.dry_run:
                dev_run_status = _run_script(dev_script, config.eval_timeout_seconds)
                dev_summary = _summarize_eval_with_status(
                    dev_out,
                    dev_log,
                    dev_run_status,
                    expected_total=len(dev_batch),
                )
                (step_dir / "dev_summary.json").write_text(json.dumps(dev_summary, indent=2, ensure_ascii=False) + "\n")

        candidate_accuracy = _accuracy_from_eval(dev_summary)
        dev_accuracy_before = previous_dev_accuracy
        if config.dry_run:
            accepted = False
            accept_reason = "dry_run"
        elif not dev_batch or config.accept_policy == "always":
            accepted = True
            accept_reason = "accept_policy_always_or_no_dev"
        elif should_run_dev:
            accepted, accept_reason = _should_accept(config.accept_policy, candidate_accuracy, previous_dev_accuracy, config.accept_tolerance)
            if accepted:
                _copytree_replace(current_skill_library, dev_selected_skill_library)
                previous_dev_accuracy = candidate_accuracy if candidate_accuracy is not None else previous_dev_accuracy
            else:
                _copytree_replace(dev_selected_skill_library, current_skill_library)
        else:
            accepted = None
            accept_reason = "pending_dev_interval"

        ood_step_entry = None
        if ood_monitor_enabled and ((step_idx + 1) % config.ood_eval_interval == 0):
            ood_step_entry = _run_monitor_eval(
                template=ood_template,
                input_file=Path(config.ood_input_file),
                image_folder=ood_image_folder,
                skill_library=current_skill_library,
                output_dir=out / "ood_monitor" / f"step_{step_idx:04d}_current",
                log_file=logs_dir / f"step_{step_idx:04d}_ood_current.log",
                workers=ood_workers,
                step=step_idx,
                rollout="ood_current",
                tag=f"stageb_step{step_idx:04d}_ood_current",
                runner_extra=config.runner_extra,
                script_path=step_dir / "run_ood_current.sh",
                repo_root=repo_root,
                dry_run=config.dry_run,
                timeout_seconds=config.eval_timeout_seconds,
                expected_total=ood_expected_total,
            )
            ood_step_entry.update({
                "step": step_idx,
                "library": "current_after_acceptance_decision",
                "accepted_this_step": accepted,
                "selection_role": "monitor_only_not_used_for_acceptance",
            })
            ood_records.append(ood_step_entry)
            (step_dir / "ood_monitor_summary.json").write_text(json.dumps(ood_step_entry.get("summary"), indent=2, ensure_ascii=False) + "\n")

        step_report = {
            "step": step_idx,
            "accepted": accepted,
            "accept_reason": accept_reason,
            "previous_dev_accuracy": dev_accuracy_before,
            "candidate_dev_accuracy": candidate_accuracy,
            "current_dev_accuracy": previous_dev_accuracy,
            "dev_evaluated": should_run_dev,
            "dev_eval_interval": config.dev_eval_interval,
            "train_batch_size": len(batch_samples),
            "rollouts_per_sample": config.rollouts_per_sample,
            "step_rollouts": len(batch_samples) * config.rollouts_per_sample,
            "skill_before": str(skill_before),
            "candidate_skill_library": str(candidate_skill_library),
            "current_skill_library": str(current_skill_library),
            "commands": commands,
            "refine_report": refine_report,
            "train_reflection_summary": {
                "num_results": train_reflection.get("num_results"),
                "buckets": train_reflection.get("buckets", {}),
                "wrong_by_skill": train_reflection.get("wrong_by_skill", {}),
                "code_pattern_counts": train_reflection.get("code_pattern_counts", {}),
            },
            "dev_summary": dev_summary,
            "ood_monitor_summary": ood_step_entry.get("summary") if ood_step_entry else None,
        }
        (step_dir / "step_report.json").write_text(json.dumps(step_report, indent=2, ensure_ascii=False) + "\n")
        report["steps"].append(step_report)
        report["best_or_current_dev_accuracy"] = previous_dev_accuracy
        if ood_monitor_enabled:
            report["ood_monitor"] = ood_records
        (out / "train_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    (out / "README.md").write_text(
        "# Stage-B Step Rollout Reflection\n\n"
        "This run performs iterative rollout-reflection updates. Each step samples "
        f"{samples_per_step} train samples, runs {config.rollouts_per_sample} rollouts per sample "
        f"({config.step_rollouts} total trajectories), reflects SKILL.md/META_SKILL.md/components, "
        "and commits or rolls back the working library at configured dev-validation intervals.\n\n"
        f"- Initial skill library: `{config.stage1_skill_library}`\n"
        f"- Final/current skill library: `{current_skill_library}`\n"
        f"- Train input: `{config.train_input_file}`\n"
        f"- Dev input: `{config.dev_input_file or ''}`\n"
        f"- OOD monitor input: `{config.ood_input_file or ''}`; interval={config.ood_eval_interval}\n"
    )
    return report
