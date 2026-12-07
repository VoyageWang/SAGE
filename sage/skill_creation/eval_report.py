"""Summarize eval outputs for skill-creator candidate comparisons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .reflection import summarize_rollout_dirs


LOG_PATTERNS = {
    "format_error": "Format error",
    "empty_content_retry": "Empty content retry",
    "empty_content_none": "Empty content after",
    "inconclusive": "INCONCLUSIVE",
    "api_timeout": "API timeout",
    "repetitive_code": "Repetitive code",
}


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _summarize_log(path: Path | None) -> dict:
    if not path or not path.exists():
        return {}
    text = path.read_text(errors="replace")
    return {name: text.count(pattern) for name, pattern in LOG_PATTERNS.items()}


def summarize_eval_dir(path: str | Path, log_path: str | Path | None = None) -> dict:
    """Summarize one orchestrator eval output directory."""

    eval_dir = Path(path)
    summary = _read_json(eval_dir / "summary.json")
    reflection = summarize_rollout_dirs([eval_dir])
    log_summary = _summarize_log(Path(log_path) if log_path else None)

    total = summary.get("total_samples") or reflection.get("num_results") or 0
    correct = summary.get("correct_ge_1.0")
    if correct is None:
        correct = reflection.get("buckets", {}).get("correct", 0)
    accuracy = summary.get("accuracy_ge_1.0")
    if accuracy is None and total:
        accuracy = correct / total

    return {
        "path": str(eval_dir),
        "log": str(log_path) if log_path else "",
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "avg_subtasks": summary.get("avg_subtasks"),
        "errors": summary.get("errors"),
        "buckets": reflection.get("buckets", {}),
        "log_counts": log_summary,
    }


def summarize_eval_dirs(items: Iterable[tuple[str | Path, str | Path | None]]) -> dict:
    rows = [summarize_eval_dir(path, log_path) for path, log_path in items]
    return {"runs": rows}
