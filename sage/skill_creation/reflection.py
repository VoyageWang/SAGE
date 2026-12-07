"""Rollout reflection utilities for stage-2 skill optimization.

This module only reads existing rollout/evaluation outputs. It does not import
or mutate the orchestrator runtime. The summary is intentionally compact enough
to feed into an LLM-based skill refiner.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def bucket_rollout_result(result: dict) -> str:
    score = float(result.get("accuracy_score") or 0.0)
    num_subtasks = int(result.get("num_subtasks") or 0)
    status_counts = result.get("subtask_output_status_counts") or result.get("subtask_evidence_status_counts") or {}
    if score >= 1.0:
        return "correct"
    if not str(result.get("final_answer", "")).strip():
        return "empty_final_answer"
    if num_subtasks == 0:
        return "no_subtask"
    if status_counts.get("failed", 0) or status_counts.get("format_error", 0):
        return "subagent_failed_or_format"
    if status_counts.get("inconclusive", 0) or status_counts.get("no_answer", 0):
        return "inconclusive_evidence"
    return "completed_but_wrong"


def _iter_result_files(paths: list[str | Path]) -> list[Path]:
    files: list[Path] = []
    for path_like in paths:
        path = Path(path_like)
        if path.is_file() and path.name == "final_result.json":
            files.append(path)
        elif path.exists():
            files.extend(path.glob("**/final_result.json"))
    return sorted(dict.fromkeys(files))


def _extract_delegate_calls(sample_dir: Path) -> tuple[list[dict], list[dict]]:
    history_path = sample_dir / "orchestrator_history.json"
    if not history_path.exists():
        return [], []
    try:
        history = json.loads(history_path.read_text())
    except (OSError, json.JSONDecodeError):
        return [], [{"kind": "history_read_error", "path": str(history_path)}]

    calls: list[dict] = []
    errors: list[dict] = []
    for idx, message in enumerate(history):
        if message.get("role") != "assistant":
            continue
        content = message.get("content") or ""
        matches = _TOOL_CALL_RE.findall(content)
        if "<tool_call>" in content and not matches:
            errors.append(
                {
                    "kind": "unclosed_tool_call",
                    "turn_index": idx,
                    "snippet": content[:240].replace("\n", " "),
                }
            )
        for raw in matches:
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(
                    {
                        "kind": "invalid_tool_call_json",
                        "turn_index": idx,
                        "error": str(exc),
                        "snippet": raw[:240].replace("\n", " "),
                    }
                )
                continue
            args = payload.get("arguments") or {}
            calls.append(
                {
                    "turn_index": idx,
                    "tool_name": payload.get("tool_name") or payload.get("name"),
                    "skill": args.get("skill") or "<missing>",
                    "model": args.get("model") or "<missing>",
                    "instruction": (args.get("instruction") or "")[:500],
                }
            )
    return calls, errors


def _extract_code_snippets(sample_dir: Path, max_per_sample: int = 4) -> list[dict]:
    snippets: list[dict] = []
    for history_path in sorted(sample_dir.glob("subtask_*/subagent_history.json")):
        try:
            history = json.loads(history_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for message in history:
            if message.get("role") != "assistant":
                continue
            content = message.get("content") or ""
            for raw in _TOOL_CALL_RE.findall(content):
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if (payload.get("name") or payload.get("tool_name")) != "code_interpreter":
                    continue
                code = ((payload.get("arguments") or {}).get("code") or "").strip()
                if not code:
                    continue
                snippets.append(
                    {
                        "path": str(history_path),
                        "code": code[:1200],
                        "uses_crop": ".crop(" in code or "crop(" in code,
                        "uses_resize": ".resize(" in code or "resize(" in code,
                        "uses_rotate": ".rotate(" in code or "rotate(" in code,
                        "uses_plot": "plt." in code or "matplotlib" in code,
                    }
                )
                if len(snippets) >= max_per_sample:
                    return snippets
    return snippets


def summarize_rollout_dirs(
    paths: list[str | Path],
    max_examples_per_bucket: int = 5,
    max_examples_per_skill: int = 6,
    include_code: bool = False,
    max_code_examples: int = 40,
) -> dict:
    files = _iter_result_files(paths)
    buckets = Counter()
    skill_calls = Counter()
    model_calls = Counter()
    wrong_by_skill = Counter()
    status_counts = Counter()
    tool_call_error_counts = Counter()
    code_pattern_counts = Counter()
    examples: dict[str, list[dict]] = {}
    examples_by_skill: dict[str, list[dict]] = {}
    code_examples: list[dict] = []

    for file in files:
        try:
            result = json.loads(file.read_text())
        except json.JSONDecodeError:
            continue
        bucket = bucket_rollout_result(result)
        buckets[bucket] += 1
        status_counts.update(result.get("subtask_output_status_counts") or result.get("subtask_evidence_status_counts") or {})
        calls, tool_errors = _extract_delegate_calls(file.parent)
        for error in tool_errors:
            tool_call_error_counts[error["kind"]] += 1
        called_skills = [call.get("skill") or "<missing>" for call in calls]
        called_models = [call.get("model") or "<missing>" for call in calls]
        skill_calls.update(called_skills)
        model_calls.update(called_models)
        if bucket != "correct":
            wrong_by_skill.update(called_skills or ["<no_skill_call>"])

        if include_code and len(code_examples) < max_code_examples:
            for item in _extract_code_snippets(file.parent):
                code_examples.append(
                    {
                        "question_id": result.get("question_id"),
                        "bucket": bucket,
                        **item,
                    }
                )
                if item.get("uses_crop"):
                    code_pattern_counts["crop"] += 1
                if item.get("uses_resize"):
                    code_pattern_counts["resize"] += 1
                if item.get("uses_rotate"):
                    code_pattern_counts["rotate"] += 1
                if item.get("uses_plot"):
                    code_pattern_counts["plot"] += 1
                if len(code_examples) >= max_code_examples:
                    break

        example = {
            "path": str(file),
            "question_id": result.get("question_id"),
            "question": (result.get("question") or "")[:500],
            "score": result.get("accuracy_score"),
            "final_answer": result.get("final_answer"),
            "ground_truth": result.get("ground_truth"),
            "num_subtasks": result.get("num_subtasks"),
            "orchestrator_turns": result.get("orchestrator_turns"),
            "status_counts": result.get("subtask_output_status_counts") or result.get("subtask_evidence_status_counts") or {},
            "called_skills": called_skills,
            "called_models": called_models,
            "instructions": [call.get("instruction", "") for call in calls[:3]],
        }
        examples.setdefault(bucket, [])
        if len(examples[bucket]) < max_examples_per_bucket:
            examples[bucket].append(example)

        if bucket != "correct":
            for skill in called_skills or ["<no_skill_call>"]:
                examples_by_skill.setdefault(skill, [])
                if len(examples_by_skill[skill]) < max_examples_per_skill:
                    examples_by_skill[skill].append(example)

    return {
        "num_results": len(files),
        "buckets": dict(buckets),
        "status_counts": dict(status_counts),
        "skill_calls": dict(skill_calls),
        "model_calls": dict(model_calls),
        "wrong_by_skill": dict(wrong_by_skill),
        "tool_call_error_counts": dict(tool_call_error_counts),
        "examples": examples,
        "examples_by_skill": examples_by_skill,
        "code_pattern_counts": dict(code_pattern_counts),
        "code_examples": code_examples,
    }
