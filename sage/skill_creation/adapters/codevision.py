"""Adapter for benchmark/CodeVision-SFT trajectories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from ..trace_schema import SkillTrace
from .common import extract_final_answer, extract_first_question, parse_actions


def _as_list(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("records", "data", "examples", "results"):
            if isinstance(payload.get(key), list):
                return payload[key]
        return [payload]
    raise TypeError(f"Unsupported CodeVision payload: {type(payload)!r}")


def load_codevision_traces(path: str | Path, max_records: int | None = None) -> list[SkillTrace]:
    """Load CodeVision SFT records as normalized SkillTrace objects."""

    path = Path(path)
    rows = _as_list(json.loads(path.read_text()))
    traces: list[SkillTrace] = []
    for idx, row in enumerate(rows):
        if max_records is not None and len(traces) >= max_records:
            break
        conversations = row.get("conversations") or []
        if not isinstance(conversations, list):
            continue
        metadata = {}
        raw_metadata = row.get("metadata")
        if isinstance(raw_metadata, str):
            try:
                metadata = json.loads(raw_metadata)
            except json.JSONDecodeError:
                metadata = {"raw_metadata": raw_metadata}
        elif isinstance(raw_metadata, dict):
            metadata = raw_metadata
        sample_id = str(metadata.get("sample_id") or row.get("id") or idx)
        answer = str(metadata.get("answer") or extract_final_answer(conversations))
        image_names = [str(x) for x in row.get("images", [])]
        traces.append(
            SkillTrace(
                trace_id=f"codevision:{sample_id}",
                dataset="codevision",
                source=str(metadata.get("tool") or metadata.get("scenario") or "codevision"),
                sample_id=sample_id,
                rollout_id="0",
                question=extract_first_question(conversations),
                answer=answer,
                image_names=image_names,
                actions=parse_actions(conversations),
                metadata=metadata,
            )
        )
    return traces
