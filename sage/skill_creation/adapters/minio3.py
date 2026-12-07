"""Adapter for benchmark/Mini-o3-Coldstart-Dataset parquet shards."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from ..trace_schema import SkillTrace
from .common import extract_final_answer, extract_first_question, parse_actions


def _iter_parquet_files(paths: Iterable[str | Path]) -> list[Path]:
    files: list[Path] = []
    for path_like in paths:
        path = Path(path_like)
        if path.is_dir():
            files.extend(sorted(path.glob("*.parquet")))
            files.extend(sorted((path / "data").glob("*.parquet")))
        else:
            files.append(path)
    seen = []
    for path in files:
        if path.suffix == ".parquet" and path not in seen:
            seen.append(path)
    return seen


def load_minio3_traces(
    paths: Iterable[str | Path],
    max_records: int | None = None,
    include_sources: set[str] | None = None,
    exclude_sources: set[str] | None = None,
) -> list[SkillTrace]:
    """Load Mini-o3 parquet records as normalized SkillTrace objects.

    Images are intentionally not materialized into the trace to keep skill
    induction lightweight and reproducible. The image_names field preserves the
    source image labels from the dataset.
    """

    import pandas as pd

    traces: list[SkillTrace] = []
    columns = ["conversations", "data_source", "sample_index", "rollout_index", "image_names"]
    for path in _iter_parquet_files(paths):
        df = pd.read_parquet(path, columns=columns)
        for _, row in df.iterrows():
            if max_records is not None and len(traces) >= max_records:
                return traces
            source = str(row["data_source"])
            if include_sources and source not in include_sources:
                continue
            if exclude_sources and source in exclude_sources:
                continue
            try:
                conversations = json.loads(row["conversations"])
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(conversations, list):
                continue
            sample_id = str(row["sample_index"])
            rollout_id = str(row["rollout_index"])
            image_names = [str(x) for x in row["image_names"]]
            traces.append(
                SkillTrace(
                    trace_id=f"minio3:{sample_id}:{rollout_id}",
                    dataset="minio3",
                    source=source,
                    sample_id=sample_id,
                    rollout_id=rollout_id,
                    question=extract_first_question(conversations),
                    answer=extract_final_answer(conversations),
                    image_names=image_names,
                    actions=parse_actions(conversations),
                    metadata={"parquet": str(path)},
                )
            )
    return traces
