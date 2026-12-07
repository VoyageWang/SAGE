"""Build train/dev eval splits for Stage-B skill optimization.

The output is ordinary orchestrator input JSON plus a local image folder. Images
are materialized only for selected samples so CodeVision's large zip does not
need to be fully extracted.
"""

from __future__ import annotations

import json
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence
from zipfile import ZipFile

from .adapters.common import extract_final_answer, extract_first_question, parse_actions
from .operation_miner import infer_operation_from_trace
from .trace_schema import SkillTrace


_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass
class EvalSplitCandidate:
    dataset: str
    source: str
    sample_id: str
    rollout_id: str
    question: str
    answer: str
    operation: str
    image_names: list[str]
    ref: dict
    metadata: dict = field(default_factory=dict)

    @property
    def doc_id(self) -> str:
        return _safe_id(f"skill_{self.dataset}_{self.sample_id}")

    @property
    def bucket(self) -> str:
        return f"{self.dataset}::{self.source}::{self.operation}"


def _safe_id(value: str) -> str:
    text = _SAFE_RE.sub("_", str(value)).strip("_")
    return text[:180] or "sample"


def _as_list(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("records", "data", "examples", "results"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
        return [payload]
    raise TypeError(f"Unsupported JSON payload: {type(payload)!r}")


def _trace_for_operation(dataset: str, source: str, sample_id: str, rollout_id: str, question: str, answer: str, conversations: list[dict], metadata: dict) -> SkillTrace:
    return SkillTrace(
        trace_id=f"{dataset}:{sample_id}:{rollout_id}",
        dataset=dataset,
        source=source,
        sample_id=sample_id,
        rollout_id=rollout_id,
        question=question,
        answer=answer,
        actions=parse_actions(conversations),
        metadata=metadata,
    )


def load_codevision_candidates(path: str | Path, zip_path: str | Path | None = None) -> list[EvalSplitCandidate]:
    path = Path(path)
    rows = _as_list(json.loads(path.read_text()))
    zip_names: set[str] | None = None
    if zip_path and Path(zip_path).exists():
        with ZipFile(zip_path) as zf:
            zip_names = set(zf.namelist())

    candidates: list[EvalSplitCandidate] = []
    seen: set[tuple[str, str]] = set()
    for idx, row in enumerate(rows):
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
        source = str(metadata.get("tool") or metadata.get("scenario") or "codevision")
        key = ("codevision", sample_id)
        if key in seen:
            continue
        seen.add(key)
        image_names = [str(x) for x in row.get("images", []) if str(x)]
        if not image_names:
            continue
        if zip_names is not None and any(name not in zip_names for name in image_names):
            continue
        question = str(metadata.get("question") or extract_first_question(conversations)).strip()
        answer = str(metadata.get("answer") or extract_final_answer(conversations)).strip()
        if not question or not answer:
            continue
        trace = _trace_for_operation("codevision", source, sample_id, "0", question, answer, conversations, metadata)
        candidates.append(
            EvalSplitCandidate(
                dataset="codevision",
                source=source,
                sample_id=sample_id,
                rollout_id="0",
                question=question,
                answer=answer,
                operation=infer_operation_from_trace(trace),
                image_names=image_names,
                ref={"kind": "codevision", "json": str(path), "zip": str(zip_path or ""), "row_index": idx},
                metadata=metadata,
            )
        )
    return candidates


def _iter_parquet_files(paths: Iterable[str | Path]) -> list[Path]:
    files: list[Path] = []
    for path_like in paths:
        path = Path(path_like)
        if path.is_dir():
            files.extend(sorted(path.glob("*.parquet")))
            files.extend(sorted((path / "data").glob("*.parquet")))
        else:
            files.append(path)
    seen: list[Path] = []
    for path in files:
        if path.suffix == ".parquet" and path not in seen:
            seen.append(path)
    return seen


def load_minio3_candidates(paths: Iterable[str | Path], include_sources: set[str] | None = None, exclude_sources: set[str] | None = None) -> list[EvalSplitCandidate]:
    import pandas as pd

    candidates: list[EvalSplitCandidate] = []
    seen: set[tuple[str, str, str]] = set()
    columns = ["conversations", "data_source", "sample_index", "rollout_index", "image_names"]
    for parquet_path in _iter_parquet_files(paths):
        df = pd.read_parquet(parquet_path, columns=columns)
        for row_pos, row in enumerate(df.itertuples(index=False)):
            conversations_raw, source, sample_index, rollout_index, image_names_raw = row
            source = str(source)
            if include_sources and source not in include_sources:
                continue
            if exclude_sources and source in exclude_sources:
                continue
            sample_id = str(sample_index)
            rollout_id = str(rollout_index)
            key = ("minio3", source, sample_id)
            if key in seen:
                continue
            seen.add(key)
            try:
                conversations = json.loads(conversations_raw)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(conversations, list):
                continue
            image_names = [str(x) for x in image_names_raw]
            if not image_names:
                continue
            question = extract_first_question(conversations).strip()
            answer = extract_final_answer(conversations).strip()
            if not question or not answer:
                continue
            metadata = {"parquet": str(parquet_path)}
            trace = _trace_for_operation("minio3", source, sample_id, rollout_id, question, answer, conversations, metadata)
            candidates.append(
                EvalSplitCandidate(
                    dataset="minio3",
                    source=source,
                    sample_id=sample_id,
                    rollout_id=rollout_id,
                    question=question,
                    answer=answer,
                    operation=infer_operation_from_trace(trace),
                    image_names=image_names,
                    ref={"kind": "minio3", "parquet": str(parquet_path), "row_pos": row_pos},
                    metadata=metadata,
                )
            )
    return candidates


def _balanced_order(candidates: Sequence[EvalSplitCandidate], seed: int) -> list[int]:
    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, item in enumerate(candidates):
        buckets[item.bucket].append(idx)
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


def _select_train_dev(candidates: Sequence[EvalSplitCandidate], train_size: int, dev_size: int, seed: int) -> tuple[list[EvalSplitCandidate], list[EvalSplitCandidate], dict]:
    if train_size < 0 or dev_size < 0:
        raise ValueError("train_size and dev_size must be non-negative")
    order = _balanced_order(candidates, seed)
    selected = [candidates[idx] for idx in order[: train_size + dev_size]]
    selected_by_bucket = Counter(item.bucket for item in selected)
    total_selected = len(selected)
    if total_selected == 0:
        return [], [], {"selected_by_bucket": {}, "dev_quota_by_bucket": {}}

    raw_quotas = {bucket: dev_size * count / total_selected for bucket, count in selected_by_bucket.items()}
    dev_quota = {bucket: min(selected_by_bucket[bucket], int(raw_quotas[bucket])) for bucket in selected_by_bucket}
    remaining = min(dev_size, total_selected) - sum(dev_quota.values())
    ranked = sorted(
        selected_by_bucket,
        key=lambda b: (raw_quotas[b] - int(raw_quotas[b]), selected_by_bucket[b], b),
        reverse=True,
    )
    while remaining > 0 and ranked:
        progressed = False
        for bucket in ranked:
            if remaining <= 0:
                break
            if dev_quota[bucket] >= selected_by_bucket[bucket]:
                continue
            dev_quota[bucket] += 1
            remaining -= 1
            progressed = True
        if not progressed:
            break

    dev_seen = Counter()
    train: list[EvalSplitCandidate] = []
    dev: list[EvalSplitCandidate] = []
    for item in selected:
        if dev_seen[item.bucket] < dev_quota.get(item.bucket, 0):
            dev.append(item)
            dev_seen[item.bucket] += 1
        else:
            train.append(item)
    if len(train) > train_size:
        train = train[:train_size]
    return train, dev, {"selected_by_bucket": dict(selected_by_bucket), "dev_quota_by_bucket": dict(dev_quota)}


def _copy_codevision_images(items: Sequence[EvalSplitCandidate], image_root: Path) -> dict:
    by_zip: dict[str, list[EvalSplitCandidate]] = defaultdict(list)
    for item in items:
        zip_path = item.ref.get("zip") or ""
        by_zip[zip_path].append(item)
    errors = []
    copied = 0
    rel_by_doc: dict[str, list[str]] = {}
    for zip_path, bucket_items in by_zip.items():
        if not zip_path or not Path(zip_path).exists():
            for item in bucket_items:
                errors.append({"doc_id": item.doc_id, "error": "missing_codevision_zip", "zip": zip_path})
            continue
        with ZipFile(zip_path) as zf:
            for item in bucket_items:
                rels = []
                for image_name in item.image_names:
                    try:
                        data = zf.read(image_name)
                    except KeyError:
                        errors.append({"doc_id": item.doc_id, "image": image_name, "error": "missing_zip_entry"})
                        continue
                    out_rel = Path("codevision") / item.doc_id / Path(image_name).name
                    out_path = image_root / out_rel
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_bytes(data)
                    rels.append(out_rel.as_posix())
                    copied += 1
                rel_by_doc[item.doc_id] = rels
    return {"rel_by_doc": rel_by_doc, "errors": errors, "copied": copied}


def _copy_minio3_images(items: Sequence[EvalSplitCandidate], image_root: Path) -> dict:
    import pandas as pd

    by_parquet: dict[str, list[EvalSplitCandidate]] = defaultdict(list)
    for item in items:
        by_parquet[item.ref["parquet"]].append(item)
    errors = []
    copied = 0
    rel_by_doc: dict[str, list[str]] = {}
    for parquet_path, bucket_items in by_parquet.items():
        wanted = {int(item.ref["row_pos"]): item for item in bucket_items}
        df = pd.read_parquet(parquet_path, columns=["images", "image_names"])
        for row_pos, item in wanted.items():
            if row_pos >= len(df):
                errors.append({"doc_id": item.doc_id, "error": "row_pos_out_of_range", "parquet": parquet_path, "row_pos": row_pos})
                continue
            row = df.iloc[row_pos]
            rels = []
            for img_idx, payload in enumerate(row["images"]):
                name = str(row["image_names"][img_idx]) if img_idx < len(row["image_names"]) else f"image_{img_idx}.jpg"
                data = payload.get("bytes") if isinstance(payload, dict) else None
                if not data:
                    errors.append({"doc_id": item.doc_id, "image": name, "error": "missing_image_bytes"})
                    continue
                out_rel = Path("minio3") / item.doc_id / Path(name).name
                out_path = image_root / out_rel
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(data)
                rels.append(out_rel.as_posix())
                copied += 1
            rel_by_doc[item.doc_id] = rels
    return {"rel_by_doc": rel_by_doc, "errors": errors, "copied": copied}


def _to_eval_rows(items: Sequence[EvalSplitCandidate], rel_by_doc: dict[str, list[str]]) -> list[dict]:
    rows = []
    for item in items:
        images = rel_by_doc.get(item.doc_id, [])
        if not images:
            continue
        rows.append(
            {
                "doc_id": item.doc_id,
                "question_id": item.doc_id,
                "problem": "<image>\n" + item.question,
                "images": images,
                "solution": item.answer,
                "data_source": item.source,
                "ability": item.operation,
                "skill_creator": {
                    "dataset": item.dataset,
                    "sample_id": item.sample_id,
                    "rollout_id": item.rollout_id,
                    "source": item.source,
                    "operation": item.operation,
                    "bucket": item.bucket,
                },
            }
        )
    return rows


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_stage_b_splits(
    output_dir: str | Path,
    codevision: str | Path | None = None,
    codevision_zip: str | Path | None = None,
    minio3: Sequence[str | Path] | None = None,
    train_size: int = 1024,
    dev_size: int = 128,
    seed: int = 42,
    include_sources: set[str] | None = None,
    exclude_sources: set[str] | None = None,
    overwrite: bool = False,
) -> dict:
    out = Path(output_dir)
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"{out} already exists; pass --overwrite to replace it")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    image_root = out / "images"

    candidates: list[EvalSplitCandidate] = []
    source_reports = {}
    if codevision:
        codevision_zip = codevision_zip or Path(codevision).with_name("codevision-images.zip")
        items = load_codevision_candidates(codevision, codevision_zip)
        candidates.extend(items)
        source_reports["codevision"] = {"candidates": len(items), "zip": str(codevision_zip)}
    if minio3:
        items = load_minio3_candidates(minio3, include_sources=include_sources, exclude_sources=exclude_sources)
        candidates.extend(items)
        source_reports["minio3"] = {"candidates": len(items), "paths": [str(x) for x in minio3]}

    candidates = sorted(candidates, key=lambda x: (x.dataset, x.source, x.operation, x.sample_id))
    train_items, dev_items, split_meta = _select_train_dev(candidates, train_size=train_size, dev_size=dev_size, seed=seed)
    selected = train_items + dev_items

    rel_by_doc: dict[str, list[str]] = {}
    copy_reports = {}
    codevision_items = [item for item in selected if item.dataset == "codevision"]
    if codevision_items:
        report = _copy_codevision_images(codevision_items, image_root)
        rel_by_doc.update(report.pop("rel_by_doc"))
        copy_reports["codevision"] = report
    minio3_items = [item for item in selected if item.dataset == "minio3"]
    if minio3_items:
        report = _copy_minio3_images(minio3_items, image_root)
        rel_by_doc.update(report.pop("rel_by_doc"))
        copy_reports["minio3"] = report

    train_rows = _to_eval_rows(train_items, rel_by_doc)
    dev_rows = _to_eval_rows(dev_items, rel_by_doc)
    _write_json(out / "train_skill_update.json", train_rows)
    _write_json(out / "dev_skill_select.json", dev_rows)

    manifest = {
        "train": [asdict(item) for item in train_items],
        "dev": [asdict(item) for item in dev_items],
    }
    _write_json(out / "manifest.json", manifest)

    report = {
        "mode": "stage_b_eval_split",
        "output_dir": str(out),
        "image_folder": str(image_root),
        "train_file": str(out / "train_skill_update.json"),
        "dev_file": str(out / "dev_skill_select.json"),
        "requested": {"train_size": train_size, "dev_size": dev_size, "seed": seed},
        "actual": {"train": len(train_rows), "dev": len(dev_rows), "images": sum(len(v) for v in rel_by_doc.values())},
        "candidate_count": len(candidates),
        "source_reports": source_reports,
        "copy_reports": copy_reports,
        "split_meta": split_meta,
        "train_buckets": dict(Counter(row["skill_creator"]["bucket"] for row in train_rows)),
        "dev_buckets": dict(Counter(row["skill_creator"]["bucket"] for row in dev_rows)),
        "train_operations": dict(Counter(row["ability"] for row in train_rows)),
        "dev_operations": dict(Counter(row["ability"] for row in dev_rows)),
    }
    _write_json(out / "split_report.json", report)
    (out / "README.md").write_text(
        "# Stage-B Train/Dev Eval Split\n\n"
        "This directory contains orchestrator-ready train/dev JSON files for step-based Stage-B skill optimization.\n\n"
        f"- Train: `{out / 'train_skill_update.json'}` ({len(train_rows)} samples)\n"
        f"- Dev: `{out / 'dev_skill_select.json'}` ({len(dev_rows)} samples)\n"
        f"- Image folder: `{image_root}`\n\n"
        "Use the image folder with `train-stage-b-steps --image-folder`.\n"
    )
    return report
