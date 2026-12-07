"""Deterministic sampling utilities for skill-creator training pools."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Iterable, Sequence

from .operation_miner import infer_operation_from_trace
from .trace_schema import SkillTrace


SUPPORTED_FIELDS = {"dataset", "source", "operation"}


@dataclass(frozen=True)
class SampledTrace:
    index: int
    trace_id: str
    dataset: str
    source: str
    operation: str
    bucket: str
    sample_id: str
    rollout_id: str
    question: str


def parse_fields(value: str | Sequence[str] | None) -> tuple[str, ...]:
    if value is None:
        return ("operation", "source")
    if isinstance(value, str):
        fields = tuple(item.strip() for item in value.split(",") if item.strip())
    else:
        fields = tuple(str(item).strip() for item in value if str(item).strip())
    unknown = [field for field in fields if field not in SUPPORTED_FIELDS]
    if unknown:
        raise ValueError(f"Unsupported stratify field(s): {unknown}; supported={sorted(SUPPORTED_FIELDS)}")
    return fields or ("operation", "source")


def trace_operation(trace: SkillTrace) -> str:
    return infer_operation_from_trace(trace)


def trace_bucket(trace: SkillTrace, fields: Sequence[str]) -> tuple[str, str]:
    operation = trace_operation(trace)
    values = {
        "dataset": trace.dataset,
        "source": trace.source,
        "operation": operation,
    }
    key = tuple(values[field] for field in fields)
    return "::".join(key), operation


def _dedupe_traces(traces: Iterable[SkillTrace]) -> list[SkillTrace]:
    seen: set[tuple[str, str, str]] = set()
    kept: list[SkillTrace] = []
    for trace in traces:
        key = (trace.dataset, trace.source, trace.sample_id)
        if key in seen:
            continue
        seen.add(key)
        kept.append(trace)
    return kept


def _build_buckets(
    traces: Iterable[SkillTrace],
    fields: Sequence[str],
) -> tuple[dict[str, deque[tuple[SkillTrace, str]]], dict[str, int]]:
    buckets: dict[str, deque[tuple[SkillTrace, str]]] = defaultdict(deque)
    for trace in traces:
        bucket, operation = trace_bucket(trace, fields)
        buckets[bucket].append((trace, operation))
    bucket_sizes = {key: len(value) for key, value in sorted(buckets.items())}
    return buckets, bucket_sizes


def _build_report(
    *,
    sampling: str,
    selected_fields: Sequence[str],
    max_records: int | None,
    dedupe_samples: bool,
    all_traces: Sequence[SkillTrace],
    pool_traces: Sequence[SkillTrace],
    pool_buckets: dict[str, int],
    sampled_pairs: Sequence[tuple[SkillTrace, str]],
    extra: dict | None = None,
) -> tuple[list[SkillTrace], dict]:
    selected = [trace for trace, _operation in sampled_pairs]
    manifest = [
        SampledTrace(
            index=idx,
            trace_id=trace.trace_id,
            dataset=trace.dataset,
            source=trace.source,
            operation=operation,
            bucket=trace_bucket(trace, selected_fields)[0],
            sample_id=trace.sample_id,
            rollout_id=trace.rollout_id,
            question=trace.question[:300],
        )
        for idx, (trace, operation) in enumerate(sampled_pairs)
    ]

    report = {
        "sampling": sampling,
        "stratify_fields": list(selected_fields),
        "max_records": max_records,
        "dedupe_samples": dedupe_samples,
        "pool_size_raw": len(all_traces),
        "pool_size_after_dedupe": len(pool_traces),
        "selected_size": len(selected),
        "pool_buckets": pool_buckets,
        "selected_buckets": dict(Counter(item.bucket for item in manifest)),
        "selected_datasets": dict(Counter(item.dataset for item in manifest)),
        "selected_sources": dict(Counter(item.source for item in manifest)),
        "selected_operations": dict(Counter(item.operation for item in manifest)),
        "manifest": [asdict(item) for item in manifest],
    }
    if extra:
        report.update(extra)
    return selected, report


def stratified_sample_traces(
    traces: Iterable[SkillTrace],
    max_records: int | None,
    fields: str | Sequence[str] | None = None,
    dedupe_samples: bool = False,
) -> tuple[list[SkillTrace], dict]:
    """Select traces by deterministic round-robin over category buckets.

    The input order inside each bucket is preserved. No randomness is used, so
    rerunning against the same data files produces the same manifest.
    """

    all_traces = list(traces)
    pool_traces = _dedupe_traces(all_traces) if dedupe_samples else all_traces
    selected_fields = parse_fields(fields)

    buckets, pool_buckets = _build_buckets(pool_traces, selected_fields)

    if max_records is None:
        sampled_pairs = [(trace, trace_bucket(trace, selected_fields)[1]) for trace in pool_traces]
    else:
        sampled_pairs: list[tuple[SkillTrace, str]] = []
        active = sorted(buckets)
        while active and len(sampled_pairs) < max_records:
            next_active: list[str] = []
            for bucket in active:
                if len(sampled_pairs) >= max_records:
                    next_active.append(bucket)
                    continue
                queue = buckets[bucket]
                if queue:
                    sampled_pairs.append(queue.popleft())
                if queue:
                    next_active.append(bucket)
            active = next_active

    return _build_report(
        sampling="stratified",
        selected_fields=selected_fields,
        max_records=max_records,
        dedupe_samples=dedupe_samples,
        all_traces=all_traces,
        pool_traces=pool_traces,
        pool_buckets=pool_buckets,
        sampled_pairs=sampled_pairs,
        extra={"policy": "round_robin"},
    )


def category_quota_sample_traces(
    traces: Iterable[SkillTrace],
    max_records: int | None,
    fields: str | Sequence[str] | None = None,
    dedupe_samples: bool = False,
    samples_per_bucket: int | None = None,
    min_per_bucket: int = 1,
) -> tuple[list[SkillTrace], dict]:
    """Select a deterministic per-category quota sample.

    Unlike the legacy round-robin stratifier, this mode explicitly computes a
    target quota for every non-empty bucket. It first satisfies the minimum
    quota for all buckets, then distributes any remaining budget in sorted
    bucket order. Buckets with fewer examples contribute all available traces.
    """

    if samples_per_bucket is not None and samples_per_bucket <= 0:
        raise ValueError("--samples-per-bucket must be positive")
    if min_per_bucket <= 0:
        raise ValueError("--min-per-bucket must be positive")

    all_traces = list(traces)
    pool_traces = _dedupe_traces(all_traces) if dedupe_samples else all_traces
    selected_fields = parse_fields(fields)
    buckets, pool_buckets = _build_buckets(pool_traces, selected_fields)
    bucket_names = sorted(buckets)

    if not bucket_names:
        return _build_report(
            sampling="category_quota",
            selected_fields=selected_fields,
            max_records=max_records,
            dedupe_samples=dedupe_samples,
            all_traces=all_traces,
            pool_traces=pool_traces,
            pool_buckets=pool_buckets,
            sampled_pairs=[],
            extra={
                "policy": "per_bucket_quota",
                "samples_per_bucket": samples_per_bucket,
                "min_per_bucket": min_per_bucket,
                "quota_by_bucket": {},
            },
        )

    if samples_per_bucket is not None:
        quota_by_bucket = {name: min(samples_per_bucket, pool_buckets[name]) for name in bucket_names}
    else:
        if max_records is None:
            quota_by_bucket = {name: pool_buckets[name] for name in bucket_names}
        else:
            required = len(bucket_names) * min_per_bucket
            if max_records < required:
                raise ValueError(
                    f"max_records={max_records} cannot cover {len(bucket_names)} buckets "
                    f"with min_per_bucket={min_per_bucket}; need at least {required}"
                )
            quota_by_bucket = {name: min(min_per_bucket, pool_buckets[name]) for name in bucket_names}
            remaining = max_records - sum(quota_by_bucket.values())
            while remaining > 0:
                progressed = False
                for name in bucket_names:
                    if remaining <= 0:
                        break
                    if quota_by_bucket[name] >= pool_buckets[name]:
                        continue
                    quota_by_bucket[name] += 1
                    remaining -= 1
                    progressed = True
                if not progressed:
                    break

    sampled_pairs: list[tuple[SkillTrace, str]] = []
    for name in bucket_names:
        queue = buckets[name]
        for _ in range(quota_by_bucket[name]):
            if not queue:
                break
            sampled_pairs.append(queue.popleft())

    if max_records is not None and len(sampled_pairs) > max_records:
        sampled_pairs = sampled_pairs[:max_records]

    return _build_report(
        sampling="category_quota",
        selected_fields=selected_fields,
        max_records=max_records,
        dedupe_samples=dedupe_samples,
        all_traces=all_traces,
        pool_traces=pool_traces,
        pool_buckets=pool_buckets,
        sampled_pairs=sampled_pairs,
        extra={
            "policy": "per_bucket_quota",
            "samples_per_bucket": samples_per_bucket,
            "min_per_bucket": min_per_bucket,
            "quota_by_bucket": quota_by_bucket,
        },
    )


def write_sampling_report(report: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
