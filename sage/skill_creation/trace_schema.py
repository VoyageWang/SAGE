"""Common trace schema for skill creation experiments.

This module is intentionally independent from experiments/orchestrator. It
normalizes SFT trajectories and rollout traces into lightweight records that can
be mined into candidate skill libraries.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Iterable


@dataclass(frozen=True)
class SkillAction:
    """One normalized action or observation from a trajectory."""

    turn_index: int
    role: str
    kind: str
    raw_text: str = ""
    name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    code: str = ""
    bbox: list[float] = field(default_factory=list)
    source_image: str = ""
    description: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SkillTrace:
    """Dataset-agnostic trajectory used by the skill optimization pipeline."""

    trace_id: str
    dataset: str
    source: str
    sample_id: str
    rollout_id: str = ""
    question: str = ""
    answer: str = ""
    image_names: list[str] = field(default_factory=list)
    actions: list[SkillAction] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["actions"] = [action.to_json() for action in self.actions]
        return data


def traces_to_jsonl(traces: Iterable[SkillTrace]) -> str:
    import json

    return "\n".join(json.dumps(trace.to_json(), ensure_ascii=False) for trace in traces)
