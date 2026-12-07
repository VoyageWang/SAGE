"""Data schemas used by the skill creator pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TrainingRecord:
    """One training-side visual task or trajectory.

    The loader accepts common field aliases, so records can come from JSONL,
    evaluation result JSON, or distilled trajectory exports. Held-out benchmark
    records should be filtered before creating these objects.
    """

    record_id: str
    question: str
    answer: str = ""
    score: float = 0.0
    source: str = ""
    trajectory: list[dict[str, Any]] = field(default_factory=list)

    @property
    def is_successful(self) -> bool:
        return self.score >= 1.0


@dataclass(frozen=True)
class SkillExample:
    """A compact example used to document a skill card."""

    question: str
    source: str = ""
    record_id: str = ""


@dataclass(frozen=True)
class SkillCard:
    """Structured representation of a SKILL.md card."""

    name: str
    description: str
    domain_tags: list[str]
    triggers: list[str]
    workflow: list[str]
    stopping_conditions: list[str]
    not_for: list[str] = field(default_factory=list)
    examples: list[SkillExample] = field(default_factory=list)
