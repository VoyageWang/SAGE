"""Utilities for reproducible visual skill induction.

This package is intentionally lightweight: it provides deterministic
operation grouping, SKILL.md card rendering, and compact meta-skill generation
from training-side records and frozen skill cards.
"""

from .builder import build_meta_skill, build_skill_card, group_successful_records
from .schema import SkillCard, SkillExample, TrainingRecord

__all__ = [
    "SkillCard",
    "SkillExample",
    "TrainingRecord",
    "build_meta_skill",
    "build_skill_card",
    "group_successful_records",
]
