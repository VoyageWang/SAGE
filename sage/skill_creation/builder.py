"""Build reproducible SKILL.md cards and compact meta-skill guides."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from .operations import OPERATION_RULES, get_operation_rule, infer_operation
from .schema import SkillCard, SkillExample, TrainingRecord


def _as_list(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("records", "data", "examples", "results"):
            if isinstance(payload.get(key), list):
                return payload[key]
        return [payload]
    raise TypeError(f"Unsupported JSON payload: {type(payload)!r}")


def load_records(paths: Iterable[str | Path]) -> list[TrainingRecord]:
    """Load records from JSON or JSONL files using common field aliases."""

    records: list[TrainingRecord] = []
    for path_like in paths:
        path = Path(path_like)
        if path.suffix == ".jsonl":
            raw_rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        else:
            raw_rows = _as_list(json.loads(path.read_text()))
        for idx, row in enumerate(raw_rows):
            record_id = str(row.get("record_id") or row.get("question_id") or row.get("id") or f"{path.stem}_{idx}")
            question = str(row.get("question") or row.get("instruction") or row.get("query") or row.get("prompt") or "")
            answer = str(row.get("answer") or row.get("final_answer") or row.get("prediction") or "")
            score = row.get("score", row.get("accuracy_score", row.get("reward", 0.0)))
            try:
                score = float(score)
            except (TypeError, ValueError):
                score = 1.0 if score is True else 0.0
            source = str(row.get("source") or row.get("dataset") or path.stem)
            trajectory = row.get("trajectory") or row.get("messages") or row.get("tool_calls") or []
            if not isinstance(trajectory, list):
                trajectory = []
            records.append(TrainingRecord(record_id, question, answer, score, source, trajectory))
    return records




def _parse_inline_list(value: str) -> list[str]:
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [item.strip().strip("\"'") for item in inner.split(",") if item.strip()]
    return [value] if value else []


def load_skill_card(path: str | Path) -> SkillCard:
    """Parse a SKILL.md front matter block into a SkillCard.

    The parser is intentionally minimal and dependency-free. It reads the fields
    used by this project: name, description, domain_tags, and triggers. Workflow
    details remain in the full SKILL.md and are not duplicated in the compact
    meta-skill guide.
    """

    text = Path(path).read_text()
    match = re.match(r"---\n(.*?)\n---", text, re.DOTALL)
    if not match:
        raise ValueError(f"Missing front matter in {path}")
    front = match.group(1).splitlines()
    fields: dict[str, object] = {}
    i = 0
    while i < len(front):
        line = front[i]
        if not line.strip() or line.startswith("  "):
            i += 1
            continue
        if ":" not in line:
            i += 1
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if value == "|":
            block = []
            i += 1
            while i < len(front) and front[i].startswith("  "):
                block.append(front[i][2:])
                i += 1
            fields[key] = " ".join(part.strip() for part in block).strip()
            continue
        if not value:
            items = []
            i += 1
            while i < len(front) and front[i].startswith("  - "):
                items.append(front[i][4:].strip().strip("\"'"))
                i += 1
            fields[key] = items
            continue
        fields[key] = value
        i += 1

    name = str(fields.get("name") or Path(path).parent.name)
    description = str(fields.get("description") or name.replace("_", " "))
    raw_tags = fields.get("domain_tags", [])
    domain_tags = _parse_inline_list(raw_tags) if isinstance(raw_tags, str) else list(raw_tags)
    raw_triggers = fields.get("triggers", [])
    triggers = _parse_inline_list(raw_triggers) if isinstance(raw_triggers, str) else list(raw_triggers)

    not_for = []
    try:
        not_for = get_operation_rule(name).not_for
    except KeyError:
        pass
    return SkillCard(
        name=name,
        description=description,
        domain_tags=domain_tags,
        triggers=triggers,
        workflow=[],
        stopping_conditions=[],
        not_for=not_for,
    )


def group_successful_records(records: Iterable[TrainingRecord]) -> dict[str, list[TrainingRecord]]:
    """Group successful training-side records by deterministic operation rules."""

    grouped: dict[str, list[TrainingRecord]] = {rule.name: [] for rule in OPERATION_RULES}
    for record in records:
        if not record.is_successful or not record.question:
            continue
        grouped.setdefault(infer_operation(record.question), []).append(record)
    return {name: rows for name, rows in grouped.items() if rows}


def build_skill_card(operation_name: str, examples: Iterable[TrainingRecord] = (), max_examples: int = 3) -> SkillCard:
    """Create a structured skill card from an operation rule and examples."""

    rule = get_operation_rule(operation_name)
    skill_examples = [
        SkillExample(question=r.question, source=r.source, record_id=r.record_id)
        for r in list(examples)[:max_examples]
    ]
    return SkillCard(
        name=rule.name,
        description=rule.description,
        domain_tags=rule.domain_tags,
        triggers=rule.triggers,
        workflow=rule.workflow,
        stopping_conditions=rule.stopping_conditions,
        not_for=rule.not_for,
        examples=skill_examples,
    )


def render_skill_card(card: SkillCard) -> str:
    """Render a SkillCard as a deterministic SKILL.md document."""

    def yaml_list(items: list[str]) -> str:
        return "[" + ", ".join(items) + "]"

    lines = [
        "---",
        f"name: {card.name}",
        "description: |",
        f"  {card.description}",
        "version: 0.1.0",
        f"domain_tags: {yaml_list(card.domain_tags)}",
        "tools: [code_interpreter]",
        "triggers:",
    ]
    lines.extend(f"  - {trigger}" for trigger in card.triggers)
    lines.extend(["---", "", f"# {card.name.replace('_', ' ').title()}", "", "## When to Use", f"- {card.description}", "", "## Workflow"])
    lines.extend(f"{idx}. {step}" for idx, step in enumerate(card.workflow, 1))
    if card.not_for:
        lines.extend(["", "## Not For"])
        lines.extend(f"- {item}" for item in card.not_for)
    lines.extend(["", "## Stopping Conditions"])
    lines.extend(f"- {item}" for item in card.stopping_conditions)
    if card.examples:
        lines.extend(["", "## Training-Side Examples"])
        for ex in card.examples:
            prefix = f"{ex.source}:{ex.record_id}" if ex.source or ex.record_id else "example"
            lines.append(f"- ({prefix}) {ex.question}")
    return "\n".join(lines).rstrip() + "\n"


def build_meta_skill(cards: Iterable[SkillCard]) -> str:
    """Build a compact meta-skill guide from skill cards."""

    ordered = list(cards)
    lines = [
        "# Skill Selection Guide",
        "Choose a skill as a soft prior for the visual operation. Omit `skill` only when no skill clearly matches.",
        "",
    ]
    for card in ordered:
        use_for = card.description.rstrip(".")
        tags = ", ".join(card.domain_tags[:5])
        line = f"- `{card.name}`: use for {use_for}. Tags: {tags}."
        if card.not_for:
            line += f" Not for: {card.not_for[0]}"
        lines.append(line)
    lines.extend([
        "",
        "Keep each subtask to one operation: locate, read, identify color, count, transform, or compare.",
        "If a first subtask only localizes the target, ask a second task-specific subtask before finalizing.",
    ])
    return "\n".join(lines).rstrip() + "\n"


def write_skill_library(records: Iterable[TrainingRecord], output_dir: str | Path) -> None:
    """Write induced skill card drafts plus META_SKILL.md to output_dir."""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    grouped = group_successful_records(records)
    cards = []
    for name, examples in grouped.items():
        card = build_skill_card(name, examples)
        cards.append(card)
        skill_dir = out / name
        skill_dir.mkdir(parents=True, exist_ok=True)
        (skill_dir / "SKILL.md").write_text(render_skill_card(card))
    (out / "META_SKILL.md").write_text(build_meta_skill(cards))
