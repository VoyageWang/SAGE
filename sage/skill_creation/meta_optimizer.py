"""Build candidate META_SKILL guides from mined operation statistics."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .builder import load_skill_card
from .operation_miner import OperationStats


def _safe_card_map(skill_library: str | Path) -> dict[str, object]:
    cards = {}
    for path in sorted(Path(skill_library).glob("*/SKILL.md")):
        try:
            card = load_skill_card(path)
        except Exception:
            continue
        cards[card.name] = card
    return cards


def build_candidate_meta_skill(
    operation_stats: dict[str, OperationStats],
    base_skill_library: str | Path,
    title: str = "Skill Selection Guide",
) -> str:
    """Render a routing-focused META_SKILL.md candidate.

    The guide is intentionally benchmark-agnostic. It uses mined SFT statistics
    only to order and annotate skills; it does not mention held-out benchmark
    names or sample IDs.
    """

    cards = _safe_card_map(base_skill_library)
    ordered_names = sorted(cards, key=lambda name: (-operation_stats.get(name, OperationStats(name)).count, name))
    lines = [
        f"# {title}",
        "",
        "Select `arguments.skill` explicitly whenever the delegated subtask matches one listed visual operation.",
        "The runtime will not infer a missing skill from instruction text, so omitting `skill` means no skill guide is injected.",
        "Use `object_locator` only for localization subtasks; if the original question asks color, text, count, or relation, follow with the task-specific skill.",
        "",
        "## Routing Table",
    ]
    for name in ordered_names:
        card = cards[name]
        stat = operation_stats.get(name)
        count = stat.count if stat else 0
        top_sources = ", ".join(f"{k}:{v}" for k, v in (stat.sources.most_common(3) if stat else []))
        tags = ", ".join(card.domain_tags[:6])
        lines.append(f"- `{name}` -> use when: {card.description.rstrip('.')}. Tags: {tags}. Mined traces: {count}" + (f" ({top_sources})." if top_sources else "."))
        if card.not_for:
            lines.append(f"  Not for: {card.not_for[0]}")
    lines.extend([
        "",
        "## Delegation Patterns",
        "- Attribute/color: ask a focused locate-and-identify subtask with `skill: color_identification`.",
        "- Text/detail/coordinates: ask for crop/enlarge/read with `skill: region_crop_read`.",
        "- Spatial relation: keep both target objects and all original relation options in the instruction; use `skill: spatial_reasoning`.",
        "- Counting: cover the full relevant area and deduplicate candidates; use `skill: object_counting`.",
        "- Orientation/transform: restore or compare transform candidates before downstream reading; use `skill: image_transform`.",
        "- Pure localization: use `skill: object_locator`, then delegate a second task-specific subtask when the final answer is not a location.",
        "",
        "## Output Reminder",
        'Put the selected skill inside the tool call arguments, e.g. `<tool_call>{"call_id":"call_001","tool_name":"delegate_agent","arguments":{"instruction":"...","skill":"region_crop_read"}}</tool_call>`.',
    ])
    return "\n".join(lines).rstrip() + "\n"
