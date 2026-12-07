"""Build isolated candidate skill libraries for SAGE."""

from __future__ import annotations

from sage.settings import SKILL_DIRECTORY

import json
import shutil
from pathlib import Path
from typing import Iterable

from .builder import build_skill_card, render_skill_card
from .meta_optimizer import build_candidate_meta_skill
from .operation_miner import mine_operation_stats, summarize_traces
from .schema import TrainingRecord
from .trace_schema import SkillTrace, traces_to_jsonl
from .component_synthesizer import synthesize_components


def _append_distilled_notes(skill_md: Path, op_name: str, stats) -> None:
    if not skill_md.exists():
        return
    text = skill_md.read_text()
    marker = "\n## Training-Side Distilled Patterns\n"
    if marker in text:
        text = text.split(marker, 1)[0].rstrip() + "\n"
    lines = [marker.strip(), ""]
    lines.append(f"- Mined successful traces: {stats.count}")
    if stats.actions:
        lines.append("- Common actions: " + ", ".join(f"{k}:{v}" for k, v in stats.actions.most_common(6)))
    if stats.code_ops:
        lines.append("- Common code operations: " + ", ".join(f"{k}:{v}" for k, v in stats.code_ops.most_common(6)))
    if stats.examples:
        lines.append("- Representative training-side tasks:")
        for ex in stats.examples[:3]:
            question = ex["question"].replace("\n", " ").strip()
            lines.append(f"  - {ex['source']}::{ex['trace_id']}: {question[:220]}")
    skill_md.write_text(text.rstrip() + "\n\n" + "\n".join(lines).rstrip() + "\n")


def build_candidate_skill_library(
    traces: Iterable[SkillTrace],
    output_dir: str | Path,
    base_skill_library: str | Path = SKILL_DIRECTORY,
    copy_base: bool = False,
    synthesize_code_components: bool = True,
) -> dict:
    """Create an isolated candidate skill library and reports.

    The output directory is self-contained and can be passed to orchestrator via
    `--skill-library`. By default this starts from an empty skill_library and
    renders operation-level skill cards from reproducible schema seeds plus
    mined train-side statistics. Set ``copy_base=True`` only for the copied-base
    ablation; the source orchestrator skill library is never modified.
    """

    traces = list(traces)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    skill_out = out / "skill_library"
    if skill_out.exists():
        shutil.rmtree(skill_out)
    stats = mine_operation_stats(traces)
    if copy_base:
        shutil.copytree(base_skill_library, skill_out, ignore=shutil.ignore_patterns("__pycache__"))
    else:
        skill_out.mkdir(parents=True, exist_ok=True)
        for op_name, op_stats in sorted(stats.items()):
            examples = [
                TrainingRecord(
                    record_id=str(ex.get("trace_id", idx)),
                    question=str(ex.get("question", "")),
                    answer=str(ex.get("answer", "")),
                    score=1.0,
                    source=str(ex.get("source", "")),
                    trajectory=[],
                )
                for idx, ex in enumerate(op_stats.examples)
            ]
            skill_dir = skill_out / op_name
            skill_dir.mkdir(parents=True, exist_ok=True)
            (skill_dir / "SKILL.md").write_text(render_skill_card(build_skill_card(op_name, examples)))

    meta = build_candidate_meta_skill(stats, skill_out)
    (skill_out / "META_SKILL.md").write_text(meta)

    for op_name, op_stats in sorted(stats.items()):
        skill_md = skill_out / op_name / "SKILL.md"
        _append_distilled_notes(skill_md, op_name, op_stats)

    component_reports = []
    if synthesize_code_components:
        component_reports = synthesize_components(stats, skill_out)

    summary = summarize_traces(traces)
    (out / "trace_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out / "component_report.json").write_text(
        json.dumps([item.to_json() for item in component_reports], indent=2, ensure_ascii=False) + "\n"
    )
    (out / "traces.jsonl").write_text(traces_to_jsonl(traces) + ("\n" if traces else ""))
    (out / "README.md").write_text(
        "# Skill Creator Candidate\n\n"
        "This directory contains a generated SAGE skill library.\n\n"
        f"- Mode: {'copied-base ablation' if copy_base else 'from-scratch operation induction'}\n"
        f"- Traces: {len(traces)}\n"
        f"- Candidate skill library: `{skill_out}`\n"
        "- Use with orchestrator: `--skill-library <this_dir>/skill_library`\n"
    )
    return {
        "output_dir": str(out),
        "skill_library": str(skill_out),
        "summary": summary,
        "components": [item.to_json() for item in component_reports],
    }
