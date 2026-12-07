"""Legacy SFT two-pass skill draft for skill_creator.

This module first writes a skill library from an empty directory using
categorized SFT traces, then asks the same model to revise the generated library
against the same mined statistics. It is useful as an ablation, but it is not the
real rollout-reflection Stage-B path. Use rollout_refiner.py for current-system
rollout reflection that updates SKILL.md, META_SKILL.md, and reusable
components/*.py.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shutil
from pathlib import Path
from typing import Iterable

from .llm_skill_writer import (
    _fallback_skill_text,
    _repair_skill_text,
    _stats_payload,
    _strip_fences,
    write_llm_skill_library,
)
from .model_client import ChatModelClient
from .operation_miner import OperationStats, mine_operation_stats, summarize_traces
from .trace_schema import SkillTrace, traces_to_jsonl


REFINE_SYSTEM_PROMPT = """You are performing stage-2 refinement of reusable visual reasoning skills for XSkill.
Keep the skills benchmark-agnostic and compatible with the existing orchestrator/subagent runtime.
Revise, do not specialize: remove dataset names, sample ids, held-out benchmark references, and memorized answers.
Prefer compact, operational guidance over long code. Use code_interpreter only when it changes evidence quality.
For simple visible attributes or relations, say to inspect the full image first and avoid unnecessary crop/code loops.
For NOT_FOUND/UNCERTAIN cases, require concise evidence of searched regions and stop after one focused revision.
For FOUND cases, require exact target match evidence before returning an answer.
The output must be one complete SKILL.md file with YAML frontmatter and the required Markdown sections.
"""

META_REFINE_SYSTEM_PROMPT = """You are refining META_SKILL.md for a generated visual skill library.
Make routing concise and benchmark-agnostic. The orchestrator, not keyword matching code, chooses arguments.skill.
Route by operation semantics and include when not to use each skill. Avoid hard-coded dataset or benchmark details.
Emphasize that skills are optional: direct visible answers can omit a skill, but delegated subtasks must include arguments.skill.
"""


def _read_skill_files(skill_library: Path) -> dict[str, str]:
    skills: dict[str, str] = {}
    for path in sorted(skill_library.glob("*/SKILL.md")):
        skills[path.parent.name] = path.read_text()
    return skills


def _stage2_skill_prompt(name: str, draft: str, stats: OperationStats) -> list[dict]:
    payload = _stats_payload(stats)
    user = f"""
Revise this generated SKILL.md for operation `{name}`.

Required changes:
- Keep the same skill name and required sections.
- Keep it general; do not mention datasets, benchmarks, sample ids, file paths, or copied answers.
- Make the workflow concise enough for prompt injection.
- Add a full-image-first rule: use crop/code only when the target/detail is small, ambiguous, dense, rotated, or numerically complex.
- Avoid broad grid-search/crop loops unless the operation truly requires exhaustive search.
- For color/material/pose/action/spatial tasks, require exact target grounding before answer selection.
- For evidence contract, preserve `final: FOUND | answer: ... | evidence: ...`, `final: NOT_FOUND | answer: not found | evidence: ...`, and `final: UNCERTAIN | answer: unknown | evidence: ...`.
- Stop after one revised focused attempt when evidence remains inconclusive.
- Do not use cv2/OpenCV, pytesseract, external detectors, external OCR, URLs, or absolute file paths.

Mined operation statistics:
{json.dumps(payload, ensure_ascii=False, indent=2)}

Current draft SKILL.md:
{draft[:12000]}

Return only the revised SKILL.md content.
""".strip()
    return [{"role": "system", "content": REFINE_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _stage2_meta_prompt(skill_texts: dict[str, str], stats: dict[str, OperationStats], draft_meta: str) -> list[dict]:
    compact = []
    for name, text in skill_texts.items():
        first_lines = " ".join(line.strip() for line in text.splitlines()[:24] if line.strip())[:700]
        compact.append({"name": name, "count": stats.get(name, OperationStats(name)).count, "summary": first_lines})
    user = f"""
Revise META_SKILL.md for this stage-2 skill library.

Requirements:
- The orchestrator explicitly writes `arguments.skill`; the runtime does not infer it.
- Route by operation semantics, not strict keyword matching.
- Include every generated skill exactly once in the routing table.
- Say when to omit a skill for directly visible simple answers.
- Keep `object_locator` as localization or precursor only, not a final solver for color/text/count/relation.
- Keep `region_crop_read` constrained to crop/zoom/text/fine detail, not broad whole-image search.
- Keep `color_identification`, `attribute_identification`, and `spatial_reasoning` separate.
- Include one concise example delegate_agent call with `arguments.skill`.
- Do not mention datasets, benchmarks, sample ids, or held-out evaluation sets.

Skill summaries:
{json.dumps(compact, ensure_ascii=False, indent=2)}

Current META_SKILL.md:
{draft_meta[:8000]}

Return only META_SKILL.md content.
""".strip()
    return [{"role": "system", "content": META_REFINE_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _write_refined_skill(
    client: ChatModelClient,
    name: str,
    draft: str,
    stats: OperationStats,
    skill_out: Path,
    model: str,
    max_tokens: int,
) -> tuple[str, str, list[str]]:
    raw = client.chat(_stage2_skill_prompt(name, draft, stats), model=model, max_tokens=max_tokens, temperature=0.15, timeout=600)
    raw = _strip_fences(raw)
    text, fallback_reasons = _repair_skill_text(raw, stats)
    skill_dir = skill_out / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    if fallback_reasons:
        (skill_dir / "SKILL.invalid.md").write_text(raw.rstrip() + "\n")
        text = _fallback_skill_text(stats)
    (skill_dir / "SKILL.md").write_text(text.rstrip() + "\n")
    return name, text, fallback_reasons


def refine_llm_skill_library(
    traces: Iterable[SkillTrace],
    stage1_skill_library: str | Path,
    output_dir: str | Path,
    model: str = "qwen3.5-9b",
    endpoints: str | None = None,
    concurrency: int = 1,
    max_tokens_skill: int = 4096,
    max_tokens_meta: int = 4096,
    enable_thinking: bool | None = False,
) -> dict:
    traces = list(traces)
    stage1_skill_library = Path(stage1_skill_library)
    out = Path(output_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    skill_out = out / "skill_library"
    skill_out.mkdir(parents=True, exist_ok=True)

    stats = mine_operation_stats(traces)
    drafts = _read_skill_files(stage1_skill_library)
    endpoints_list = [x.strip() for x in endpoints.split(",") if x.strip()] if endpoints else None
    client = ChatModelClient.from_env(model=model, endpoints=",".join(endpoints_list) if endpoints_list else None, enable_thinking=enable_thinking)

    fallback_report: dict[str, list[str]] = {}
    refined_texts: dict[str, str] = {}
    concurrency = max(1, int(concurrency))
    if concurrency == 1:
        for name, draft in drafts.items():
            op_stats = stats.get(name, OperationStats(name=name))
            refined_name, text, fallback_reasons = _write_refined_skill(client, name, draft, op_stats, skill_out, model, max_tokens_skill)
            refined_texts[refined_name] = text
            if fallback_reasons:
                fallback_report[refined_name] = fallback_reasons
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futures = []
            for name, draft in drafts.items():
                op_stats = stats.get(name, OperationStats(name=name))
                futures.append(ex.submit(_write_refined_skill, client, name, draft, op_stats, skill_out, model, max_tokens_skill))
            for fut in as_completed(futures):
                refined_name, text, fallback_reasons = fut.result()
                refined_texts[refined_name] = text
                if fallback_reasons:
                    fallback_report[refined_name] = fallback_reasons

    draft_meta_path = stage1_skill_library / "META_SKILL.md"
    draft_meta = draft_meta_path.read_text() if draft_meta_path.exists() else ""
    meta_text = client.chat(_stage2_meta_prompt(refined_texts, stats, draft_meta), model=model, max_tokens=max_tokens_meta, temperature=0.15, timeout=600)
    (skill_out / "META_SKILL.md").write_text(_strip_fences(meta_text).rstrip() + "\n")

    summary = summarize_traces(traces)
    report = {
        "mode": "sft_stats_second_pass_refine",
        "model": model,
        "endpoints": client.endpoints,
        "concurrency": concurrency,
        "enable_thinking": enable_thinking,
        "stage1_skill_library": str(stage1_skill_library),
        "generated_skills": sorted(refined_texts),
        "fallbacks": fallback_report,
        "skill_library": str(skill_out),
        "summary": summary,
    }
    (out / "trace_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (out / "stage2_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (out / "traces.jsonl").write_text(traces_to_jsonl(traces) + ("\n" if traces else ""))
    (out / "README.md").write_text(
        "# SFT-Stats Second-Pass Skill Draft\n\n"
        "This run revises a stage-1 generated skill_library using the same categorized SFT trace statistics. It is not rollout reflection.\n\n"
        f"- Model: `{model}`\n"
        f"- Stage-1 skill library: `{stage1_skill_library}`\n"
        f"- Stage-2 skill library: `{skill_out}`\n"
    )
    return report


def write_two_stage_skill_library(
    traces: Iterable[SkillTrace],
    output_dir: str | Path,
    model: str = "qwen3.5-9b",
    endpoints: str | None = None,
    concurrency: int = 1,
    min_count: int = 1,
    max_ops: int | None = None,
    max_tokens_skill: int = 4096,
    max_tokens_meta: int = 4096,
    synthesize_code_components: bool = False,
    enable_thinking: bool | None = False,
    include_operations: Iterable[str] | None = None,
) -> dict:
    traces = list(traces)
    out = Path(output_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    stage1_dir = out / "stage1_generate"
    stage2_dir = out / "stage2_refine"
    stage1_report = write_llm_skill_library(
        traces,
        stage1_dir,
        model=model,
        endpoints=endpoints,
        concurrency=concurrency,
        min_count=min_count,
        max_ops=max_ops,
        max_tokens_skill=max_tokens_skill,
        max_tokens_meta=max_tokens_meta,
        synthesize_code_components=synthesize_code_components,
        enable_thinking=enable_thinking,
        include_operations=include_operations,
    )
    stage2_report = refine_llm_skill_library(
        traces,
        stage1_dir / "skill_library",
        stage2_dir,
        model=model,
        endpoints=endpoints,
        concurrency=concurrency,
        max_tokens_skill=max_tokens_skill,
        max_tokens_meta=max_tokens_meta,
        enable_thinking=enable_thinking,
    )
    final_skill_library = out / "skill_library"
    shutil.copytree(stage2_dir / "skill_library", final_skill_library)

    report = {
        "mode": "sft_two_pass_draft",
        "model": model,
        "stage1": stage1_report,
        "stage2": stage2_report,
        "skill_library": str(final_skill_library),
        "num_traces": len(traces),
    }
    (out / "train_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (out / "traces.jsonl").write_text(traces_to_jsonl(traces) + ("\n" if traces else ""))
    (out / "README.md").write_text(
        "# Legacy SFT Two-Pass Skill Draft\n\n"
        "Stage 1 generates skills from an empty directory. The second pass revises those skills using the same categorized SFT trace statistics; it does not run current-system rollouts. Use refine-from-rollouts for the true Stage-B reflection step.\n\n"
        f"- Model: `{model}`\n"
        f"- Final skill library: `{final_skill_library}`\n"
    )
    return report
