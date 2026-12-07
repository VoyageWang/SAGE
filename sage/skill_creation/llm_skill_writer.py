"""LLM-based from-scratch skill library writer.

This stage starts from an empty output directory. It uses mined SFT trajectory
statistics as supervision and asks a local OpenAI-compatible model to write
SKILL.md cards and META_SKILL.md. It does not read or mutate the orchestrator
skill library.
"""

from __future__ import annotations

import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

from .builder import build_skill_card, render_skill_card
from .model_client import ChatModelClient
from .operation_miner import OperationStats, mine_operation_stats, summarize_traces
from .operations import get_operation_rule
from .trace_schema import SkillTrace, traces_to_jsonl
from .component_synthesizer import synthesize_components


SKILL_SYSTEM_PROMPT = """You are designing reusable visual reasoning skill cards for the XSkill orchestrator/subagent system.
The SubAgent receives a PIL.Image variable named `image` and can call only textual code_interpreter tool calls.
Write benchmark-agnostic skills from training-side trajectory statistics.
Keep each skill compact enough for runtime prompt injection: prefer short workflows and avoid long code listings.
Do not include reusable helper functions in SKILL.md; if code is necessary, show only tiny crop/display snippets.
For color/material/attribute questions, visual target verification is primary; do not use RGB mean/threshold color naming as the main solver.
Do not mention dataset names, benchmark names, sample ids, or held-out evaluation sets.
Do not copy individual answers. Convert examples into general reusable procedures.
Do not use unavailable libraries such as cv2/OpenCV, pytesseract, external OCR engines, external detectors, file paths, or URLs.
The output must be one complete SKILL.md file with YAML frontmatter and Markdown body.
The Output Contract section must use exactly these SubAgent final formats:
- `<answer>final: FOUND | answer: <short observation> | evidence: <one short visual reason></answer>`
- `<answer>final: NOT_FOUND | answer: not found | evidence: searched <specific regions or strategy></answer>`
- `<answer>final: UNCERTAIN | answer: <best visible observation or unknown> | evidence: <why evidence is insufficient></answer>`
Do not write placeholder contracts such as `final: [Answer]`; do not mention confidence or low-confidence; never instruct the SubAgent to return an empty answer.
"""

META_SYSTEM_PROMPT = """You are writing a benchmark-agnostic META_SKILL.md routing guide.
The runtime only injects a skill when the orchestrator explicitly writes arguments.skill.
Write a concise routing policy that helps the orchestrator select skills by visual operation.
Do not mention dataset names, benchmark names, sample ids, or held-out evaluation sets.
Protocol rule: if the orchestrator calls delegate_agent, arguments.skill is required. For directly visible cases, say to answer directly with <answer>...</answer>; never say to omit arguments.skill in a delegate_agent call.
Use project semantics: `image_transform` is only for rotation/flip/mirror/orientation recovery; `region_crop_read` is for constrained crop/zoom/text/fine detail and should not become a broad search loop; `math_reasoning` is for visual charts/graphs/tables/equations and numeric trend/computation; `object_counting` is only for final answers that are counts/quantities of object instances; `attribute_identification` is for material/type/pose/action/state/facing attributes after target verification.
"""


def _strip_fences(text: str) -> str:
    text = (text or "").strip()
    match = re.match(r"```(?:markdown|md)?\s*(.*?)\s*```\s*$", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def _operation_rule_payload(name: str) -> dict:
    try:
        rule = get_operation_rule(name)
    except KeyError:
        return {"name": name}
    return {
        "name": rule.name,
        "description": rule.description,
        "domain_tags": rule.domain_tags,
        "triggers": rule.triggers,
        "workflow_seed": rule.workflow,
        "stopping_conditions_seed": rule.stopping_conditions,
        "not_for": rule.not_for,
    }


def _extract_description(skill_md: str) -> str:
    block = re.search(r"description:\s*\|\s*\n((?:\s+.*\n)+)", skill_md)
    if block:
        return " ".join(line.strip() for line in block.group(1).splitlines() if line.strip())[:300]
    single = re.search(r"^description:\s*(.+)$", skill_md, re.MULTILINE)
    if single:
        return single.group(1).strip().strip('"\'')[:300]
    return ""


def _stats_payload(stats: OperationStats, max_examples: int = 6) -> dict:
    return {
        "operation": stats.name,
        "count": stats.count,
        "actions": dict(stats.actions),
        "code_ops": dict(stats.code_ops),
        "source_mix": dict(stats.sources.most_common(8)),
        "examples": [
            {
                "question": ex.get("question", "")[:500],
                "answer_type": "multiple_choice" if re.search(r"\b[A-D][.)]", ex.get("question", "")) else "free_form",
                "actions": ex.get("actions", []),
            }
            for ex in stats.examples[:max_examples]
        ],
        "rule_seed": _operation_rule_payload(stats.name),
    }




_REQUIRED_SKILL_SECTIONS = (
    "## When to Use",
    "## Not For",
    "## Required Workflow",
    "## Tool/Code Strategy",
    "## Stopping Conditions",
    "## Output Contract",
    "## Failure Recovery",
)
_DROP_SKILL_SECTIONS = {
    "## Source Candidate Names",
}

_BANNED_SKILL_PATTERNS = (
    r"import\s+cv2",
    r"cv2\.",
    r"\bimage_path\b",
    r"\bfile path\b",
    r"\bCodeVision\b",
    r"\bMini-o3\b",
    r"\bDeepEyes\b",
    r"\bV\*\b",
    r"\bHR-Bench\b",
    r"\bsample[_ -]?id\b",
    r"\btrace[_ -]?id\b",
    r"mean_color",
    r"get_dominant_color",
    r"final:\s*\[",
    r"low[- ]confidence",
    r"\bconfidence\b",
)


def _count_section(text: str, section: str) -> int:
    return len(re.findall(rf"(?m)^\s*{re.escape(section)}\s*$", text or ""))


def _dedupe_required_sections(text: str) -> str:
    """Keep the first required H2 section and drop later duplicates."""
    lines = (text or "").splitlines()
    out: list[str] = []
    seen: set[str] = set()
    i = 0
    while i < len(lines):
        heading = lines[i].strip()
        if heading in _DROP_SKILL_SECTIONS:
            i += 1
            while i < len(lines) and not re.match(r"^\s*##\s+", lines[i]):
                i += 1
            continue
        if heading in _REQUIRED_SKILL_SECTIONS and heading in seen:
            i += 1
            while i < len(lines) and not re.match(r"^\s*##\s+", lines[i]):
                i += 1
            continue
        if heading in _REQUIRED_SKILL_SECTIONS:
            seen.add(heading)
        out.append(lines[i])
        i += 1
    return "\n".join(out).strip() + ("\n" if out else "")


def _first_markdown_heading_index(lines: list[str]) -> int | None:
    for idx, line in enumerate(lines):
        if re.match(r"^\s*##\s+", line):
            return idx
    return None


def _promote_bare_frontmatter(text: str, expected_name: str) -> str:
    """Normalize malformed skill docs with a single YAML frontmatter block.

    Some models emit bare YAML followed by Markdown. Older repair code prepended
    a minimal frontmatter to that output, creating two metadata blocks. Prefer
    the richer model-emitted YAML when it is present.
    """

    stripped = (text or "").strip()
    if not stripped:
        return stripped

    def from_bare_yaml(block: str) -> str | None:
        lines = block.strip().splitlines()
        heading_idx = _first_markdown_heading_index(lines)
        if heading_idx is None or heading_idx == 0:
            return None
        prefix = "\n".join(lines[:heading_idx]).strip()
        body = "\n".join(lines[heading_idx:]).lstrip()
        if re.search(rf"(?m)^name:\s*{re.escape(expected_name)}\s*$", prefix):
            return f"---\n{prefix}\n---\n\n{body}".strip() + "\n"
        return None

    if not stripped.startswith("---"):
        return from_bare_yaml(stripped) or stripped

    lines = stripped.splitlines()
    first_close = next((idx for idx in range(1, len(lines)) if lines[idx].strip() == "---"), None)
    if first_close is None:
        return stripped
    rest = "\n".join(lines[first_close + 1:]).lstrip()
    if not rest:
        return stripped
    if rest.startswith("---"):
        rest_lines = rest.splitlines()
        after_extra_fence = "\n".join(rest_lines[1:]).lstrip()
        if after_extra_fence.startswith("## "):
            first_frontmatter = "\n".join(lines[: first_close + 1]).rstrip()
            return f"{first_frontmatter}\n\n{after_extra_fence}".strip() + "\n"
        second_close = next((idx for idx in range(1, len(rest_lines)) if rest_lines[idx].strip() == "---"), None)
        if second_close is not None:
            return rest.strip() + "\n"
    return from_bare_yaml(rest) or stripped



def _has_positive_empty_answer_instruction(text: str) -> bool:
    for match in re.finditer(r"\breturn\s+(?:an\s+)?empty\b", text or "", re.IGNORECASE):
        prefix = (text or "")[max(0, match.start() - 30):match.start()].lower()
        if "do not" not in prefix and "don't" not in prefix and "never" not in prefix:
            return True
    for match in re.finditer(r"\bempty\s+(?:or\s+low[- ]confidence\s+)?(?:answer|response)\b", text or "", re.IGNORECASE):
        prefix = (text or "")[max(0, match.start() - 30):match.start()].lower()
        if "do not" not in prefix and "don't" not in prefix and "never" not in prefix and "avoid" not in prefix:
            return True
    return False

def _minimal_frontmatter(stats: OperationStats) -> str:
    rule = _operation_rule_payload(stats.name)
    tags = rule.get("domain_tags") or []
    triggers = rule.get("triggers") or []
    lines = [
        "---",
        f"name: {stats.name}",
        f"description: {rule.get('description', stats.name)}",
        "version: 0.1.0",
        "domain_tags:",
    ]
    lines.extend(f"  - {tag}" for tag in tags[:8])
    lines.extend(["tools:", "  - code_interpreter", "inputs:", "  - image: PIL.Image", "outputs:", "  - answer: str", "  - evidence: str", "triggers:"])
    lines.extend(f"  - {trigger}" for trigger in triggers[:12])
    lines.extend(["---", ""])
    return "\n".join(lines)


def _repair_skill_text(text: str, stats: OperationStats) -> tuple[str, list[str]]:
    repaired = _promote_bare_frontmatter(text, stats.name)
    repaired = _dedupe_required_sections(repaired)
    reasons = _validate_skill_text(repaired, stats.name)
    if "missing_frontmatter" in reasons:
        repaired = _minimal_frontmatter(stats) + repaired.lstrip()
        repaired = _promote_bare_frontmatter(repaired, stats.name)
        repaired = _dedupe_required_sections(repaired)
        repaired_reasons = _validate_skill_text(repaired, stats.name)
        if not repaired_reasons:
            return repaired, []
        return repaired, repaired_reasons
    return repaired, reasons


def _fallback_skill_text(stats: OperationStats) -> str:
    """Render a safe schema-seed skill when the LLM output is unusable."""

    text = render_skill_card(build_skill_card(stats.name, examples=[]))
    text += "\n## Required Workflow\n"
    for idx, step in enumerate(_operation_rule_payload(stats.name).get("workflow_seed", []), 1):
        text += f"{idx}. {step}\n"
    text += "\n## Tool/Code Strategy\n"
    text += "- Use `code_interpreter` only when visual inspection needs crop, transform, counting support, or numeric computation.\n"
    text += "- Use the provided PIL.Image variable `image`; do not read external files or rely on unavailable libraries.\n"
    text += "\n## Output Contract\n"
    text += "- Return `<answer>final: FOUND | answer: <short observation> | evidence: <visual reason></answer>` when evidence is sufficient.\n"
    text += "- Return `<answer>final: NOT_FOUND | answer: not found | evidence: searched <regions or strategy></answer>` when the target is not found.\n"
    text += "- Return `<answer>final: UNCERTAIN | answer: unknown | evidence: <why insufficient></answer>` when evidence is insufficient.\n"
    text += "\n## Failure Recovery\n"
    text += "- If the first crop or analysis is inconclusive, revise the region or method once before finalizing uncertainty.\n"
    return text


def _validate_skill_text(text: str, expected_name: str) -> list[str]:
    reasons: list[str] = []
    stripped = (text or "").strip()
    if len(stripped) < 800:
        reasons.append("too_short")
    if not stripped.startswith("---"):
        reasons.append("missing_frontmatter")
    else:
        lines = stripped.splitlines()
        first_close = next((idx for idx in range(1, len(lines)) if lines[idx].strip() == "---"), None)
        if first_close is None:
            reasons.append("malformed_frontmatter")
        else:
            rest_lines = lines[first_close + 1:]
            heading_idx = _first_markdown_heading_index(rest_lines)
            pre_body = "\n".join(rest_lines[:heading_idx] if heading_idx is not None else rest_lines[:40])
            if re.search(r"(?m)^name:\s*", pre_body) or pre_body.lstrip().startswith("---"):
                reasons.append("duplicate_or_bare_frontmatter")
    if f"name: {expected_name}" not in stripped:
        reasons.append("missing_expected_name")
    for section in _DROP_SKILL_SECTIONS:
        if section in stripped:
            reasons.append(f"debug_section:{section}")
    for section in _REQUIRED_SKILL_SECTIONS:
        if section not in stripped:
            reasons.append(f"missing_section:{section}")
        elif _count_section(stripped, section) > 1:
            reasons.append(f"duplicate_section:{section}")
    for pattern in _BANNED_SKILL_PATTERNS:
        if re.search(pattern, stripped, re.IGNORECASE):
            reasons.append(f"banned_pattern:{pattern}")
    if _has_positive_empty_answer_instruction(stripped):
        reasons.append("positive_empty_answer_instruction")
    required_contracts = (
        "final: FOUND | answer:",
        "final: NOT_FOUND | answer: not found | evidence:",
        "final: UNCERTAIN | answer:",
    )
    for marker in required_contracts:
        if marker not in stripped:
            reasons.append(f"missing_contract:{marker}")
    return reasons

def _skill_prompt(stats: OperationStats) -> list[dict]:
    payload = _stats_payload(stats)
    user = f"""
Create a reusable SKILL.md for operation `{stats.name}` from the following mined trajectory statistics.

Requirements:
- Start with YAML frontmatter between --- lines.
- Include fields: name, description, version, domain_tags, tools, inputs, outputs, triggers.
- The body must include: When to Use, Not For, Required Workflow, Tool/Code Strategy, Stopping Conditions, Output Contract, Failure Recovery.
- Keep instructions general and portable across visual QA datasets.
- Use the exact section headings: ## When to Use, ## Not For, ## Required Workflow, ## Tool/Code Strategy, ## Stopping Conditions, ## Output Contract, ## Failure Recovery.
- Keep the file concise but complete: no helper function implementations, and code snippets no longer than 8 lines.
- If code is useful, describe robust code patterns using the existing PIL.Image variable `image`; do not use file paths, URLs, cv2/OpenCV, pytesseract, external OCR/detector libraries, segmentation APIs, or unavailable custom components.
- Prefer algorithmic steps and short crop/display examples over reusable functions.
- For color/material/action/pose attributes, first locate and visually verify the target; use crop/display only to improve visibility. Do not use mean RGB thresholding as the main evidence.
- Use only `code_interpreter` as the tool.
- The skill must be compatible with textual tool calls: `<tool_call>{{"name":"code_interpreter","arguments":{{"code":"..."}}}}</tool_call>`.
- The Output Contract section must list exactly these three final formats:
  - `<answer>final: FOUND | answer: <short observation> | evidence: <one short visual reason></answer>`
  - `<answer>final: NOT_FOUND | answer: not found | evidence: searched <specific regions or strategy></answer>`
  - `<answer>final: UNCERTAIN | answer: <best visible observation or unknown> | evidence: <why evidence is insufficient></answer>`
- Do not use placeholder contracts such as `final: [Answer]`, `final: [Color Name]`, or `final: [computed_value]`.
- Do not mention confidence, low-confidence, or empty answers. Use NOT_FOUND/UNCERTAIN with evidence instead.
- Avoid absolute claims like ALWAYS unless the operation truly requires code.
- Do not include dataset names or sample ids.

Mined statistics JSON:
{json.dumps(payload, ensure_ascii=False, indent=2)}

Return only the SKILL.md content.
""".strip()
    return [{"role": "system", "content": SKILL_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _meta_prompt(skill_texts: dict[str, str], stats: dict[str, OperationStats]) -> list[dict]:
    compact = []
    for name, text in skill_texts.items():
        desc = _extract_description(text)
        compact.append({"name": name, "description": desc, "count": stats[name].count if name in stats else 0})
    user = f"""
Write META_SKILL.md for this generated skill library.

Requirements:
- Explain that the orchestrator must explicitly put the selected skill in `arguments.skill`.
- Provide a routing table: question/subtask pattern -> skill -> when not to use.
- Every generated skill in the provided summaries must appear in the routing table exactly once.
- Correctly separate skills: do not route generic crop/zoom to image_transform unless orientation is wrong.
- Include chaining guidance: localization/crop first only when the final task needs a later task-specific skill.
- State that `object_counting` is not for color/material/action/location/existence questions; use it only when the final answer is a count.
- State that `region_crop_read` is not a generic whole-image search loop; use it for constrained regions, small text, labels, signs, numbers, or fine details.
- If `color_identification` exists, route small/distant/ambiguous color or material-color subtasks to it; when the color is directly visible from the original image, do not delegate and answer directly with <answer>...</answer>.
- If `attribute_identification` exists, route material/type/pose/action/state/facing subtasks to it after preserving the exact target and answer options.
- If `object_locator` exists, route pure target localization subtasks to it or use it as a precursor before attribute/count/relation skills, not as the final answer for color/text/count.
- State that direct visible answers should use <answer>...</answer> without delegation. If delegation is used, `arguments.skill` must be present; use "none" only when no listed skill applies.
- Do not write that omitting `arguments.skill` is correct in a delegate_agent call.
- Keep it benchmark-agnostic and concise.
- Include the exact canonical example as plain text, not inside a fenced code block. The example must be a pure OCR/fine-detail task, not chart/math/counting:
<tool_call>{{"call_id":"call_001","tool_name":"delegate_agent","arguments":{{"instruction":"Read the small serial number on the label.","skill":"region_crop_read"}}}}</tool_call>

Generated skill summaries:
{json.dumps(compact, ensure_ascii=False, indent=2)}

Return only META_SKILL.md content.
""".strip()
    return [{"role": "system", "content": META_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _repair_meta_skill_text(text: str) -> str:
    """Remove protocol-ambiguous routing language from generated META_SKILL.md."""
    lines = []
    for raw in (text or "").splitlines():
        lower = raw.lower()
        if "omit" in lower and "arguments.skill" in lower:
            continue
        if "omitting" in lower and "arguments.skill" in lower:
            continue
        if "skill argument is omitted" in lower:
            continue
        if "omit a skill" in lower:
            raw = raw.replace("omit a skill", "answer directly without delegation")
        lines.append(raw)
    repaired = "\n".join(lines).strip()
    reminder = (
        "\n\n## Protocol Reminder\n"
        "- If the orchestrator delegates with `delegate_agent`, it must include `arguments.skill`.\n"
        "- Use `\"skill\": \"none\"` only when no listed skill applies.\n"
        "- If no skill is needed because the answer is directly visible, do not call `delegate_agent`; answer directly with `<answer>...</answer>`."
    )
    if "if the orchestrator delegates with `delegate_agent`" not in repaired.lower():
        repaired += reminder
    return repaired.rstrip() + "\n"


def _write_one_skill(client: ChatModelClient, stats: OperationStats, output_dir: Path, model: str, max_tokens: int) -> tuple[str, str, list[str]]:
    raw_text = client.chat(_skill_prompt(stats), model=model, max_tokens=max_tokens, temperature=0.2, timeout=600)
    raw_text = _strip_fences(raw_text)
    text, fallback_reasons = _repair_skill_text(raw_text, stats)
    skill_dir = output_dir / stats.name
    skill_dir.mkdir(parents=True, exist_ok=True)
    if fallback_reasons:
        (skill_dir / "SKILL.invalid.md").write_text(raw_text.rstrip() + "\n")
        text = _fallback_skill_text(stats)
    (skill_dir / "SKILL.md").write_text(text.rstrip() + "\n")
    return stats.name, text, fallback_reasons


def write_llm_skill_library(
    traces: Iterable[SkillTrace],
    output_dir: str | Path,
    model: str = "qwen3.5-9b",
    endpoints: str | None = None,
    concurrency: int = 1,
    min_count: int = 1,
    max_ops: int | None = None,
    max_tokens_skill: int = 4096,
    max_tokens_meta: int = 4096,
    synthesize_code_components: bool = True,
    enable_thinking: bool | None = False,
    include_operations: Iterable[str] | None = None,
) -> dict:
    traces = list(traces)
    out = Path(output_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    skill_out = out / "skill_library"
    skill_out.mkdir(parents=True, exist_ok=True)

    stats = mine_operation_stats(traces)
    for op_name in include_operations or []:
        op_name = str(op_name).strip()
        if not op_name:
            continue
        if op_name not in stats:
            # Schema-seed operation: no train examples matched this operation,
            # but the fixed operation rule can still be used to ask the LLM for
            # a generic, benchmark-agnostic skill card.
            stats[op_name] = OperationStats(name=op_name)
    selected = [item for item in stats.values() if item.count >= min_count or item.name in set(include_operations or [])]
    selected.sort(key=lambda item: (-item.count, item.name))
    if max_ops is not None:
        selected = selected[:max_ops]

    endpoints_list = [x.strip() for x in endpoints.split(",") if x.strip()] if endpoints else None
    client = ChatModelClient.from_env(model=model, endpoints=",".join(endpoints_list) if endpoints_list else None, enable_thinking=enable_thinking)
    skill_texts: dict[str, str] = {}
    fallback_report: dict[str, list[str]] = {}
    concurrency = max(1, int(concurrency))
    if concurrency == 1:
        for item in selected:
            name, text, fallback_reasons = _write_one_skill(client, item, skill_out, model, max_tokens_skill)
            skill_texts[name] = text
            if fallback_reasons:
                fallback_report[name] = fallback_reasons
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futures = [ex.submit(_write_one_skill, client, item, skill_out, model, max_tokens_skill) for item in selected]
            for fut in as_completed(futures):
                name, text, fallback_reasons = fut.result()
                skill_texts[name] = text
                if fallback_reasons:
                    fallback_report[name] = fallback_reasons

    meta_text = client.chat(_meta_prompt(skill_texts, stats), model=model, max_tokens=max_tokens_meta, temperature=0.2, timeout=600)
    meta_text = _repair_meta_skill_text(_strip_fences(meta_text))
    (skill_out / "META_SKILL.md").write_text(meta_text)

    component_reports = []
    if synthesize_code_components:
        component_reports = synthesize_components(stats, skill_out)

    summary = summarize_traces(traces)
    report = {
        "mode": "llm_from_scratch",
        "model": model,
        "endpoints": client.endpoints,
        "concurrency": concurrency,
        "enable_thinking": enable_thinking,
        "include_operations": sorted({str(x).strip() for x in include_operations or [] if str(x).strip()}),
        "generated_skills": sorted(skill_texts),
        "fallbacks": fallback_report,
        "skill_library": str(skill_out),
        "summary": summary,
        "components": [item.to_json() for item in component_reports],
    }
    (out / "trace_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (out / "train_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (out / "component_report.json").write_text(
        json.dumps([item.to_json() for item in component_reports], indent=2, ensure_ascii=False) + "\n"
    )
    (out / "traces.jsonl").write_text(traces_to_jsonl(traces) + ("\n" if traces else ""))
    (out / "README.md").write_text(
        "# LLM From-Scratch Skill Library\n\n"
        "This run starts from an empty skill_library directory and asks the configured LLM to write SKILL.md/META_SKILL.md from mined training traces.\n\n"
        f"- Model: `{model}`\n"
        f"- Generated skills: {', '.join(sorted(skill_texts))}\n"
        f"- Candidate skill library: `{skill_out}`\n"
    )
    return report
