"""Ontology-free skill library writer for skill_creator.

This path intentionally does not use the fixed operation taxonomy from
operations.py and does not read the orchestrator runtime skill library. It asks a
local model to infer reusable visual skills from sampled training trajectories,
merge them into a compact skill set, then write runtime SKILL.md/META_SKILL.md.
"""

from __future__ import annotations

import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .component_synthesizer import synthesize_components
from .llm_skill_writer import (
    _extract_description,
    _minimal_frontmatter,
    _repair_meta_skill_text,
    _repair_skill_text,
    _strip_fences,
)
from .model_client import ChatModelClient
from .operation_miner import OperationStats, summarize_traces
from .trace_schema import SkillTrace, traces_to_jsonl

RESERVED_SKILL_NAMES = {
    "attribute_identification",
    "color_identification",
    "image_transform",
    "math_reasoning",
    "maze_solver",
    "object_counting",
    "object_locator",
    "region_crop_read",
    "spatial_reasoning",
    "spot_difference",
    "visual_arrangement",
}

TAXONOMY_LEAK_TERMS = {
    "analysis",
    "attribute",
    "classification",
    "color",
    "count",
    "crop",
    "detection",
    "extraction",
    "filtering",
    "identification",
    "interpretation",
    "localization",
    "locator",
    "mapping",
    "object",
    "position",
    "recognition",
    "region",
    "reasoning",
    "spatial",
    "transcription",
    "transform",
    "verification",
}

CONTRACT_NAME_SUFFIXES = {"handoff", "review", "trace", "comparison", "alignment"}
NEUTRAL_DOMAIN_TAGS = {"evidence_contract", "handoff", "visual_qa", "chart", "text", "pattern", "relation"}
FRONTMATTER_LEAK_TERMS = {
    "analysis",
    "classification",
    "crop",
    "detection",
    "extraction",
    "identification",
    "interpretation",
    "localization",
    "mapping",
    "recognition",
    "reasoning",
    "transcription",
    "transform",
    "verification",
}

DISCOVERY_SYSTEM_PROMPT = """You are discovering reusable SubAgent evidence contracts from training trajectories.
Infer candidates from the visual evidence needed to solve recurring question situations.
Do not use any predefined skill taxonomy, existing XSkill skill names, or operation-label names.
Do not name skills after primitive operations such as extraction, transcription, classification, mapping, verification, analysis, detecting, identifying, counting, cropping, reading, or spatial reasoning.
Do not mention dataset names, benchmark names, sample ids, or held-out sets.
Return JSON only.
"""

MERGE_SYSTEM_PROMPT = """You are merging locally discovered SubAgent evidence contracts into a compact runtime skill library.
The final skill names must be new, benchmark-agnostic, and must not look like common visual-operation taxonomy names.
Name skills by the evidence situation and handoff contract, not by primitive operations; final names should end with handoff, review, trace, comparison, or alignment.
Use 6-10 skills total unless the evidence strongly requires fewer or more.
Return JSON only.
"""

SKILL_WRITE_SYSTEM_PROMPT = """You are writing one runtime SKILL.md file for an XSkill SubAgent.
The skill was discovered from data, not from a predefined taxonomy. Keep it general and benchmark-agnostic.
Frontmatter domain_tags must be neutral tags such as evidence_contract, handoff, visual_qa, chart, text, pattern, or relation; never use old operation-taxonomy tags such as spatial_reasoning, object_localization, region_crop_read, attribute_identification, color_identification, object_counting, math_reasoning, or image_transform.
The SubAgent receives a PIL.Image variable named `image` and can call only textual code_interpreter tool calls.
Crops, zooms, and displays are internal inspection aids only; the SubAgent cannot pass image crops back to the orchestrator. Final output must be textual observation plus evidence.
Do not mention dataset names, benchmark names, sample ids, or held-out evaluation sets.
Do not use unavailable libraries such as cv2/OpenCV, pytesseract, external OCR engines, external detectors, file paths, or URLs.
The Output Contract section must use exactly these SubAgent final formats:
- `<answer>final: FOUND | answer: <short observation> | evidence: <one short visual reason></answer>`
- `<answer>final: NOT_FOUND | answer: not found | evidence: searched <specific regions or strategy></answer>`
- `<answer>final: UNCERTAIN | answer: <best visible observation or unknown> | evidence: <why evidence is insufficient></answer>`
Do not write placeholder contracts such as `final: [Answer]`; do not mention confidence or low-confidence; never instruct the SubAgent to return an empty answer.
Return only the complete SKILL.md file.
"""

META_WRITE_SYSTEM_PROMPT = """You are writing META_SKILL.md for an ontology-free XSkill skill library.
Explain routing by discovered skill purpose, not by predefined operation taxonomy.
Protocol rule: if the orchestrator calls delegate_agent, arguments.skill is required. For directly visible cases, say to answer directly with <answer>...</answer>; never say to omit arguments.skill in a delegate_agent call.
Do not mention dataset names, benchmark names, sample ids, or held-out evaluation sets.
Return only META_SKILL.md.
"""


def _slugify(name: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    text = re.sub(r"_+", "_", text)
    return text[:64] or "discovered_skill"


def _has_taxonomy_leak(name: str) -> bool:
    name = _slugify(name)
    if name in RESERVED_SKILL_NAMES:
        return True
    return any(term in name.split("_") for term in TAXONOMY_LEAK_TERMS)


def _neutralized_name(raw_name: str) -> str:
    tokens = [tok for tok in _slugify(raw_name).split("_") if tok and tok not in TAXONOMY_LEAK_TERMS]
    if not tokens:
        tokens = ["evidence"]
    if tokens[-1] not in CONTRACT_NAME_SUFFIXES:
        tokens.append("handoff")
    return "_".join(tokens[:6])


def _unique_name(raw_name: str, used: set[str]) -> str:
    base = _slugify(raw_name)
    if base.startswith("handoff_"):
        base = base[len("handoff_"):]
    if _has_taxonomy_leak(base):
        base = _neutralized_name(base)
    elif base.split("_")[-1] not in CONTRACT_NAME_SUFFIXES:
        base = f"{base}_handoff"
    name = base
    idx = 2
    while name in used or name in RESERVED_SKILL_NAMES:
        name = f"{base}_{idx}"
        idx += 1
    used.add(name)
    return name


def _compact_action_summary(trace: SkillTrace) -> dict:
    action_kinds = []
    code_flags = set()
    for action in trace.actions[:20]:
        if action.kind:
            action_kinds.append(action.kind)
        code = (action.code or "").lower()
        if ".crop(" in code or "crop(" in code:
            code_flags.add("crop")
        if ".resize(" in code or "resize(" in code:
            code_flags.add("resize")
        if ".rotate(" in code or "rotate(" in code:
            code_flags.add("rotate")
        if "flip" in code or "mirror" in code:
            code_flags.add("flip_or_mirror")
        if "plt." in code or "matplotlib" in code:
            code_flags.add("visualize")
        if any(tok in code for tok in ("sum(", "len(", "mean", "max(", "min(")):
            code_flags.add("compute")
    return {
        "trace_id": trace.trace_id,
        "question": trace.question[:420],
        "answer_style": _answer_style(trace),
        "action_kinds": action_kinds[:12],
        # Tool/code hints are intentionally omitted from Stage-A discovery so
        # primitive operations do not become the skill ontology. Stage-B rollout
        # reflection can add reusable code components later.
    }


def _answer_style(trace: SkillTrace) -> str:
    answer = (trace.answer or "").strip()
    question = trace.question or ""
    if re.search(r"\b[A-D][.)]", question):
        return "multiple_choice"
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", answer):
        return "numeric"
    if len(answer.split()) <= 3:
        return "short_text"
    return "free_form"


def _chunks(items: list[SkillTrace], size: int) -> list[list[SkillTrace]]:
    return [items[i:i + size] for i in range(0, len(items), size)]


def _parse_json_object(text: str):
    text = _strip_fences(text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        repaired = re.sub(r",\s*([}\]])", r"\1", text)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError:
            pass
    match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if match:
        snippet = re.sub(r",\s*([}\]])", r"\1", match.group(1))
        return json.loads(snippet)
    raise ValueError("model did not return JSON")


def _discovery_prompt(batch: list[SkillTrace], max_candidates: int) -> list[dict]:
    examples = [_compact_action_summary(trace) for trace in batch]
    user = f"""
Discover reusable visual reasoning skill candidates from these training trajectories.

Rules:
- Propose candidates based on recurring evidence handoffs that a SubAgent can return to an orchestrator, not benchmark labels.
- Do not use these reserved names: {', '.join(sorted(RESERVED_SKILL_NAMES))}.
- Do not use these operation words in candidate names: {', '.join(sorted(TAXONOMY_LEAK_TERMS))}.
- A candidate should describe when delegated evidence is needed, what evidence to gather, and what answer boundary to respect.
- Candidate names must end with one of: handoff, review, trace, comparison, alignment.
- Prefer neutral evidence-contract handles such as "anchor_pair_handoff", "label_value_handoff", "panel_curve_trace", or "fine_mark_review" over operation labels.
- Return at most {max_candidates} candidates.

Return JSON with this shape:
{{
  "candidates": [
    {{
      "name": "new_evidence_contract_name",
      "purpose": "what recurring evidence handoff this supports",
      "when_to_use": ["visual situation where delegation is useful"],
      "workflow": ["evidence-gathering steps without solving the full original question"],
      "failure_modes": ["when the evidence handoff can mislead"],
      "evidence_from_batch": ["short paraphrase of recurring evidence, no ids"]
    }}
  ]
}}

Trajectory summaries:
{json.dumps(examples, ensure_ascii=False, indent=2)}
""".strip()
    return [{"role": "system", "content": DISCOVERY_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _merge_prompt(local_candidates: list[dict], final_min: int, final_max: int) -> list[dict]:
    user = f"""
Merge local candidates into a compact ontology-free runtime skill library.

Rules:
- Use between {final_min} and {final_max} final skills unless impossible.
- Do not use these reserved names: {', '.join(sorted(RESERVED_SKILL_NAMES))}.
- Do not use these operation words in final names: {', '.join(sorted(TAXONOMY_LEAK_TERMS))}.
- Final names must end with one of: {', '.join(sorted(CONTRACT_NAME_SUFFIXES))}.
- Merge near-duplicates, split overly broad candidates, and keep names tied to evidence handoff situations.
- Each final skill must include enough information to write SKILL.md later, but keep it compact.
- Skills may use crop/zoom internally, but no spec may say the SubAgent returns crops, patches, views, or image regions to the orchestrator; the returned artifact is textual observation/evidence only.
- Each list field may contain at most 4 short items; source_candidate_names may contain at most 5 names.
- Do not put confidence, low-confidence, empty answer, or unavailable-code instructions in any field. Use NOT_FOUND/UNCERTAIN semantics instead.
- Avoid generic or operation-label names such as visual_reasoning, object_detection, attribute_identification, spatial_reasoning, region_crop_read, text_extraction, color_check, text_transcription, geometric_classification, data_analysis, or counting.

Return JSON with this shape:
{{
  "skills": [
    {{
      "name": "new_skill_name",
      "purpose": "...",
      "description": "...",
      "triggers": ["..."],
      "not_for": ["..."],
      "workflow": ["..."],
      "stopping_conditions": ["..."],
      "failure_recovery": ["..."],
      "source_candidate_names": ["..."]
    }}
  ],
  "merge_notes": ["..."]
}}

Local candidates:
{json.dumps(local_candidates, ensure_ascii=False, indent=2)}
""".strip()
    return [{"role": "system", "content": MERGE_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _skill_write_prompt(spec: dict) -> list[dict]:
    name = spec["name"]
    user = f"""
Write SKILL.md for this ontology-free discovered skill.

Requirements:
- Start with YAML frontmatter between --- lines.
- Include fields: name, description, version, domain_tags, tools, inputs, outputs, triggers.
- The frontmatter name must be exactly: {name}
- Frontmatter domain_tags must not contain old operation taxonomy names or operation-style tags.
- The body must include exactly these headings:
  ## When to Use
  ## Not For
  ## Required Workflow
  ## Tool/Code Strategy
  ## Stopping Conditions
  ## Output Contract
  ## Failure Recovery
- Keep instructions concise and portable across visual QA datasets.
- Use only `code_interpreter` as a tool.
- If code is useful, describe patterns using the existing PIL.Image variable `image`; no helper functions longer than 8 lines.
- Do not use file paths, URLs, cv2/OpenCV, pytesseract, external OCR/detector libraries, segmentation APIs, or unavailable custom components.
- Do not write that the SubAgent returns crops, patches, views, or image regions; it may inspect them internally and must return textual observation/evidence.
- Output Contract must list exactly the three fixed formats from the system prompt.

Discovered skill spec:
{json.dumps(spec, ensure_ascii=False, indent=2)}
""".strip()
    return [{"role": "system", "content": SKILL_WRITE_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _meta_write_prompt(skill_texts: dict[str, str], specs: list[dict]) -> list[dict]:
    summaries = [
        {"name": name, "description": _extract_description(text)}
        for name, text in sorted(skill_texts.items())
    ]
    user = f"""
Write META_SKILL.md for this ontology-free skill library.

Requirements:
- Explain that the orchestrator must explicitly put the selected skill in `arguments.skill`.
- Provide a routing table: question/subtask pattern -> skill -> when not to use.
- Every generated skill must appear in the routing table exactly once.
- Include chaining guidance only when a discovered skill naturally produces evidence for another discovered skill.
- State that direct visible answers should use <answer>...</answer> without delegation. If delegation is used, `arguments.skill` must be present; use "none" only when no listed skill applies.
- Do not use reserved taxonomy names as section headings.
- Include this canonical example as plain text, using one of the generated skills:
<tool_call>{{"call_id":"call_001","tool_name":"delegate_agent","arguments":{{"instruction":"Inspect the visually ambiguous detail and report the observed evidence.","skill":"<generated_skill_name>"}}}}</tool_call>

Skill summaries:
{json.dumps(summaries, ensure_ascii=False, indent=2)}

Merged specs:
{json.dumps(specs, ensure_ascii=False, indent=2)}
""".strip()
    return [{"role": "system", "content": META_WRITE_SYSTEM_PROMPT}, {"role": "user", "content": user}]




def _frontmatter_block(text: str) -> str:
    match = re.match(r"^---\s*\n(.*?)\n---", text or "", re.DOTALL)
    return match.group(1) if match else ""


def _frontmatter_domain_tags(text: str) -> list[str]:
    frontmatter = _frontmatter_block(text)
    if not frontmatter:
        return []
    tags: list[str] = []
    in_tags = False
    for line in frontmatter.splitlines():
        stripped = line.strip()
        if stripped == "domain_tags:":
            in_tags = True
            continue
        if in_tags:
            if re.match(r"^\s*-\s+", line):
                tags.append(re.sub(r"^\s*-\s+", "", line).strip().lower())
                continue
            break
    return tags


def _sanitize_neutral_frontmatter_tags(text: str) -> str:
    match = re.match(r"^(---\s*\n)(.*?)(\n---)(.*)$", text or "", re.DOTALL)
    if not match:
        return text
    prefix, frontmatter, suffix, body = match.groups()
    lines = frontmatter.splitlines()
    out: list[str] = []
    in_tags = False
    kept_tag = False
    for line in lines:
        stripped = line.strip()
        if stripped == "domain_tags:":
            out.append(line)
            in_tags = True
            kept_tag = False
            continue
        if in_tags:
            if re.match(r"^\s*-\s+", line):
                tag = re.sub(r"^\s*-\s+", "", line).strip()
                if tag in NEUTRAL_DOMAIN_TAGS:
                    out.append(f"  - {tag}")
                    kept_tag = True
                continue
            if not kept_tag:
                out.append("  - evidence_contract")
                out.append("  - visual_qa")
                kept_tag = True
            in_tags = False
        out.append(line)
    if in_tags and not kept_tag:
        out.append("  - evidence_contract")
        out.append("  - visual_qa")
    return prefix + "\n".join(out).rstrip() + suffix + body


def _validate_ontology_free_skill_text(text: str) -> list[str]:
    reasons: list[str] = []
    lowered = text.lower()
    for reserved in RESERVED_SKILL_NAMES:
        if reserved.lower() in lowered:
            reasons.append(f"ontology_leak_reserved:{reserved}")
    frontmatter_tags = _frontmatter_domain_tags(text)
    for tag in frontmatter_tags:
        for term in FRONTMATTER_LEAK_TERMS:
            if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", tag):
                reasons.append(f"ontology_leak_frontmatter:{term}")
    crop_return_patterns = (
        r"\breturns?\s+(?:the\s+)?(?:cropped\s+)?(?:crop|view|region|patch)\b",
        r"\breturns?\s+(?:a\s+|an\s+)?(?:crop|cropped\s+view|cropped\s+region|cropped\s+patch)\b",
        r"\breturn\s+(?:the\s+)?(?:cropped\s+)?(?:crop|view|region|patch)\b",
        r"\breturn\s+(?:a\s+|an\s+)?(?:crop|cropped\s+view|cropped\s+region|cropped\s+patch)\b",
    )
    for pattern in crop_return_patterns:
        if re.search(pattern, text or "", re.IGNORECASE):
            reasons.append(f"nontextual_crop_return:{pattern}")
    return reasons

def _skill_repair_prompt(spec: dict, invalid_text: str, reasons: list[str]) -> list[dict]:
    user = f"""
The previous SKILL.md for this discovered skill failed validation. Rewrite the complete SKILL.md from scratch.

Validation failures:
{json.dumps(reasons, ensure_ascii=False, indent=2)}

Hard requirements:
- Keep the frontmatter name exactly: {spec["name"]}
- Include each required heading exactly once.
- Use the exact three Output Contract formats.
- Do not mention confidence, low-confidence, empty answers, get_dominant_color, mean_color, cv2/OpenCV, OCR engines, file paths, dataset names, sample ids, old operation-taxonomy tags, or returning crops/patches/images/views as outputs.
- If evidence is weak, instruct the SubAgent to return UNCERTAIN with evidence, not confidence language.

Discovered skill spec:
{json.dumps(spec, ensure_ascii=False, indent=2)}

Invalid previous draft for reference only; do not copy invalid wording:
{invalid_text[:5000]}

Return only the corrected complete SKILL.md file.
""".strip()
    return [{"role": "system", "content": SKILL_WRITE_SYSTEM_PROMPT}, {"role": "user", "content": user}]


def _sanitize_fallback_item(item: str) -> str:
    text = str(item)
    text = re.sub(r"low[- ]confidence", "UNCERTAIN with evidence", text, flags=re.IGNORECASE)
    text = re.sub(r"\bconfidence\b", "evidence sufficiency", text, flags=re.IGNORECASE)
    text = re.sub(r"get_dominant_color", "visual color comparison", text, flags=re.IGNORECASE)
    text = re.sub(r"mean_color", "visual color comparison", text, flags=re.IGNORECASE)
    return text


def _compact_spec_value(key: str, value):
    if isinstance(value, list):
        limit = 5 if key == "source_candidate_names" else 4
        cleaned = []
        seen = set()
        for item in value:
            if isinstance(item, str):
                item = item.strip()[:220]
            if item in seen:
                continue
            seen.add(item)
            cleaned.append(item)
            if len(cleaned) >= limit:
                break
        return cleaned
    if isinstance(value, str):
        return value.strip()[:700]
    return value


def _compact_skill_spec(spec: dict) -> dict:
    return {key: _compact_spec_value(key, value) for key, value in spec.items()}

def _fallback_skill_text(spec: dict) -> str:
    name = spec["name"]
    stats = OperationStats(name=name)
    text = _minimal_frontmatter(stats)
    text += "## When to Use\n"
    for item in spec.get("triggers") or spec.get("when_to_use") or [spec.get("purpose", name)]:
        text += f"- {_sanitize_fallback_item(item)}\n"
    text += "\n## Not For\n"
    for item in spec.get("not_for") or ["Do not use when the answer is directly obvious without additional evidence."]:
        text += f"- {_sanitize_fallback_item(item)}\n"
    text += "\n## Required Workflow\n"
    for idx, item in enumerate(spec.get("workflow") or ["Identify the target evidence, inspect it, and report only the delegated subtask result."], 1):
        text += f"{idx}. {_sanitize_fallback_item(item)}\n"
    text += "\n## Tool/Code Strategy\n- Use `code_interpreter` only for crop, transform, visualization, counting support, or numeric computation that directly supports the subtask.\n"
    text += "- Use the provided PIL.Image variable `image`; do not read external files or rely on unavailable libraries.\n"
    text += "\n## Stopping Conditions\n"
    for item in spec.get("stopping_conditions") or ["The requested evidence is visually sufficient.", "Evidence remains insufficient after one focused recovery attempt."]:
        text += f"- {_sanitize_fallback_item(item)}\n"
    text += "\n## Output Contract\n"
    text += "- Return `<answer>final: FOUND | answer: <short observation> | evidence: <visual reason></answer>` when evidence is sufficient.\n"
    text += "- Return `<answer>final: NOT_FOUND | answer: not found | evidence: searched <regions or strategy></answer>` when the target is not found.\n"
    text += "- Return `<answer>final: UNCERTAIN | answer: unknown | evidence: <why insufficient></answer>` when evidence is insufficient.\n"
    text += "\n## Failure Recovery\n"
    for item in spec.get("failure_recovery") or ["Change region, scale, or method once; then return UNCERTAIN with evidence if still unresolved."]:
        text += f"- {_sanitize_fallback_item(item)}\n"
    return text


def _write_one_skill(client: ChatModelClient, spec: dict, skill_out: Path, model: str, max_tokens: int) -> tuple[str, str, list[str]]:
    raw = client.chat(_skill_write_prompt(spec), model=model, max_tokens=max_tokens, temperature=0.2, timeout=600)
    raw = _strip_fences(raw)
    stats = OperationStats(name=spec["name"])
    text, reasons = _repair_skill_text(raw, stats)
    text = _sanitize_neutral_frontmatter_tags(text)
    reasons = reasons + _validate_ontology_free_skill_text(text)
    skill_dir = skill_out / spec["name"]
    skill_dir.mkdir(parents=True, exist_ok=True)
    if reasons:
        (skill_dir / "SKILL.invalid.md").write_text(raw.rstrip() + "\n")
        repair_raw = client.chat(_skill_repair_prompt(spec, raw, reasons), model=model, max_tokens=max_tokens, temperature=0.1, timeout=600)
        repair_raw = _strip_fences(repair_raw)
        repaired_text, repaired_reasons = _repair_skill_text(repair_raw, stats)
        repaired_reasons = repaired_reasons + _validate_ontology_free_skill_text(repaired_text)
        if repaired_reasons:
            (skill_dir / "SKILL.repair_invalid.md").write_text(repair_raw.rstrip() + "\n")
            fallback_text, fallback_reasons = _repair_skill_text(_fallback_skill_text(spec), stats)
            fallback_text = _sanitize_neutral_frontmatter_tags(fallback_text)
            fallback_reasons = fallback_reasons + _validate_ontology_free_skill_text(fallback_text)
            text = fallback_text
            reasons = reasons + [f"repair:{reason}" for reason in repaired_reasons] + [f"fallback:{reason}" for reason in fallback_reasons]
        else:
            text = repaired_text
            reasons = []
    (skill_dir / "SKILL.md").write_text(text.rstrip() + "\n")
    return spec["name"], text, reasons



def _append_progress(out: Path, event: str, **payload) -> None:
    entry = {
        "time": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **payload,
    }
    with (out / "progress.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    details = " ".join(f"{key}={value}" for key, value in payload.items() if isinstance(value, (int, float, str, bool)))
    print(f"[skill_creator] {event} {details}".rstrip(), flush=True)

def write_ontology_free_skill_library(
    traces: Iterable[SkillTrace],
    output_dir: str | Path,
    model: str = "qwen3.5-9b",
    endpoints: str | None = None,
    concurrency: int = 1,
    batch_size: int = 64,
    max_local_candidates: int = 6,
    final_min_skills: int = 6,
    final_max_skills: int = 10,
    max_tokens_discovery: int = 4096,
    max_tokens_merge: int = 8192,
    max_tokens_skill: int = 4096,
    max_tokens_meta: int = 4096,
    enable_thinking: bool | None = False,
    synthesize_code_components: bool = True,
) -> dict:
    traces = list(traces)
    out = Path(output_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    skill_out = out / "skill_library"
    skill_out.mkdir(parents=True, exist_ok=True)

    client = ChatModelClient.from_env(model=model, endpoints=endpoints, enable_thinking=enable_thinking)
    batches = _chunks(traces, max(1, int(batch_size)))
    local_candidates: list[dict] = []
    discovery_errors: list[dict] = []
    discovery_dir = out / "discovery_batches"
    discovery_dir.mkdir(parents=True, exist_ok=True)
    _append_progress(out, "stage_a_start", traces=len(traces), batches=len(batches), concurrency=concurrency, batch_size=batch_size)

    def discover_one(batch_idx: int, batch: list[SkillTrace]) -> tuple[int, list[dict], str | None]:
        messages = _discovery_prompt(batch, max_local_candidates)
        last_error = None
        for attempt, temperature in enumerate((0.25, 0.05), 1):
            try:
                raw = client.chat(
                    messages,
                    model=model,
                    max_tokens=max_tokens_discovery,
                    temperature=temperature,
                    timeout=600,
                )
                data = _parse_json_object(raw)
                candidates = data.get("candidates", data if isinstance(data, list) else [])
                if not isinstance(candidates, list):
                    candidates = []
                return batch_idx, candidates, None
            except Exception as exc:
                last_error = str(exc)
                messages = messages + [
                    {"role": "assistant", "content": raw if "raw" in locals() else ""},
                    {"role": "user", "content": "The previous response was not valid JSON. Return only valid JSON matching the requested schema, with no markdown and no trailing commas."},
                ]
        return batch_idx, [], last_error

    concurrency = max(1, int(concurrency))
    discovery_results = []
    if concurrency == 1:
        for i, batch in enumerate(batches):
            result = discover_one(i, batch)
            discovery_results.append(result)
            batch_idx, candidates, error = result
            (discovery_dir / f"batch_{batch_idx:04d}.json").write_text(
                json.dumps({"batch": batch_idx, "candidates": candidates, "error": error}, indent=2, ensure_ascii=False) + "\n"
            )
            _append_progress(out, "discovery_batch_done", batch=batch_idx, candidates=len(candidates), error=bool(error))
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futures = [ex.submit(discover_one, i, batch) for i, batch in enumerate(batches)]
            for fut in as_completed(futures):
                result = fut.result()
                discovery_results.append(result)
                batch_idx, candidates, error = result
                (discovery_dir / f"batch_{batch_idx:04d}.json").write_text(
                    json.dumps({"batch": batch_idx, "candidates": candidates, "error": error}, indent=2, ensure_ascii=False) + "\n"
                )
                _append_progress(out, "discovery_batch_done", batch=batch_idx, candidates=len(candidates), error=bool(error))
    for batch_idx, candidates, error in sorted(discovery_results, key=lambda x: x[0]):
        if error:
            discovery_errors.append({"batch": batch_idx, "error": error})
        for cand in candidates:
            if isinstance(cand, dict):
                cand = dict(cand)
                cand["batch_index"] = batch_idx
                local_candidates.append(cand)
    (out / "local_candidates.partial.json").write_text(json.dumps(local_candidates, indent=2, ensure_ascii=False) + "\n")
    _append_progress(out, "discovery_done", local_candidate_count=len(local_candidates), errors=len(discovery_errors))

    _append_progress(out, "merge_start", local_candidate_count=len(local_candidates))
    merge_messages = _merge_prompt(local_candidates, final_min_skills, final_max_skills)
    merge_data = None
    merge_errors: list[str] = []
    for attempt, temperature in enumerate((0.2, 0.05), 1):
        merge_raw = client.chat(
            merge_messages,
            model=model,
            max_tokens=max_tokens_merge,
            temperature=temperature,
            timeout=600,
        )
        (out / f"merge_raw_attempt_{attempt}.txt").write_text(merge_raw.rstrip() + "\n")
        try:
            merge_data = _parse_json_object(merge_raw)
            break
        except Exception as exc:
            merge_errors.append(str(exc))
            _append_progress(out, "merge_retry", attempt=attempt, error=str(exc)[:180])
            merge_messages = merge_messages + [
                {"role": "user", "content": "The previous merge response was invalid JSON or too long. Return only compact valid JSON matching the schema. Keep each list to at most 3 short items and source_candidate_names to at most 4 names. No markdown, no comments, no trailing commas."},
            ]
    if merge_data is None:
        raise RuntimeError(f"ontology-free merge failed JSON parsing after retries: {merge_errors}")
    specs = merge_data.get("skills", merge_data if isinstance(merge_data, list) else [])
    if not isinstance(specs, list) or not specs:
        raise RuntimeError("ontology-free merge produced no skills")
    _append_progress(out, "merge_done", raw_skill_count=len(specs), merge_retries=len(merge_errors))

    used: set[str] = set()
    normalized_specs: list[dict] = []
    for spec in specs:
        if not isinstance(spec, dict):
            continue
        spec = _compact_skill_spec(dict(spec))
        spec["original_name"] = str(spec.get("name") or "")
        spec["name"] = _unique_name(str(spec.get("name") or spec.get("purpose") or "discovered_skill"), used)
        normalized_specs.append(spec)
    (out / "merged_skill_specs.partial.json").write_text(json.dumps(normalized_specs, indent=2, ensure_ascii=False) + "\n")
    _append_progress(out, "skill_write_start", skills=len(normalized_specs))

    skill_texts: dict[str, str] = {}
    fallback_report: dict[str, list[str]] = {}
    if concurrency == 1:
        skill_results = []
        for spec in normalized_specs:
            result = _write_one_skill(client, spec, skill_out, model, max_tokens_skill)
            skill_results.append(result)
            _append_progress(out, "skill_write_done", skill=result[0], fallback=bool(result[2]))
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            futures = [ex.submit(_write_one_skill, client, spec, skill_out, model, max_tokens_skill) for spec in normalized_specs]
            skill_results = []
            for fut in as_completed(futures):
                result = fut.result()
                skill_results.append(result)
                _append_progress(out, "skill_write_done", skill=result[0], fallback=bool(result[2]))
    for name, text, reasons in skill_results:
        skill_texts[name] = text
        if reasons:
            fallback_report[name] = reasons

    _append_progress(out, "meta_write_start", skills=len(skill_texts))
    meta_raw = client.chat(
        _meta_write_prompt(skill_texts, normalized_specs),
        model=model,
        max_tokens=max_tokens_meta,
        temperature=0.2,
        timeout=600,
    )
    meta_text = _repair_meta_skill_text(_strip_fences(meta_raw))
    for spec in normalized_specs:
        if "<generated_skill_name>" in meta_text:
            meta_text = meta_text.replace("<generated_skill_name>", spec["name"], 1)
            break
    (skill_out / "META_SKILL.md").write_text(meta_text)
    _append_progress(out, "meta_write_done")

    component_reports = []
    if synthesize_code_components:
        # Components still use mined code-pattern statistics, but are attached to
        # discovered skill names only when the skill purpose indicates a match.
        # Keep this conservative: no automatic component synthesis for ontology-free
        # names until Stage-B rollouts identify code-pattern needs.
        component_reports = []

    summary = summarize_traces(traces)
    summary.pop("operations", None)
    report = {
        "mode": "ontology_free_llm_from_scratch",
        "model": model,
        "endpoints": client.endpoints,
        "concurrency": concurrency,
        "enable_thinking": enable_thinking,
        "batch_size": batch_size,
        "num_batches": len(batches),
        "local_candidate_count": len(local_candidates),
        "discovery_errors": discovery_errors,
        "reserved_skill_names": sorted(RESERVED_SKILL_NAMES),
        "generated_skills": sorted(skill_texts),
        "skill_specs": normalized_specs,
        "taxonomy_leak_names": [spec["name"] for spec in normalized_specs if _has_taxonomy_leak(spec["name"])],
        "fallbacks": fallback_report,
        "skill_library": str(skill_out),
        "summary": summary,
        "components": component_reports,
    }
    (out / "local_candidates.json").write_text(json.dumps(local_candidates, indent=2, ensure_ascii=False) + "\n")
    (out / "merged_skill_specs.json").write_text(json.dumps(normalized_specs, indent=2, ensure_ascii=False) + "\n")
    (out / "trace_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    (out / "train_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (out / "component_report.json").write_text(json.dumps(component_reports, indent=2, ensure_ascii=False) + "\n")
    (out / "traces.jsonl").write_text(traces_to_jsonl(traces) + ("\n" if traces else ""))
    (out / "README.md").write_text(
        "# Ontology-Free Skill Library\n\n"
        "This run starts from training trajectories and asks the model to discover skill candidates without using the fixed operation taxonomy or runtime skill names.\n\n"
        f"- Model: `{model}`\n"
        f"- Generated skills: {', '.join(sorted(skill_texts))}\n"
        f"- Candidate skill library: `{skill_out}`\n"
    )
    _append_progress(out, "stage_a_done", generated_skills=len(skill_texts), local_candidate_count=len(local_candidates))
    return report
