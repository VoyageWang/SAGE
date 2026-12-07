"""Shared parsing helpers for SFT trajectory adapters."""

from __future__ import annotations

import json
import re
from typing import Any

from ..trace_schema import SkillAction

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
GROUNDING_RE = re.compile(r"<grounding>\s*(.*?)\s*</grounding>", re.DOTALL | re.IGNORECASE)
ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)


def strip_image_marker(text: str) -> str:
    return (text or "").replace("<image>", "").strip()


def extract_first_question(conversations: list[dict[str, Any]]) -> str:
    for msg in conversations:
        if msg.get("from") in {"human", "user"}:
            value = str(msg.get("value", ""))
            if "<image>" in value:
                return strip_image_marker(value)
    for msg in conversations:
        if msg.get("from") in {"human", "user"}:
            return strip_image_marker(str(msg.get("value", "")))
    return ""


def extract_final_answer(conversations: list[dict[str, Any]]) -> str:
    for msg in reversed(conversations):
        value = str(msg.get("value", ""))
        match = ANSWER_RE.search(value)
        if match:
            return match.group(1).strip()
    return ""


def _loads_jsonish(payload: str) -> Any:
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def parse_actions(conversations: list[dict[str, Any]]) -> list[SkillAction]:
    actions: list[SkillAction] = []
    for idx, msg in enumerate(conversations):
        role = str(msg.get("from") or msg.get("role") or "")
        value = str(msg.get("value") or msg.get("content") or "")

        for match in TOOL_CALL_RE.finditer(value):
            raw = match.group(1).strip()
            obj = _loads_jsonish(raw)
            name = ""
            args: dict[str, Any] = {}
            if isinstance(obj, dict):
                name = str(obj.get("name") or obj.get("tool_name") or "")
                raw_args = obj.get("arguments", {})
                args = raw_args if isinstance(raw_args, dict) else {}
            code = str(args.get("code") or "")
            description = str(args.get("description") or "")
            actions.append(
                SkillAction(
                    turn_index=idx,
                    role=role,
                    kind="tool_call",
                    raw_text=raw,
                    name=name,
                    arguments=args,
                    code=code,
                    description=description,
                    source_image=str(args.get("image_index", "")),
                )
            )

        for match in GROUNDING_RE.finditer(value):
            raw = match.group(1).strip()
            obj = _loads_jsonish(raw)
            args = obj if isinstance(obj, dict) else {}
            bbox = args.get("bbox_2d") if isinstance(args.get("bbox_2d"), list) else []
            actions.append(
                SkillAction(
                    turn_index=idx,
                    role=role,
                    kind="grounding",
                    raw_text=raw,
                    arguments=args,
                    bbox=bbox,
                    source_image=str(args.get("source", "")),
                )
            )

        if "Error:" in value or "Code validation failed" in value:
            actions.append(SkillAction(turn_index=idx, role=role, kind="error", raw_text=value[:1000]))
        elif role in {"human", "user"} and "processed image" in value.lower():
            actions.append(SkillAction(turn_index=idx, role=role, kind="observation", raw_text=value[:1000]))

    return actions
