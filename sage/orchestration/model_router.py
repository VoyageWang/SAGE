"""Configurable SubAgent model routing.

The orchestrator may expose model aliases (for example fast_4b/strong_9b) to the
LLM while the runtime maps each alias to a concrete model name and endpoint pool.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, asdict
from typing import Any, Optional


@dataclass(frozen=True)
class SubAgentModelCandidate:
    name: str
    model: str
    endpoints: tuple[str, ...]
    cost: float = 1.0
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["endpoints"] = list(self.endpoints)
        return data


@dataclass(frozen=True)
class ResolvedSubAgentModel:
    requested_name: str
    model: str
    endpoint: str
    cost: float
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SubAgentModelRouter:
    """Resolve model aliases to concrete model names and endpoint pools."""

    def __init__(self, candidates: list[SubAgentModelCandidate], default_name: Optional[str] = None):
        self.candidates = {c.name: c for c in candidates}
        self.order = [c.name for c in candidates]
        self.default_name = default_name or (self.order[0] if self.order else None)
        if self.default_name and self.default_name not in self.candidates:
            raise ValueError(f"Default subagent model '{self.default_name}' is not in candidates")
        self._counters = {name: 0 for name in self.order}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.candidates)

    @property
    def requires_choice(self) -> bool:
        return len(self.candidates) > 1

    def names(self) -> list[str]:
        return list(self.order)

    def to_config(self) -> list[dict[str, Any]]:
        return [self.candidates[name].to_dict() for name in self.order]

    def prompt_section(self) -> str:
        if not self.enabled:
            return ""
        lines = [
            "# SUBAGENT MODEL ROUTING",
            "When delegating with delegate_agent, put `model` inside `arguments`.",
            "Use the cheapest model that is likely sufficient; use the stronger model for cluttered, spatial, multi-step, or critical verification tasks.",
            "Available SubAgent models:",
        ]
        for name in self.order:
            c = self.candidates[name]
            desc = f" - {c.description}" if c.description else ""
            lines.append(f"- {c.name}: cost={c.cost:g}, served_model={c.model}{desc}")
        example_name = self.default_name or self.order[0]
        lines.extend([
            "Example:",
            f'<tool_call>{{"call_id":"call_001","tool_name":"delegate_agent","arguments":{{"instruction":"...","skill":"region_crop_read","model":"{example_name}"}}}}</tool_call>',
        ])
        return "\n".join(lines)

    def resolve(self, requested_name: Optional[str]) -> tuple[Optional[ResolvedSubAgentModel], Optional[str]]:
        name = (requested_name or "").strip()
        if not self.enabled:
            return None, None
        if not name:
            if not self.requires_choice and self.default_name:
                name = self.default_name
            else:
                return None, f"Missing arguments.model. Must be one of: {', '.join(self.order)}"
        if name not in self.candidates:
            return None, f"Invalid arguments.model '{name}'. Must be one of: {', '.join(self.order)}"
        candidate = self.candidates[name]
        if not candidate.endpoints:
            return None, f"SubAgent model '{name}' has no endpoint configured"
        with self._lock:
            idx = self._counters[name]
            self._counters[name] = idx + 1
        endpoint = candidate.endpoints[idx % len(candidate.endpoints)]
        return ResolvedSubAgentModel(
            requested_name=name,
            model=candidate.model,
            endpoint=endpoint,
            cost=candidate.cost,
            description=candidate.description,
        ), None


def _parse_json_candidates(raw: str) -> list[SubAgentModelCandidate]:
    data = json.loads(raw)
    if isinstance(data, dict):
        data = data.get("models") or data.get("candidates") or data.get("subagent_models") or []
    if not isinstance(data, list):
        raise ValueError("subagent model candidates JSON must be a list or an object containing a models/candidates list")
    candidates = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("each subagent model candidate must be an object")
        name = str(item.get("name") or item.get("alias") or "").strip()
        model = str(item.get("model") or "").strip()
        endpoints = item.get("endpoints", item.get("endpoint", []))
        if isinstance(endpoints, str):
            endpoints = [e.strip() for e in endpoints.split(",") if e.strip()]
        endpoints = tuple(str(e).strip() for e in endpoints if str(e).strip())
        cost = float(item.get("cost", 1.0))
        description = str(item.get("description") or item.get("desc") or "").strip()
        if not name or not model or not endpoints:
            raise ValueError(f"invalid subagent model candidate: {item}")
        candidates.append(SubAgentModelCandidate(name, model, endpoints, cost, description))
    return candidates


def _parse_compact_candidates(raw: str) -> list[SubAgentModelCandidate]:
    """Parse alias=model@endpoint1,endpoint2#cost#description;..."""
    candidates = []
    for chunk in raw.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        main, *rest = chunk.split("#", 2)
        cost = float(rest[0]) if rest and rest[0].strip() else 1.0
        description = rest[1].strip() if len(rest) > 1 else ""
        if "=" not in main or "@" not in main:
            raise ValueError("compact candidate format must be alias=model@endpoint1,endpoint2#cost#description")
        alias, target = main.split("=", 1)
        model, endpoints = target.split("@", 1)
        endpoints_tuple = tuple(e.strip() for e in endpoints.split(",") if e.strip())
        candidates.append(SubAgentModelCandidate(alias.strip(), model.strip(), endpoints_tuple, cost, description))
    return candidates


def parse_subagent_model_candidates(value: Optional[str]) -> list[SubAgentModelCandidate]:
    if not value:
        return []
    raw = value.strip()
    if not raw:
        return []
    if raw.startswith("@"):
        raw = open(raw[1:], "r", encoding="utf-8").read().strip()
    elif os.path.exists(raw):
        raw = open(raw, "r", encoding="utf-8").read().strip()
    if raw.startswith("[") or raw.startswith("{"):
        return _parse_json_candidates(raw)
    return _parse_compact_candidates(raw)


def build_default_router(
    candidates_value: Optional[str],
    default_model: str,
    default_endpoint: str,
    default_endpoints: Optional[list[str]] = None,
    default_name: Optional[str] = None,
) -> Optional[SubAgentModelRouter]:
    candidates = parse_subagent_model_candidates(candidates_value)
    if not candidates:
        return None
    return SubAgentModelRouter(candidates, default_name=default_name)
