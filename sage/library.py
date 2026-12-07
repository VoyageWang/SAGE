"""Load SAGE skills and select the prompt and Python components for each agent."""

import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from sage.components import component_reference


_STOP_WORDS = frozenset("""
    the a an is are was were be been being in on at to for of with by from and
    or not no it its this that these those image picture photo identify determine
    find locate what which how where does do did has have
""".split())
_WORD = re.compile(r"\b[a-z]+\b")


def _parse_frontmatter(content: str) -> tuple[dict, str]:
    if not content.startswith("---"):
        return {}, content
    sections = content.split("---", 2)
    if len(sections) != 3:
        return {}, content
    try:
        metadata = yaml.safe_load(sections[1]) or {}
    except yaml.YAMLError:
        metadata = {}
    return metadata, sections[2].strip()


@lru_cache(maxsize=2048)
def _trigger_words(phrase: str) -> frozenset[str]:
    return frozenset(_WORD.findall(phrase.lower())) - _STOP_WORDS


@lru_cache(maxsize=2048)
def _tag_words(tag: str) -> frozenset[str]:
    # Tags in authored cards use underscores for compound names.
    return frozenset(tag.lower().replace("_", " ").split()) - _STOP_WORDS


def _matches_trigger(trigger: str, question: set[str]) -> bool:
    words = _trigger_words(trigger)
    overlap = len(words & question)
    if len(words) == 1:
        return overlap == 1
    return overlap >= 2 and overlap / len(words) >= 0.6


class SkillPackage:
    """One SKILL.md card, its component source files and optional JSON examples."""

    def __init__(self, name: str, skill_dir: str):
        self.name = name
        self.dir = skill_dir
        root = Path(skill_dir)
        card = root / "SKILL.md"
        self.raw = card.read_text(encoding="utf-8") if card.exists() else ""
        self.metadata, self.body = _parse_frontmatter(self.raw)
        self.components = {
            path.name: path.read_text(encoding="utf-8")
            for path in sorted((root / "components").glob("*.py"))
        }
        self.examples = []
        for path in sorted((root / "examples").glob("*.json")):
            try:
                self.examples.append(json.loads(path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                continue

    @property
    def triggers(self) -> list[str]:
        return self.metadata.get("triggers", [])

    @property
    def domain_tags(self) -> list[str]:
        return self.metadata.get("domain_tags", [])

    @property
    def description(self) -> str:
        return self.metadata.get("description", "")

    @property
    def version(self) -> str:
        return self.metadata.get("version", "0.0.0")

    def match_score(self, question: set[str]) -> float:
        """Count each matching tag, plus a single three-point bonus for any trigger."""
        trigger_bonus = 3.0 if any(_matches_trigger(t, question) for t in self.triggers) else 0.0
        tags = (_tag_words(tag) for tag in self.domain_tags)
        return trigger_bonus + sum(1 for tag in tags if tag and tag <= question)

    def prompt_text(self) -> str:
        parts = [self.body]
        if self.components:
            parts.extend(["\n## Available Components", "Pre-installed modules you can import in your code:\n"])
        for filename, source in self.components.items():
            parts.extend(component_reference(filename, source))
        return "\n".join(parts)


class SkillGraph:
    """Optional one-hop propagation of the lexical routing scores."""

    def __init__(self, graph_path: str | Path | None = None):
        data = {}
        if graph_path and Path(graph_path).exists():
            data = json.loads(Path(graph_path).read_text(encoding="utf-8"))
        self.nodes = data.get("nodes", {})
        self.edges = data.get("edges", [])
        self.adjacency: dict[str, list[tuple[str, str, float]]] = {}
        for edge in self.edges:
            source, target = edge["source"], edge["target"]
            kind, weight = edge.get("type", "sem"), edge.get("weight", 0.5)
            self.adjacency.setdefault(source, []).append((target, kind, weight))
            if kind == "sem":
                self.adjacency.setdefault(target, []).append((source, kind, weight * 0.5))

    def get_related(self, skill_name: str, min_weight: float = 0.2) -> list[tuple[str, str, float]]:
        return [edge for edge in self.adjacency.get(skill_name, []) if edge[2] >= min_weight]

    def propagate_scores(self, base_scores: dict[str, float], decay: float = 0.3) -> dict[str, float]:
        scores = base_scores.copy()
        # Only directly matched cards cast votes. A second hop would change the ablation.
        for source, base in base_scores.items():
            for target, _, weight in self.adjacency.get(source, []):
                scores[target] = scores.get(target, 0) + base * weight * decay
        return scores


@dataclass
class SkillSelection:
    """What the agent reads in its prompt and what its Python kernel can import."""

    name: str | None = None
    content: str | None = None
    prompt_dirs: list[str] = field(default_factory=list)
    mount_dirs: list[str] = field(default_factory=list)


class SkillLoader:
    """A conference skill library shared by read-only evaluation workers."""

    def __init__(self, skill_library_path: str | None = None, enable_graph: bool = False):
        self.skill_library_path = skill_library_path
        self.enable_graph = enable_graph
        self.packages: dict[str, SkillPackage] = {}
        self.graph = None
        if skill_library_path and Path(skill_library_path).is_dir():
            root = Path(skill_library_path)
            if enable_graph:
                self.graph = SkillGraph(root / "skill_graph.json")
            # Stable discovery order also breaks ties between equal routing scores.
            for card in sorted(root.glob("*/SKILL.md")):
                name = card.parent.name
                self.packages[name] = SkillPackage(name, os.path.join(skill_library_path, name))

    @property
    def enabled(self) -> bool:
        return bool(self.packages)

    @property
    def skills(self) -> dict[str, str]:
        return {name: card.raw for name, card in self.packages.items()}

    def route(self, instruction: str, top_k: int = 2) -> list[tuple[str, float]]:
        words = set(_WORD.findall(instruction.lower())) - _STOP_WORDS
        scores = {}
        for name, card in self.packages.items():
            score = card.match_score(words)
            if score > 0:
                scores[name] = score
        if self.graph:
            scores = self.graph.propagate_scores(scores)
        return sorted(scores.items(), key=lambda item: -item[1])[:top_k]

    def hydrate(self, skill_name: str) -> str | None:
        card = self.packages.get(skill_name)
        return card.prompt_text() if card else None

    def get_component_dir(self, skill_name: str) -> str | None:
        card = self.packages.get(skill_name)
        if card:
            directory = os.path.join(card.dir, "components")
            if Path(directory).is_dir():
                return directory
        return None

    def select_for_question(self, question: str) -> SkillSelection:
        """A2 routes the original question and mounts only the selected card's helpers."""
        ranked = self.route(question, top_k=1)
        if not ranked or ranked[0][1] < 1.0:
            return SkillSelection()
        return self._selection(ranked[0][0])

    def select_for_delegation(self, task: dict) -> SkillSelection:
        """B2 follows the planner's explicit choice, including an explicit 'none'.

        The prompt describes that one card. All library components remain
        importable because a delegated program may compose helpers from several cards.
        """
        selection = self._selection(self.get_matched_skill_name(task))
        selection.mount_dirs = [
            directory for name in self.packages if (directory := self.get_component_dir(name))
        ]
        return selection

    def _selection(self, name: str | None) -> SkillSelection:
        if name is None:
            return SkillSelection()
        directory = self.get_component_dir(name)
        dirs = [directory] if directory else []
        return SkillSelection(name, self.hydrate(name), dirs, dirs.copy())

    def get_meta_skill(self) -> str:
        if self.skill_library_path:
            guide = Path(self.skill_library_path) / "META_SKILL.md"
            if guide.exists():
                return guide.read_text(encoding="utf-8").strip()
        return ""

    def get_catalog(self) -> str:
        lines = ["# Available Skills"]
        for name, card in self.packages.items():
            description = (card.description.strip() if card.description else name).replace("\n", " ")
            if len(description) > 160:
                description = description[:157].rstrip() + "..."
            entry = f"- `{name}`: {description}"
            tags = ", ".join(card.domain_tags[:5]) if card.domain_tags else ""
            lines.append(f"{entry} Tags: {tags}." if tags else entry)
        return "\n".join(lines)

    def get_matched_skill_name(self, subtask: dict) -> str | None:
        name = subtask.get("skill")
        if isinstance(name, str):
            name = name.strip()
            if name.lower() != "none" and name in self.packages:
                return name
        return None

    def get_skill_for_subtask(self, subtask: dict) -> str | None:
        name = self.get_matched_skill_name(subtask)
        return self.hydrate(name) if name is not None else None

    def get_skill(self, skill_name: str) -> str | None:
        card = self.packages.get(skill_name)
        return card.raw if card else None

    def match_skill(self, instruction: str) -> str | None:
        ranked = self.route(instruction, top_k=1)
        return ranked[0][0] if ranked else None
