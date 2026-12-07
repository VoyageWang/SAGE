"""Mine reusable operation patterns from normalized skill traces."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
import re
from typing import Iterable

from .operations import infer_operation
from .trace_schema import SkillTrace


@dataclass
class OperationStats:
    name: str
    count: int = 0
    datasets: Counter = field(default_factory=Counter)
    sources: Counter = field(default_factory=Counter)
    actions: Counter = field(default_factory=Counter)
    code_ops: Counter = field(default_factory=Counter)
    examples: list[dict] = field(default_factory=list)

    def to_json(self) -> dict:
        data = asdict(self)
        data["datasets"] = dict(self.datasets)
        data["sources"] = dict(self.sources)
        data["actions"] = dict(self.actions)
        data["code_ops"] = dict(self.code_ops)
        return data


_CODE_PATTERNS = {
    "crop": re.compile(r"\.crop\(|crop\(|bbox|bounding box|zoom", re.I),
    "rotate": re.compile(r"rotate\(|ROTATE_|rotate_", re.I),
    "flip": re.compile(r"flip\(|ImageOps\.flip|FLIP_|transpose\(", re.I),
    "resize": re.compile(r"resize\(|thumbnail\(", re.I),
    "enhance": re.compile(r"ImageEnhance|brightness|contrast|sharpness", re.I),
    "draw": re.compile(r"draw\.|rectangle\(|line\(|annotat", re.I),
    "compute": re.compile(r"sum\(|mean\(|argmax|sort\(|for .* in |numpy|np\.", re.I),
}


def _code_ops(code: str) -> list[str]:
    return [name for name, pattern in _CODE_PATTERNS.items() if pattern.search(code or "")]


def infer_operation_from_trace(trace: SkillTrace) -> str:
    """Infer the dominant reusable operation from question and trajectory actions."""

    question_text = " ".join([trace.question, " ".join(a.description for a in trace.actions)]).lower()
    metadata_text = str(trace.metadata).lower()
    text = " ".join([question_text, metadata_text])
    code = "\n".join(action.code for action in trace.actions)
    code_ops = set(_code_ops(code))

    question_only = trace.question.lower()
    question_core = re.split(r"\b[a-d][\.)]\s+", question_only, maxsplit=1)[0]
    explicit_transform = re.search(r"\b(rotated|rotation|upside[- ]?down|sideways|mirrored|flipped|orientation|upright)\b", question_core)
    region_pattern = r"\b(bounding box|bbox|transcribe|paragraph|line beginning|word located|longest word|what is written|read the text|text|ocr|phrase|serial number|license plate|label|sign|what does .*say|what is the number|numbers? on|number in front of|numbers? to the (left|right)|word .*above|word .*below|word to the (left|right)|english|abbreviation|letters?|digits?|price|cost)\b"
    chart_pattern = r"\b(chart|graph|axis|x-axis|y-axis|bar chart|line chart|panel [a-z0-9]|figure [a-z0-9]|slope|trend|plot|legend|frequency|spectrum|equation|formula|matrix|diagram|contours|density of data points|according to the figure|energy difference|kev|calculate|compute|sum of|difference between maximum|value of .*bar|data table|rows? and columns?)\b"
    count_pattern = r"\b(how many|count|number of|total number|quantity)\b"
    color_pattern = r"\b(what colo[u]?r|colo[u]?r\s+(is|are|of)|what colo[u]?r\s+(is|are)\b|shade of|is (it|this|that|the target|the object) (red|blue|green|yellow|black|white|silver|brown|orange|purple|pink|gray|grey)|\b(red|blue|green|yellow|black|white|silver|brown|orange|purple|pink|gray|grey) or (red|blue|green|yellow|black|white|silver|brown|orange|purple|pink|gray|grey)\b)"
    spatial_pattern = r"(^is\s+.*\b(left of|right of|to the left of|to the right of|behind|above|below|in front of|next to|between)\b|\b(on which side|which side|closer|farther|nearer|relative position|left of|right of|to the left of|to the right of|next to|between)\b)"
    locate_pattern = r"\b(locate|find|where is|search for|position of|region containing|bbox|bounding box)\b"
    attribute_pattern = r"\b(material|kind|type|animal|object|character|logo|pose|action|state|wearing|facing|direction|heading|looking|bent|standing|walking|running|squatting|sitting|lying|striped|solid|made of)\b"
    if re.search(count_pattern, question_core):
        return "object_counting"
    if re.search(color_pattern, question_core):
        return "color_identification"
    if re.search(region_pattern, question_core):
        return "region_crop_read"
    if re.search(chart_pattern, question_core):
        return "math_reasoning"
    if explicit_transform or "transform" in trace.metadata:
        return "image_transform"
    if re.search(r"\b(maze|labyrinth|shortest path|path through|grid path|route through)\b", question_core):
        return "maze_solver"
    if "difference" in text and ("two image" in text or "spot" in text or "compare" in text):
        return "spot_difference"
    if "jigsaw" in text or "scrambled" in text or "arrangement" in text:
        return "visual_arrangement"
    attribute_priority_pattern = r"\b(facing|direction|heading|looking|bent|pose|standing|walking|running|squatting|sitting|lying)\b"
    if re.search(attribute_priority_pattern, question_core):
        return "attribute_identification"
    if re.search(spatial_pattern, question_core):
        return "spatial_reasoning"
    if re.search(locate_pattern, question_core):
        return "object_locator"
    if re.search(attribute_pattern, question_core):
        return "attribute_identification"
    fallback = infer_operation(question_core)
    if "grounding" in {a.kind for a in trace.actions} and fallback == "object_locator":
        return "object_locator"
    if "crop" in code_ops and fallback == "object_locator":
        return "object_locator"
    # The schema-level rules are intentionally broad. After the explicit
    # high-precision checks above, suppress common false positives from words
    # like "route", "table", color adjectives in target names, or "rotate"
    # inside answer-option text.
    if fallback in {"math_reasoning", "maze_solver", "image_transform", "color_identification", "spatial_reasoning"}:
        return "attribute_identification"
    return fallback


def mine_operation_stats(traces: Iterable[SkillTrace], max_examples_per_op: int = 5) -> dict[str, OperationStats]:
    stats: dict[str, OperationStats] = {}
    for trace in traces:
        op = infer_operation_from_trace(trace)
        item = stats.setdefault(op, OperationStats(name=op))
        item.count += 1
        item.datasets[trace.dataset] += 1
        item.sources[trace.source] += 1
        for action in trace.actions:
            item.actions[action.kind] += 1
            for op_name in _code_ops(action.code):
                item.code_ops[op_name] += 1
        if len(item.examples) < max_examples_per_op:
            item.examples.append(
                {
                    "trace_id": trace.trace_id,
                    "source": trace.source,
                    "question": trace.question[:500],
                    "answer": trace.answer[:200],
                    "actions": [a.kind for a in trace.actions[:8]],
                }
            )
    return stats


def summarize_traces(traces: Iterable[SkillTrace]) -> dict:
    traces = list(traces)
    stats = mine_operation_stats(traces)
    return {
        "num_traces": len(traces),
        "datasets": dict(Counter(t.dataset for t in traces)),
        "sources": dict(Counter(t.source for t in traces)),
        "operations": {name: item.to_json() for name, item in sorted(stats.items())},
    }
