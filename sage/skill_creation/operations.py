"""Deterministic operation rules for visual skill induction.

These rules are intentionally simple and reproducible. They are not meant to be
a high-recall semantic router; they provide stable first-pass grouping before
human review or an LLM summarizer writes polished skill cards.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class OperationRule:
    name: str
    description: str
    domain_tags: list[str]
    triggers: list[str]
    patterns: list[str]
    workflow: list[str]
    stopping_conditions: list[str]
    not_for: list[str]

    def score(self, text: str) -> int:
        haystack = text.lower()
        total = 0
        for phrase in self.triggers:
            if phrase.lower() in haystack:
                total += 2
        for pattern in self.patterns:
            if re.search(pattern, haystack):
                total += 1
        return total


OPERATION_RULES: tuple[OperationRule, ...] = (
    OperationRule(
        name="color_identification",
        description="Identify the color or material-color attribute of a specific object or region.",
        domain_tags=["color", "colour", "hue", "shade", "material", "attribute"],
        triggers=["what color", "what colour", "color of", "colour of", "color is", "color are", "shade"],
        patterns=[r"\b(red|blue|green|yellow|black|white|silver|brown|orange|purple|pink|gray|grey)\b"],
        workflow=[
            "Locate the requested target; if it is small or distant, crop/zoom before judging color.",
            "Compare the observed target color against the original answer options when provided.",
            "Use pixel analysis only as supporting evidence for ambiguous colors.",
        ],
        stopping_conditions=[
            "The target is visually verified and its color matches one option or answer text.",
            "The target remains unfound after broad search or distinct candidate regions; return NOT_FOUND. If the target is visible but the color remains ambiguous, return UNCERTAIN with the searched region and ambiguity reason.",
        ],
        not_for=["Do not use as a generic object locator or spatial relation solver."],
    ),
    OperationRule(
        name="attribute_identification",
        description="Identify a visible non-count attribute of a specific target, such as material, object type, animal type, pose, action, state, or facing direction.",
        domain_tags=["attribute", "material", "type", "pose", "action", "state", "direction"],
        triggers=[
            "what material", "material of", "what kind", "what type", "what animal",
            "what object", "what is on", "what is wearing", "pose", "action",
            "standing", "walking", "running", "squatting", "sitting", "lying",
            "facing", "direction", "heading", "looking", "bent", "striped", "solid color", "made of",
        ],
        patterns=[
            r"\b(material|kind|type|animal|object|character|logo|pose|action|state|wearing|facing|direction|heading|looking|bent|standing|walking|running|squatting|sitting|lying|striped|solid)\b",
            r"\b(rubber|cotton|kevlar|leather|plastic|wood|steel|bamboo|metal|glass|paper)\b",
        ],
        workflow=[
            "Locate the exact target described by the question and preserve any answer options.",
            "Inspect the target's visible material, type, pose, action, or state; crop only if the target is small or ambiguous.",
            "Compare the observation against the original options and return the supported attribute, not a broad scene description.",
        ],
        stopping_conditions=[
            "The target is verified and one requested attribute option is supported by visual evidence.",
            "The target cannot be found or the attribute remains ambiguous after one revised focused check.",
        ],
        not_for=[
            "Do not use for final answers that are counts; use object_counting.",
            "Do not use for pure text/OCR reading; use region_crop_read.",
            "Do not use for color-only questions when color_identification is available.",
        ],
    ),
    OperationRule(
        name="region_crop_read",
        description="Crop and enlarge a region to read text, numbers, labels, signs, or fine visual details.",
        domain_tags=["ocr", "text", "number", "label", "sign", "detail", "crop", "zoom"],
        triggers=["read", "text", "sign", "label", "number", "written", "word", "license plate", "zoom"],
        patterns=[r"\b(letters?|digits?|paragraph|line|title|name|written|displayed)\b"],
        workflow=[
            "Inspect the full image first; if the requested detail is already visible, answer directly without code.",
            "Crop and enlarge a constrained target region only when text/detail is too small, distant, or ambiguous.",
            "Use at most two focused crop attempts before returning uncertainty or asking the orchestrator for a revised target region.",
        ],
        stopping_conditions=[
            "The requested text/detail is visible in the full image or enlarged crop.",
            "No reliable reading remains after one revised focused crop.",
        ],
        not_for=[
            "Do not invent OCR text from scene context.",
            "Do not use as a broad whole-image search loop for generic object attributes when no specific region is constrained.",
        ],
    ),
    OperationRule(
        name="spatial_reasoning",
        description="Determine spatial, depth, or relative-position relationships between objects.",
        domain_tags=["spatial", "left", "right", "above", "below", "front", "behind", "near", "far"],
        triggers=["left of", "right of", "in front of", "behind", "above", "below", "nearer", "farther", "relative position"],
        patterns=[r"\b(left|right|above|below|front|behind|near|far|closer|farther)\b"],
        workflow=[
            "Preserve all original relationship options and identify the requested objects.",
            "Crop or annotate both objects together when either object is small or the relation is ambiguous.",
            "Compare all candidate relation dimensions, including depth when front/behind or near/far appears.",
        ],
        stopping_conditions=[
            "Both objects are grounded and one original relationship option is supported.",
            "One object cannot be found or the relation is ambiguous after revised crops; return NOT_FOUND for missing targets or UNCERTAIN for ambiguous relations, with concise evidence.",
        ],
        not_for=["Do not replace relation solving with object_locator alone."],
    ),
    OperationRule(
        name="object_counting",
        description="Count instances of a target object while covering the full relevant area.",
        domain_tags=["count", "counting", "number", "quantity", "how_many"],
        triggers=["how many", "count", "number of", "total number", "quantity"],
        patterns=[r"\b(count|counts|many|number|total)\b"],
        workflow=[
            "Determine the full relevant area before counting.",
            "Use focused crops or grid scan for small, dense, or overlapping objects.",
            "Build and deduplicate a candidate list before finalizing close counts.",
        ],
        stopping_conditions=[
            "A complete candidate list supports the final count.",
            "The disputed region has been inspected once more for close answer options.",
        ],
        not_for=[
            "Do not count from a tiny crop unless the task region is explicitly local.",
            "Do not use for object color, material, action, location, or existence questions unless the final requested answer is a count.",
        ],
    ),
    OperationRule(
        name="math_reasoning",
        description="Read charts, graphs, tables, equations, or numeric visual evidence and compute the requested answer.",
        domain_tags=["math", "chart", "graph", "axis", "panel", "table", "number", "compute"],
        triggers=["calculate the value", "what is the result", "solve the equation", "compute the answer", "bar chart", "line chart", "graph", "axis", "panel", "figure", "slope", "rate of change", "legend", "data table", "frequency", "spectrum"],
        patterns=[r"\b(math|calculate|compute|solve|equation|formula|arithmetic|sum|chart|graph|axis|panel|figure|slope|trend|plot|legend|data table|frequency|spectrum)\b"],
        workflow=[
            "Locate the relevant chart, graph, table, equation, or numeric region.",
            "Read the needed values or trends from the visual evidence, cropping or grounding when needed.",
            "Compute or compare the requested quantity and match it to the original answer options.",
        ],
        stopping_conditions=[
            "The necessary values/trends are read and the computation or comparison is verified.",
            "The visual evidence remains unreadable after focused crop/grounding attempts.",
        ],
        not_for=["Do not use for pure object color, text OCR, or spatial relation questions unless numeric/chart evidence is central."],
    ),
    OperationRule(
        name="maze_solver",
        description="Solve maze or grid path-finding puzzles with start/end markers and route constraints.",
        domain_tags=["maze", "path", "grid", "route", "navigate"],
        triggers=["maze", "labyrinth", "path through", "shortest path", "grid path", "route through"],
        patterns=[r"\b(maze|labyrinth|shortest path|path through|grid path|route through)\b"],
        workflow=[
            "Identify start, end, walls, and walkable cells.",
            "Use image processing or grid reasoning to find a valid path.",
            "Convert the path to the requested answer format.",
        ],
        stopping_conditions=["A valid path reaches the goal.", "No path is found after threshold/grid adjustment."],
        not_for=["Do not use for general spatial relation questions without a maze/grid path."],
    ),
    OperationRule(
        name="spot_difference",
        description="Compare two images or panels and identify changed regions, counts, or descriptions.",
        domain_tags=["difference", "compare", "two_images", "changed"],
        triggers=["spot the difference", "find the differences", "differences between", "what changed", "compare the two images"],
        patterns=[r"\b(difference|differences|changed|compare images|spot)\b"],
        workflow=[
            "Separate the two images or panels if needed.",
            "Compute or visually inspect difference regions.",
            "Describe or count the verified differences.",
        ],
        stopping_conditions=["All salient differences are listed or counted.", "Difference map remains noisy after threshold adjustment."],
        not_for=["Do not use for ordinary single-image object comparison."],
    ),
    OperationRule(
        name="visual_arrangement",
        description="Reconstruct scrambled, tiled, jigsaw, or ordered visual arrangements.",
        domain_tags=["jigsaw", "scramble", "arrange", "tiles", "order"],
        triggers=["jigsaw", "scrambled", "arrange", "reconstruct", "numbered pieces", "tiles", "correct order"],
        patterns=[r"\b(jigsaw|scrambled|arrange|arrangement|reconstruct|tiles|pieces|order)\b"],
        workflow=[
            "Identify all pieces or tiles and their indices.",
            "Compare edge/content continuity or ordering constraints.",
            "Verify the reconstructed arrangement before answering.",
        ],
        stopping_conditions=["A complete arrangement uses each piece once and visually verifies.", "Ambiguous pieces remain after edge/content comparison."],
        not_for=["Do not use for normal object counting or spatial relation tasks."],
    ),
    OperationRule(
        name="image_transform",
        description="Recover rotated, mirrored, flipped, sideways, or upside-down image orientation before analysis.",
        domain_tags=["rotation", "flip", "mirror", "orientation", "upside_down", "sideways"],
        triggers=["rotated", "upside down", "mirrored", "flipped", "sideways", "backwards", "orientation"],
        patterns=[r"\b(rotate|rotated|mirror|mirrored|flip|flipped|sideways|upside|backwards)\b"],
        workflow=[
            "Compare plausible transform candidates instead of guessing one transform.",
            "Choose the candidate whose text/layout becomes readable and non-mirrored.",
            "Perform later reading/counting/reasoning on the restored view.",
        ],
        stopping_conditions=[
            "A restored view is visually verified.",
            "All candidates remain unclear; answer from the clearest view with uncertainty.",
        ],
        not_for=["Do not read mirrored or upside-down text directly when transform recovery is possible."],
    ),
    OperationRule(
        name="object_locator",
        description="Find where a target object is before a downstream read, color, count, or relation task.",
        domain_tags=["locate", "find", "search", "object", "where", "bbox"],
        triggers=["locate", "find", "where is", "search for", "position of", "region containing"],
        patterns=[r"\b(locate|find|where|search|position|bbox|bounding box)\b"],
        workflow=[
            "Estimate likely semantic regions or run a grid scan when the target is small or unknown.",
            "Verify candidate regions with crops before reporting a location.",
            "Pass the verified location to a task-specific skill if the question asks an attribute or relation.",
        ],
        stopping_conditions=[
            "The target is visually verified with an approximate bbox or region.",
            "The target remains unfound after full grid scan or distinct semantic candidate regions.",
        ],
        not_for=["Do not use as the final solver for color, text, count, or spatial-relation questions."],
    ),
)


def infer_operation(text: str) -> str:
    """Return the highest-scoring operation name for a question/instruction."""

    best_name = "region_crop_read"
    best_score = 0
    for rule in OPERATION_RULES:
        score = rule.score(text)
        if score > best_score:
            best_name = rule.name
            best_score = score
    return best_name


def get_operation_rule(name: str) -> OperationRule:
    for rule in OPERATION_RULES:
        if rule.name == name:
            return rule
    raise KeyError(name)
