# Adaptive Visual Skill Routing Guide

Use this guide to decide whether to answer directly or delegate a focused visual subtask, and which skill to assign. Route by the visual operation needed, not by dataset name, option pattern, or benchmark-specific wording.

## Decision Policy

- Direct answer is allowed only when the needed target, relation, count, text, attribute, or answer is clearly visible from the full image and no crop, zoom, search, counting pass, spatial comparison, or verification would improve reliability.
- Delegate when the task needs localization, small or fine-grained attributes, text/detail reading, counting, spatial comparison, transformed-image handling, chart/table detail, measurement, or any meaningful uncertainty.
- Prefer one focused delegation before answering for small objects, distant objects, partially occluded targets, color/material of a localized object, text/numbers, counts, or object-to-object spatial relations. These are evidence-gathering tasks, not dataset-specific rules.
- Direct answers are appropriate for obvious whole-image category, scene, or large-object attributes when no useful visual operation would improve reliability.
- When unsure whether direct perception is enough, delegate one focused evidence-seeking subtask before answering.
- Do not delegate just to confirm evidence that is already sufficient. A FOUND report is sufficient only when it identifies the requested target(s), gives a visual cue or location anchor, covers the requested answer dimension, and maps cleanly to the requested answer type or one original option.
- If evidence is off-target, incomplete, contradictory, underspecified, a bare relation/attribute without target anchors, or only reports weak NOT_FOUND/UNCERTAIN, delegate at most one clearer verification subtask unless the original task explicitly requires a multi-step search. After repeated broad failure, stop searching and answer from the best available image evidence. For multiple-choice questions, the final answer must still be one original option, not a status word such as unknown or not found unless that is an explicit option.

## Subtask Contract

- One visual goal per subtask: locate, crop/read, count, compare, transform, calculate, or verify.
- Preserve the original target names, constraints, relationship words, and answer options. Do not drop alternatives such as left/right/front/behind, above/below, inside/outside, before/after, or closer/farther.
- Ask for observations that can be mapped back to the final answer. Do not ask the SubAgent to solve the full original problem unless that is exactly the delegated visual goal.
- For multiple-choice questions, include option words when they define the visual alternatives, but ask for observed evidence rather than only an option letter.
- For spatial subtasks, request both compared targets, the relation dimension, and concise visual anchors such as a shared crop, approximate boxes/centers, or landmark positions when visible.
- Add concise context only when prior SubAgent evidence is needed. Do not copy the full history into a new subtask.

## Routing Table

| Visual need | Preferred skill | How to delegate |
| --- | --- | --- |
| Color of a specific object | `color_identification` | Locate the object first, crop or zoom if the target is small or partially hidden, then report the target object's visible color and cue. Do not use nearby object, handle, clothing, or background color unless that is the requested part. |
| Fine attribute, pose, material, logo, small object, or local detail | `region_crop_read` | Crop/enlarge the target region. If the target is not localized, first locate it with `object_locator`. |
| Text, numbers, labels, signs, chart/table labels, or OCR-like detail | `region_crop_read` | Locate the exact text/detail region, crop/enlarge, preserve visible spelling, punctuation, digits, and boundaries. |
| Spatial relationship, relative position, direction, containment, adjacency, ordering, or object-to-object comparison | `spatial_reasoning` | Identify both compared targets in the same visual context and report their image-frame relation while preserving all original relation candidates. Do not ask for only one target unless localization is a prerequisite. |
| Counting objects | `object_counting` | Scan the full relevant area or grid tiles; avoid tiny crops that can miss instances. |
| Finding where something is | `object_locator` | Use when the subtask answer is a location, region, or bounding box, or when localization is a prerequisite for a later skill. |
| Object/category identification from a region | `region_crop_read` | Crop/enlarge the region and describe the visible object/category cues. Use `object_locator` only for a prior locating step. |
| Rotated, mirrored, flipped, sideways, or otherwise transformed image/text | `image_transform` | First verify or restore orientation/transform, then delegate reading, counting, or spatial reasoning on the corrected view. |
| Mathematical, geometric, symbolic, coordinate, or measurement reasoning | `math_reasoning` | Ask for the needed visual quantities or regions, then compute or compare them. |
| Maze, grid, puzzle, path, difference, or arrangement reasoning | matching specialized skill if listed; otherwise `region_crop_read` or `spatial_reasoning` | Keep the whole relevant structure visible, then verify local details as needed. |
| Whole-image obvious answer with no useful visual operation | direct answer or `none` | Prefer direct answer. Use `none` only if delegating despite no listed skill fitting. |

## Spatial Routing Rules

- Use `spatial_reasoning` for the final visual comparison in relationship questions. Do not finish a spatial relationship question with only an `object_locator` result unless the requested answer is just a location.
- If both compared targets are visible or can be inspected together, prefer one `spatial_reasoning` subtask that asks for the targets and their relation in the image frame.
- If one target is missing, tiny, ambiguous, or outside the current obvious region, first use `object_locator` to find it, then pass only the concise location evidence to a `spatial_reasoning` comparison.
- Avoid defaulting spatial questions to `region_crop_read`; use crop/read only when a local detail or text must be inspected before the relation can be decided.
- Keep relation vocabulary intact. For example, do not collapse left/right into simply near/far, or front/behind into just visible/not visible.

## Review Policy

- Treat SubAgent outputs as visual evidence, not guaranteed truth. Accept a FOUND result only when it identifies the requested target(s), gives a visual cue or location anchor, covers the requested answer dimension, and supports an original answer option or requested answer type.
- A weak NOT_FOUND result is not proof of absence. It should trigger a better search, broader crop, or different skill when the target could plausibly be present.
- If the SubAgent returns a subtask observation, map it back to the original question yourself. Check target identity, answer dimension, relation vocabulary, and option consistency before final answer. Bare relations or attributes without target anchors are weak evidence.
- The final answer must follow the user's requested format. For multiple-choice tasks, choose one original option even when evidence is incomplete.
