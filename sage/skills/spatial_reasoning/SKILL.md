---
name: spatial_reasoning
description: |
  Determine spatial relationships between objects. Direct answers are allowed
  only when both targets and the requested relation are clearly visible; crop or
  annotate when targets are small, close, distant, or ambiguous.
version: 2.4.0
domain_tags: [spatial, position, left, right, above, below, near, far, depth, direction, relative_position]
tools: [code_interpreter]
inputs:
  - image: "PIL.Image - the scene image"
  - query: "str - spatial relationship question"
outputs:
  - relationship: "str - the spatial relationship answer"
  - confidence: "str - high/medium/low"
triggers:
  - "to the left of"
  - "to the right of"
  - "closer to"
  - "farther from"
  - "next to"
  - "spatial relationship"
  - "which is nearer"
  - "relative position"
  - "which side"
  - "direction of"
  - "position relative to"
---

# Spatial Reasoning (v2.4)

## When to Use
- **Task patterns**: Questions about relative positions, distances, depth ordering, directional relationships
- **Visual signals**: Multiple objects in a scene, perspective views, depth cues

## DECIDE FIRST: Do You Need Code?
Before writing code, evaluate the image:

- **Pure left/right/above/below and both objects are large and clearly visible** → Direct answer is allowed, but still name both targets and the visual anchor in evidence
- **Any original option includes in front / behind / near / far / depth** → ALWAYS evaluate depth as well as left/right. Do NOT answer using only horizontal position.
- **Objects are small, distant, or hard to distinguish** → Crop to verify positions
- **Need to read text/numbers to determine positions** → Crop and zoom to read
- **Objects are close together and relationship is ambiguous** → Crop the region containing both
- **If original options include multiple relationship types** (left/right/front/behind/above/below), compare against every option before answering.

**Direct answer pattern** (no code, only when both targets are clearly visible):
```
<answer>final: FOUND | answer: to the right | evidence: target A is visible to the right of target B in the image frame</answer>
```
- Do NOT include option letters unless the delegated subtask explicitly asks you to map to the original options.

## When to Use Code
Only use code when:
- Objects are very small and hard to locate precisely
- Objects look similar and you need to crop to distinguish them
- The image is very cluttered and positions are ambiguous

## Code Strategy (when needed)
1. Prefer public components for standard crops/comparisons; write short custom code only when the component API cannot cover the case.
2. Crop a region containing BOTH objects (not each separately), usually with `crop_relation_region`.
3. Look at the crop to determine the relationship visually.
4. If original options include front/behind, use lower-in-image/apparent-size/occlusion cues and `estimate_relative_depth`; do not rely on x-center alone.
5. Only use coordinate comparison as a last resort for pure left/right or above/below questions.

## REQUIRED WORKFLOW
1. Read the original question/options from Context and list the candidate relation types mentally: left/right, above/below, front/behind, near/far.
2. If only one relation dimension is present and both objects are large/clear, direct answer is allowed only with both target names and visual anchors in evidence.
3. If multiple relation dimensions are present, or either object is small/ambiguous, call code_interpreter with `crop_relation_region` to crop both objects together or annotate both approximate bboxes/centers.
4. Compare against every candidate relation option before final answer.

**Stopping conditions**:
- Both objects visible together and one option matches the observed relation → return `final: FOUND` with both targets, the relation, and visual anchors such as shared crop, approximate boxes/centers, or landmarks.
- One object missing or relation ambiguous → use another crop/scale; if still unresolved, return `final: UNCERTAIN` rather than a verified relation. Do not answer horizontal relation as a substitute for depth.

## Tool Templates

Prefer a short public component call. Copy and adapt one of these textual tool calls instead of writing a long custom script.

- **Canonical one-line relation crop** (preferred when code is needed):
  `<tool_call>{"name":"code_interpreter","arguments":{"code":"from components.coordinate_compare import crop_relation_region; crop_relation_region(image, region_bbox=(100, 100, 900, 900), title='both targets')"}}</tool_call>`

- **Crop both objects together** (preferred when code is needed):
  ```python
  from components.coordinate_compare import crop_relation_region
  # Use a broad region that contains both targets. Coordinates are 0-1000.
  crop_relation_region(image, region_bbox=(200, 300, 800, 700), title="both targets")
  # Now look at the displayed crop and determine the relationship visually.
  ```

- **Crop with known target boxes** (when you have approximate boxes):
  ```python
  from components.coordinate_compare import crop_relation_region
  crop_relation_region(
      image,
      bbox_a=(200, 300, 400, 500),
      bbox_b=(600, 500, 800, 700),
      label_a="person",
      label_b="recycle bin",
  )
  # The helper crops the union region, annotates both boxes, and preserves spatial context.
  ```

- **Coordinate comparison** (only if visual judgment is ambiguous):
  ```python
  from components.coordinate_compare import compare_positions
  # result is a DICT: {'horizontal': '...', 'vertical': '...', 'depth': '...', 'summary': '...'}
  result = compare_positions(image, bbox_a=(200,300,400,500), bbox_b=(600,500,800,700),
                             label_a="person", label_b="recycle bin",
                             candidate_relations=["in front of", "behind", "to the left of", "to the right of"])
  print(result['summary'])
  print(result.get('best_relation'))
  ```

- **Depth comparison** (for "in front of", "behind", "closer to camera"):
  ```python
  from components.depth_analysis import estimate_relative_depth
  result = estimate_relative_depth(image, bbox_a=(200,300,400,500), bbox_b=(600,500,800,700),
                                    label_a="person", label_b="bin")
  print(result['closer'])
  print(result['reasoning'])
  ```

## Decision Rules

| Relationship | Method | Criterion |
|:---|:---|:---|
| Left / Right | Compare x-center | Lower x = left (viewer's perspective) |
| Above / Below | Compare y-center | Lower y = above (y-axis points DOWN) |
| In front / Behind | Depth heuristics | Lower in frame + larger = closer to camera; use `estimate_relative_depth` for ambiguous cases |
| Near / Far | Visual size + y-position | Larger = nearer; lower in frame = nearer |

## Option Alignment
- If the original question provides options, return the observed relation text that matches an option; include option letters only when the delegated subtask explicitly asks for them.
- Do not answer "left" when "in front" is one of the options unless depth was checked and rejected.
- When a person overlaps or stands closer to the camera than an object, prefer "in front of" over "left/right" if that is the question's option.

## Watch Out For
- Left/right is from the VIEWER's perspective, not the object's
- "In front of" means closer to the camera, NOT "to the left of"
- For depth/distance questions, use `estimate_relative_depth` or check the `depth` field from `compare_positions`
- y-axis points DOWN: smaller y = higher in image = "above"
- Direct full-image answers are only safe when both objects are large and the original options contain a single relation dimension.
- If you crop each object separately, you lose the spatial context between them
