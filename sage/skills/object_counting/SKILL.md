---
name: object_counting
description: |
  Count instances of a specific object type. For small numbers (1-5), answer
  directly from the full image. Only use grid scanning for dense or crowded scenes.
version: 1.3.0
domain_tags: [count, counting, number, how_many, total, quantity]
tools: [code_interpreter]
inputs:
  - image: "PIL.Image - the source image"
  - target: "str - what to count"
outputs:
  - count: "int - the number of objects found"
  - confidence: "str - high/medium/low"
triggers:
  - "how many"
  - "count the"
  - "number of"
  - "total number"
  - "how much"
---

# Object Counting (v1.3)

## When to Use
- **Task patterns**: "How many X are there?", "Count the Y", "Total number of Z"
- **Visual signals**: Multiple instances of the same object type

## DECIDE FIRST: Do You Need Code?
Before writing code, evaluate the image:

- **Objects are large and clearly countable** → Answer directly, no code needed
- **Objects are small, overlapping, or >5** → Crop or grid_scan to count accurately
- **Objects are in one specific area** → Crop that area to zoom in and count
- **Objects are spread across the whole image** → Grid scan for systematic counting
- **Answer options differ by one** (e.g., 3 vs 4) → verify with crop/grid scan before final answer.

**Direct answer pattern** (no code, only when all instances are clearly visible):
```
<answer>final: FOUND | answer: 3 | evidence: three target objects are clearly visible in the relevant area</answer>
```
- Do NOT include option letters unless the delegated subtask explicitly asks you to map to the original options.

## When to Use Code
Only use code when:
- Objects are very small and hard to see in the full image
- There are many objects (>5) that are easy to lose track of
- Objects overlap or are partially hidden

## Code Strategy (when needed)
- **Focused crop** (preferred): Crop the specific area where objects are clustered
- **Grid scan** (dense scenes only): Split image into tiles for systematic counting
- For small animals/people/items, make a candidate list with locations before answering.

## REQUIRED WORKFLOW
1. Determine whether the full relevant area is visible.
2. If objects are small, overlapping, partially hidden, or options differ by one, use crop/grid scan before answering.
3. Build a candidate list with approximate locations; mark candidates if possible.
4. Deduplicate candidates across overlapping tiles before final count.

**Stopping conditions**:
- Candidate list is complete and verified → return `final: FOUND` with the count and a concise location/candidate-list cue.
- Disputed count remains (e.g., 3 vs 4) → inspect the disputed region once more; if still unresolved, return `final: UNCERTAIN` rather than a verified count.

## Tool Templates

- **Focused crop** (when objects are in one area):
  ```python
  from components.grid_scan import crop_region
  from components.counting_utils import mark_positions, summarize_candidates
  # Crop the area where objects are clustered
  zoomed = crop_region(image, cx=500, cy=600, size=400)
  # After visual counting, mark candidate centers in 0-1000 coords:
  candidates = [(420, 610), (500, 620), (570, 640)]
  mark_positions(image, candidates)
  summarize_candidates(candidates)
  ```

- **Grid scan** (only for dense/crowded scenes with >5 objects):
  ```python
  from components.grid_scan import grid_scan
  import matplotlib.pyplot as plt
  tiles = grid_scan(image, grid_size=3, overlap=0.1)
  # Count objects in each tile, then sum (subtract overlaps)
  ```

## Decision Rules
- 1-5 objects visible and unambiguous → direct `final: FOUND` is allowed with a candidate-list cue
- 5-10 objects → focused crop on the area
- >10 objects or very small → grid_scan
- Count systematically: left-to-right, top-to-bottom
- For partially occluded objects, include them if the object identity is clear.
- If you are unsure between two counts, inspect the disputed region before answering.

## Watch Out For
- **Don't over-count**: cropping can make you count the same object twice
- **Don't under-count**: make sure you've seen the entire relevant area
- Objects partially hidden still count (unless question says "fully visible")
- `grid_scan()` returns PIL Images, not numbers. You count visually.
- If uncertain, return `final: UNCERTAIN` with the best count and the visual evidence from a crop or grid scan; do not mark FOUND unless the candidate list is verified.
