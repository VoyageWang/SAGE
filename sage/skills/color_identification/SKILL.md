---
name: color_identification
description: |
  Identify the color of a specific object or region. For obvious colors visible
  in the full image, answer directly. Only crop when the object is small or
  the color is ambiguous.
version: 1.3.0
domain_tags: [color, colour, hue, shade, identify_color]
tools: [code_interpreter]
inputs:
  - image: "PIL.Image - the source image"
  - target: "str - what object's color to identify"
outputs:
  - color: "str - the identified color name"
  - confidence: "str - high/medium/low"
triggers:
  - "what color is"
  - "what colour is"
  - "color of the"
  - "colour of the"
  - "what shade"
  - "is it red"
  - "is it blue"
  - "identify the color"
  - "what hue"
---

# Color Identification (v1.3)

## When to Use
- **Task patterns**: "What color is X?", "Is the Y red or blue?", color comparison questions
- **Visual signals**: Objects whose color is the answer

## DECIDE FIRST: Do You Need Code?
Before writing code, evaluate the image:

- **Object is large and color is obvious** → Answer directly, no code needed
- **Object is small or distant** → Crop and enlarge to see the color clearly
- **Color is ambiguous** (dark blue vs black, pink vs red) → Crop and use HSV analysis
- **Multiple similar objects with different colors** → Crop the specific one to distinguish
- **Target object is tiny or easy to miss** (bike, surveillance camera, flag, helmet, can, glove, label number) → locate it first with crop/grid search, then identify color. Do not answer "not visible" from the full image alone.

**Direct answer pattern** (no code, only when the target is clearly visible):
```
<answer>final: FOUND | answer: blue | evidence: the target object is clearly visible and appears blue</answer>
```
- Do NOT include option letters unless the delegated subtask explicitly asks you to map to the original options.

## When to Use Code
Only use code when:
- The object is small and hard to see
- The color is ambiguous (dark blue vs black, pink vs red, gray vs white)
- You need pixel-level analysis to distinguish similar colors

## Code Strategy (when needed)
1. Crop the target object with generous margin (0.2)
2. Look at the enlarged crop — what color do you see?
3. Only use HSV analysis if your visual judgment is uncertain

## REQUIRED WORKFLOW
1. Confirm the target object is located. If not obvious, search first; do not identify color from a guessed region.
2. If the target is small/distant/partially occluded or options are close, call code_interpreter to crop it.
3. Judge color visually from the crop; use `crop_and_analyze_color` only as supporting evidence.
4. Match the final answer to the original option text when options are provided.

**Stopping conditions**:
- Target crop or clear full-image view shows the object color → return `final: FOUND` with the color and a visual cue.
- Target not found after required search → return `final: NOT_FOUND | answer: not found | evidence: searched <where>`; do not answer from background color.

## Locate Before Color
- If the object location is not obvious, first use a broad crop or grid scan to find it.
- For surveillance cameras, search building corners, poles, lamp posts, eaves, and wall-mounted fixtures.
- For bicycles, search paths, railings, racks, sidewalks, riverbanks, and building entrances.
- For flags, search poles, rooftops, building facades, boats, and skyline edges.
- If the object is not found after one crop, change region substantially; do not repeat the same crop.

## Tool Templates

- **Crop and analyze color**:
  ```python
  from components.color_analyzer import crop_and_analyze_color
  # bbox is (x1, y1, x2, y2) in 0-1000 coords — use `image`, not a crop
  color_name, confidence = crop_and_analyze_color(image, (x1, y1, x2, y2), margin=0.2)
  print(f"Dominant color: {color_name} (confidence: {confidence})")
  ```

## Decision Rules
- **Trust your eyes first.** Visual judgment > HSV analysis
- If HSV disagrees with your eyes, trust your eyes — HSV is confused by lighting/shadows
- Match your answer to the provided options (e.g., "red" not "crimson")
- Use generous crop margin (0.2-0.3) to capture the full object
- If evidence is weak, return `final: UNCERTAIN` with the best visible color or unknown; do not mark FOUND from a guessed region.

## Watch Out For
- `crop_and_analyze_color` returns `(str, str)`, not an image
- Lighting affects perceived color — shadows make colors darker
- Direct full-image answers are safe only when the target object is large and unambiguous.
- Do not trust dominant background color if the crop contains much more background than target object.
