---
name: image_transform
description: |
  Detect and reverse image transformations (rotation, flip, mirror) to restore
  original orientation before answering visual questions. Handles single and
  compound transforms with a try-and-verify loop.
version: 1.1.0
domain_tags: [rotation, flip, mirror, orientation, transform, recovery, rotated, inverted, upside, reversed, tilted, sideways]
tools: [code_interpreter]
inputs:
  - image: "PIL.Image - the potentially transformed image"
  - question: "str - the visual question to answer after recovery"
outputs:
  - restored_image: "PIL.Image - image in original orientation"
  - transform_type: "str - detected transformation type"
triggers:
  - "text is upside down"
  - "image appears rotated"
  - "image is rotated"
  - "restore the orientation"
  - "labels are mirrored"
  - "chart is flipped"
  - "text reads backwards"
  - "image orientation is wrong"
  - "flip the image"
  - "rotate the image"
  - "mirror the image"
  - "fix the orientation"
  - "image is inverted"
  - "image is tilted"
---

# Image Transform Recovery (v1.1)

## When to Use
- **Task patterns**: Questions about content in images where text/labels/charts appear rotated, flipped, or mirrored
- **Visual signals**: Upside-down text, mirrored labels, sideways layout, reversed numbers

## Strategy Overview
Detect the transformation type by analyzing text/label orientation, compare likely candidates when uncertain, apply the transform that makes text readable and non-mirrored, then verify before answering.

## Workflow
1. **Detect**: Examine text, numbers, or known visual patterns to identify the transformation type
2. **Classify**: Map to one of: `rotate_90`, `rotate_180`, `rotate_270`, `flip_horizontal`, `flip_vertical`, or a compound transform such as `rotate_180_flip_horizontal`, `rotate_90_flip_vertical`, etc.
3. **Restore**: Apply the inverse transformation using PIL
4. **Verify**: Check that text/labels now read correctly in the restored image
5. **Retry**: If text still looks reversed/mirrored after rotation, try flip or compound candidates before answering
6. **Answer**: Analyze the restored image and answer the question

## REQUIRED WORKFLOW
1. If orientation is visibly normal, skip transform and answer using the original image.
2. If orientation is uncertain, call code_interpreter to display multiple transform candidates, not just one guessed rotation.
3. Choose the candidate whose text is upright and not mirrored/backwards. If no candidate is clearly readable, try a tighter crop on likely text areas and compare candidates there.
4. Verify the transformed image visually before answering.
5. If the task needs a later crop/read/count on the restored view, keep using the restored image variable for those crops. Do NOT crop from the original `image` with the same bbox after rotating/flipping.

**Stopping conditions**:
- Restored image is readable/aligned and text is not mirrored → answer the original question.
- All candidate transforms still fail → answer from the clearest available image with uncertainty; do not return an empty answer.

## Tool Templates

- **Detect and restore** (see `components/detect_transform.py`):
  ```python
  from components.detect_transform import detect_transform_type
  transform = detect_transform_type(image)
  ```

- **Compare candidates** (preferred when text may be mirrored/flipped):
  ```python
  from components.apply_inverse import show_transform_candidates
  candidates = show_transform_candidates(image)
  # Inspect the displayed grid and choose the readable candidate:
  restored = candidates["flip_vertical"]  # example only; choose visually
  ```

- **Apply inverse** (see `components/apply_inverse.py`):
  ```python
  from components.apply_inverse import apply_inverse_transform
  restored = apply_inverse_transform(image, transform_type)
  ```

## Watch Out For
- Do not hard-code `rotate_180` unless the text is clearly just upside down. Mirrored/reversed text often needs a flip or rotate+flip.
- Compound transforms (e.g., rotate + flip) are common in scanned pages and reflected signs; compare candidates visually.
- Horizontal flip / mirror means left-right reversal; vertical flip means top-bottom reversal. If a 90/270-degree image still has backward text, compare the rotate+flip candidates instead of stopping at the upright-looking rotation.
- Some images have no transformation; if text reads normally, skip recovery
- `image.rotate()` uses counter-clockwise degrees in PIL
- Coordinates are image-specific: after `restored = image.rotate(180)` or any flip, re-estimate bboxes on `restored` before cropping. The same bbox on `image` refers to a different visual area.
