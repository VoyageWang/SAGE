---
name: object_locator
description: |
  Find objects by visual description in high-resolution images using systematic
  cropping. Estimate location, crop to verify, refine if needed.
version: 1.2.0
domain_tags: [locate, find, search, object, position, where, region, area]
tools: [code_interpreter]
inputs:
  - image: "PIL.Image - the source image"
  - description: "str - what to find"
outputs:
  - bbox: "tuple - (x1, y1, x2, y2) in 0-1000 coords"
  - confidence: "str - high/medium/low"
triggers:
  - "find the location of"
  - "locate the object"
  - "where is the"
  - "search for"
  - "find the region containing"
  - "identify the position of"
---

# Object Locator (v1.2)

## When to Use
- **Task patterns**: Any question requiring you to first FIND an object before analyzing it
- **Visual signals**: High-resolution images where objects may be small relative to the full image

## IMPORTANT NOTES
- All functions take `image` (the ORIGINAL image) as first argument. Never pass a previous crop.
- All coordinates use 0-1000 normalized system: (0,0)=top-left, (1000,1000)=bottom-right.
- Functions return PIL Image objects, not coordinates. You determine coordinates from your visual estimate.
- Always `import matplotlib.pyplot as plt` if you need to display images manually.
- Small targets often occupy only a few pixels in the full image. Do not conclude "not found" from the full image alone.

## Strategy: Estimate → Crop → Verify → Refine
1. **Initial estimate**: Look at the full image and estimate the object's approximate region
2. **Broad crop**: Crop a generous region around your estimate
3. **Verify**: Check if the object is actually visible in the crop
4. **Refine**: If found, narrow the crop. If NOT found, shift to adjacent regions
5. **Report**: State the bounding box in 0-1000 coords

## REQUIRED WORKFLOW
1. If the target is not clearly visible in the full image, call `grid_scan_with_bboxes` or a broad `crop_region` first.
2. Choose candidate regions from the displayed evidence; never invent a bbox without visual verification.
3. Verify the candidate with `crop_bbox`, `crop_region`, or `refine_crop`.
4. Final answer should follow the global contract: `final: FOUND` with bbox/description and visual verification, or `final: NOT_FOUND` with searched regions if exhaustive search failed.

**Stopping conditions**:
- Found and verified target → return `final: FOUND` with bbox/description and a visual cue from the verifying crop.
- Not found after full grid scan or at least two distinct semantic candidate regions → return `final: NOT_FOUND | answer: not found | evidence: searched <regions>` with a brief search summary.

## Hard Small-Object Search
Use this for bicycles, surveillance cameras, flags, helmets, cans, gloves, phones, signs, or objects that may be distant:
1. Run a 3x3 grid scan over the full image.
2. Identify 1-3 candidate tiles. If no tile is obvious, scan likely semantic areas (poles/walls/corners for cameras, paths/racks/railings for bikes, rooftops/poles for flags).
3. Crop each candidate tile or semantic area with generous margin.
4. Only say "not found" after at least two distinct candidate areas or a full grid scan have been checked.

## Tool Templates

Prefer a short public component call. Copy and adapt one of these textual tool calls instead of writing a long custom script.

- **Canonical one-line grid scan** (when location is unknown):
  `<tool_call>{"name":"code_interpreter","arguments":{"code":"from components.grid_scan import grid_scan_with_bboxes; tiles = grid_scan_with_bboxes(image, grid_size=3, overlap=0.15)"}}</tool_call>`

- **Canonical one-line targeted crop** (when you have a rough estimate):
  `<tool_call>{"name":"code_interpreter","arguments":{"code":"from components.grid_scan import crop_region; crop = crop_region(image, cx=500, cy=500, size=350)"}}</tool_call>`

- **Targeted crop** (when you have a rough estimate):
  ```python
  from components.grid_scan import crop_region, refine_crop
  # Crop around estimated center (0-1000 coords), size=region width in 0-1000 units
  broad = crop_region(image, cx=750, cy=850, size=400)
  # Look at the displayed image — is the target object visible?
  # If yes, refine to tighter box:
  tight = refine_crop(image, x1=650, y1=750, x2=850, y2=950, margin=0.1)
  ```

- **Grid scan** (when location is unknown):
  ```python
  from components.grid_scan import grid_scan_with_bboxes, crop_bbox, show_candidate_boxes
  # Displays each tile with index and prints each tile's 0-1000 bbox
  tiles = grid_scan_with_bboxes(image, grid_size=3, overlap=0.15)
  # After visual inspection, crop promising tile bboxes explicitly:
  candidate = crop_bbox(image, tiles[5]["bbox"], title="candidate tile 5")
  # To verify multiple candidates on the original image:
  show_candidate_boxes(image, [tiles[5]["bbox"], tiles[8]["bbox"]], labels=["tile5", "tile8"])
  ```

## Decision Rules
- If you can clearly see the object in the full image → skip to targeted crop
- If the object is ambiguous or very small → use grid_scan with grid_size=3 and overlap >= 0.15
- NEVER report coordinates without cropping to verify first
- Maximum 4 crop iterations before reporting best estimate
- If a crop misses the target, shift coordinates by at least 100-200 units (not just ±10)
- Do not hallucinate exact coordinates for an unfound object. If exhaustive search fails, return `not found after grid scan` with a brief search summary.
- `crop_region()` and `refine_crop()` return PIL Images, NOT coordinates. You determine coordinates from your visual estimate.
- `grid_scan_with_bboxes()` returns dicts with `index`, `bbox`, and `image`. Use the `bbox` field for follow-up crops.
