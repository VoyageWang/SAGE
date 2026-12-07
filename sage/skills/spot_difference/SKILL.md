---
name: spot_difference
description: |
  Find differences between two images by computing pixel-level diff maps, identifying changed regions, and describing each difference.
version: 1.0.0
domain_tags: [spot_difference, find_difference, two_images, compare_images]
tools: [code_interpreter]
inputs:
  - image: "PIL.Image - first image (or combined side-by-side image)"
  - image_2: "PIL.Image - second image (if provided separately)"
outputs:
  - differences: "str - description or count of differences found"
triggers:
  - "spot the difference"
  - "find the differences"
  - "differences between the two"
  - "how many differences"
  - "what is different"
  - "compare the two images"
  - "changed between"
  - "differences can you spot"
  - "difference between two"
  - "spot differences between"
---

# Spot Difference (v1.0)

## When to Use
- **Task patterns**: Find-the-difference puzzles, image comparison, change detection
- **Visual signals**: Two similar images side by side, "difference"/"compare"/"changed" in instruction

## DECIDE FIRST: Do You Need Code?
- This task ALWAYS requires code. Never guess differences by visual inspection alone.
- Pixel-level comparison catches subtle differences that are invisible to the eye.

## REQUIRED WORKFLOW

### Step 1: Separate the Two Images
If images are provided as two separate inputs:
```python
img1 = image  # original_image
img2 = original_image_1  # second image if available
```

If images are combined side-by-side in one image:
```python
w, h = image.size
mid = w // 2
img1 = image.crop((0, 0, mid, h))
img2 = image.crop((mid, 0, w, h))
```

### Step 2: Compute Differences
```python
from components.image_differ import compute_diff_map, find_diff_regions

diff_mask = compute_diff_map(img1, img2, threshold=30)
regions = find_diff_regions(diff_mask, min_area=100)
print(f"Found {len(regions)} differences")
for i, r in enumerate(regions):
    print(f"  #{i+1}: bbox={r['bbox']}, area={r['area']}, center={r['center']}")
```

### Step 3: Visualize and Describe
```python
from components.image_differ import highlight_differences

highlighted = highlight_differences(img1, regions)
```
Observe the highlighted image. For each region, describe:
- Location (top-left, center, bottom-right, etc.)
- What changed (color, object added/removed, shape changed)

### Step 4: Adjust Sensitivity if Needed
If too many/few differences found:
```python
# More sensitive (catches subtle changes)
diff_mask = compute_diff_map(img1, img2, threshold=15)
regions = find_diff_regions(diff_mask, min_area=50)

# Less sensitive (only major changes)
diff_mask = compute_diff_map(img1, img2, threshold=50)
regions = find_diff_regions(diff_mask, min_area=200)
```

## Stopping Conditions
- You have identified and described all visible difference regions.
- For counting questions, you have a confident count.
- Maximum 3 code turns.

## Output Format
Use the global final-answer contract. Examples:
- Counting: `<answer>final: FOUND | answer: 5 | evidence: five highlighted difference regions remain after filtering artifacts</answer>`
- Multiple choice mapping explicitly requested: `<answer>final: FOUND | answer: B | evidence: detected difference count matches option B</answer>`
- Description: `<answer>final: FOUND | answer: 3 differences: top-left color change, missing object in center, text changed at bottom | evidence: highlighted diff regions show these three changes</answer>`
- Do NOT include pixel coordinates or technical details in the answer unless asked.

## Common Issues
- Side-by-side images may have a gap/border between them — detect the split point by looking for a vertical line of uniform color.
- JPEG compression artifacts can cause false positives — use threshold >= 30.
- If images are slightly misaligned, differences will appear everywhere — try `align_images()` first.
