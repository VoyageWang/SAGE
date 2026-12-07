---
name: visual_arrangement
description: |
  Reconstruct scrambled visual pieces (jigsaw puzzles, rotation games, tile arrangements) by analyzing edge continuity, color gradients, and object structure.
version: 1.0.0
domain_tags: [puzzle, jigsaw, arrange, reconstruct, scramble, rotation, restore, pieces, tiles, order]
tools: [code_interpreter]
inputs:
  - image: "PIL.Image - scrambled puzzle image with numbered pieces"
outputs:
  - arrangement: "str - comma-separated sequence of piece numbers in correct order"
triggers:
  - "jigsaw puzzle"
  - "scrambled pieces"
  - "arrange to reconstruct"
  - "correct arrangement"
  - "restore the original image"
  - "numbered pieces"
  - "rotation game"
  - "order should the pieces"
  - "rotated pieces reconstructs"
  - "arrangement of pieces"
  - "pieces be arranged"
---

# Visual Arrangement (v1.0)

## When to Use
- **Task patterns**: Jigsaw puzzles, scrambled tile reconstruction, rotation games, panel ordering
- **Visual signals**: Numbered grid pieces, scrambled image fragments, "arrange/reconstruct" in instruction

## DECIDE FIRST: Do You Need Code?
- This task ALWAYS requires code. Never guess the arrangement.
- You must cut tiles, analyze edges, and verify the reconstruction visually.

## REQUIRED WORKFLOW

### Step 1: Detect Grid and Cut Tiles
```python
from components.grid_cutter import detect_grid_size, cut_grid

n = detect_grid_size(image)  # or use n from the instruction if stated
tiles = cut_grid(image, n)
```
Display the tiles to observe their content.

### Step 2: Analyze Edge Continuity
```python
from components.grid_cutter import compute_adjacency_scores

scores = compute_adjacency_scores(tiles, edge_width=10)
# Find best right-neighbor for each tile
for i in range(len(tiles)):
    right_scores = [(j, scores[(i, j, 'right')]) for j in range(len(tiles)) if i != j]
    right_scores.sort(key=lambda x: x[1])
    print(f"Tile {i+1} best right neighbors: {[(j+1, f'{s:.1f}') for j, s in right_scores[:3]]}")
```

### Step 3: Reconstruct by Greedy or Constraint Matching
Strategy:
1. Find the top-left corner piece (no good match above or to the left from other pieces).
2. Build row by row: for each position, pick the tile with lowest edge difference to its left/above neighbor.
3. Use constraint: each tile used exactly once.

### Step 4: Visual Verification
```python
from components.grid_cutter import visualize_arrangement

# arrangement is 0-indexed internally, convert from 1-indexed piece numbers
result_img = visualize_arrangement(image, tiles, [x-1 for x in arrangement], n)
```
Observe the reconstructed image. Check:
- Are object boundaries continuous across tiles?
- Do color gradients flow smoothly?
- Are human body parts / text / lines aligned?

If the reconstruction looks wrong, try swapping suspicious tiles and re-verify.

### Step 5: Output
Return the piece numbers in row-major order (left-to-right, top-to-bottom).

## Stopping Conditions
- You have a visually verified reconstruction where edges align.
- Maximum 4 code turns. If still uncertain, output your best arrangement.

## Output Format
- Use the global final-answer contract and keep the `answer` field to the comma-separated sequence.
- Example: `<answer>final: FOUND | answer: 4, 1, 8, 9, 3, 6, 2, 7, 5 | evidence: edge matching and visual reconstruction are consistent</answer>`
- Piece numbers are 1-indexed as shown in the original image.
- Do NOT include lengthy explanations in the answer field; keep evidence concise.
