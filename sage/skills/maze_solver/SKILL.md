---
name: maze_solver
description: |
  Solve maze puzzles by detecting start/end points, binarizing the maze image, and finding the shortest path using BFS.
version: 1.0.0
domain_tags: [maze, navigate, maze_game, labyrinth, grid_path]
tools: [code_interpreter]
inputs:
  - image: "PIL.Image - maze image with colored start/end markers"
outputs:
  - directions: "str - direction sequence (R/L/U/D) or answer choice"
triggers:
  - "complete a maze"
  - "maze game"
  - "navigate the maze"
  - "maze to reach"
  - "starting from the red ball"
  - "red ball in the top-left"
  - "green ball in the bottom-right"
  - "shortest path through maze"
  - "navigate maze reach"
  - "maze shown in the figure"
---

# Maze Solver (v1.0)

## When to Use
- **Task patterns**: Maze navigation, path finding, grid-based routing
- **Visual signals**: Grid maze with colored markers (red=start, green=end), "navigate"/"path"/"maze" in instruction

## DECIDE FIRST: Do You Need Code?
- This task ALWAYS requires code. Never guess the path.
- You must binarize the maze and run BFS to find the correct path.

## REQUIRED WORKFLOW

### Step 1: Solve the Maze
```python
from components.pathfinder import solve_maze

result = solve_maze(image, start_color=(255, 0, 0), end_color=(0, 255, 0))
print(f"Path length: {len(result['path'])} steps")
print(f"Directions: {result['directions'][:100]}")
print(f"Compressed: {result['compressed']}")
```

If `solve_maze` fails (empty path), try adjusting parameters:
```python
# Try different wall thresholds
for thresh in [100, 128, 160, 200]:
    result = solve_maze(image, wall_threshold=thresh)
    if result['path']:
        break
```

### Step 2: Convert to Answer Format
The answer format depends on the question:
- If multiple choice (A-F with direction sequences): match your compressed directions against the options.
- If free-form: output the direction sequence directly.

```python
# Compare with answer options if multiple choice
my_dirs = result['directions']
# Match against options by checking if the direction sequence is equivalent
```

### Step 3: Verify (Optional)
For visual verification, overlay the path on the maze:
```python
import numpy as np
from PIL import Image

img_arr = np.array(image.convert("RGB")).copy()
for (r, c) in result['path']:
    img_arr[max(0,r-1):r+2, max(0,c-1):c+2] = [0, 0, 255]  # blue path
result_img = Image.fromarray(img_arr)
```

## Stopping Conditions
- BFS found a valid path from start to end.
- If no path found after trying multiple thresholds, report failure.
- Maximum 3 code turns.

## Output Format
Use the global final-answer contract. Examples:
- Multiple choice mapping explicitly requested: `<answer>final: FOUND | answer: F | evidence: BFS path directions match option F</answer>`
- Direction sequence: `<answer>final: FOUND | answer: RRDDDRRUURR... | evidence: BFS found this route from start to end</answer>`
- If no path is found after retries: `<answer>final: NOT_FOUND | answer: not found | evidence: tried multiple wall thresholds without a valid path</answer>`

## Common Issues
- Start/end markers may not be pure red/green — adjust tolerance in `find_colored_point`.
- Some mazes have thick walls — try higher `wall_threshold`.
- Very large mazes need downsampling — `solve_maze` handles this automatically.
