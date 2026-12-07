"""Pathfinder: image-based maze solving using BFS on binarized grid."""

import numpy as np
from PIL import Image
from collections import deque


def find_colored_point(img_array, target_rgb, tolerance=60):
    """Find the center of a colored marker (e.g., red start, green end) in the image.

    Args:
        img_array: numpy array (H, W, 3) - RGB image
        target_rgb: tuple (R, G, B) - target color
        tolerance: int - color distance threshold

    Returns:
        tuple (y, x) or None if not found
    """
    target = np.array(target_rgb, dtype=np.float32)
    diff = np.linalg.norm(img_array.astype(np.float32) - target, axis=2)
    mask = diff < tolerance

    if not mask.any():
        return None

    ys, xs = np.where(mask)
    return (int(ys.mean()), int(xs.mean()))


def binarize_maze(image, wall_threshold=128):
    """Convert maze image to binary grid (0=path, 1=wall).

    Args:
        image: PIL.Image - the maze image
        wall_threshold: int - pixels darker than this are walls

    Returns:
        numpy array (H, W) of 0s and 1s
    """
    gray = np.array(image.convert("L"))
    # Walls are typically dark, paths are light
    binary = (gray < wall_threshold).astype(np.uint8)
    return binary


def downsample_maze(binary_grid, cell_size=None):
    """Downsample a pixel-level binary maze to a cell-level grid.

    Args:
        binary_grid: numpy array (H, W) - pixel-level binary maze
        cell_size: int or None - if None, auto-detect from grid structure

    Returns:
        tuple: (cell_grid, cell_size) where cell_grid is the downsampled maze
    """
    h, w = binary_grid.shape

    if cell_size is None:
        # Auto-detect cell size by finding repeating pattern in rows
        # Look at the first non-wall row and find spacing
        for row_idx in range(h // 4, h // 2):
            row = binary_grid[row_idx]
            transitions = np.diff(row.astype(int))
            rises = np.where(transitions == -1)[0]  # wall->path transitions
            if len(rises) >= 3:
                diffs = np.diff(rises)
                median_diff = int(np.median(diffs))
                if 5 <= median_diff <= 100:
                    cell_size = median_diff
                    break

        if cell_size is None:
            cell_size = max(h, w) // 20  # fallback

    rows = h // cell_size
    cols = w // cell_size

    cell_grid = np.zeros((rows, cols), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            y1 = r * cell_size
            y2 = min(y1 + cell_size, h)
            x1 = c * cell_size
            x2 = min(x1 + cell_size, w)
            region = binary_grid[y1:y2, x1:x2]
            # If more than half the region is wall, mark as wall
            cell_grid[r, c] = 1 if region.mean() > 0.5 else 0

    print(f"Downsampled maze: {h}x{w}px -> {rows}x{cols} cells (cell_size={cell_size})")
    return cell_grid, cell_size


def solve_bfs(grid, start, end):
    """Solve maze using BFS, returning the path as list of (row, col).

    Args:
        grid: numpy array (H, W) - 0=path, 1=wall
        start: tuple (row, col) - start position
        end: tuple (row, col) - end position

    Returns:
        list of (row, col) tuples representing the path, or empty list if no path
    """
    h, w = grid.shape
    visited = np.zeros_like(grid, dtype=bool)
    parent = {}

    queue = deque([start])
    visited[start[0], start[1]] = True

    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while queue:
        r, c = queue.popleft()

        if (r, c) == end:
            # Reconstruct path
            path = []
            pos = end
            while pos != start:
                path.append(pos)
                pos = parent[pos]
            path.append(start)
            path.reverse()
            return path

        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc] and grid[nr, nc] == 0:
                visited[nr, nc] = True
                parent[(nr, nc)] = (r, c)
                queue.append((nr, nc))

    return []  # No path found


def path_to_directions(path):
    """Convert a path of (row, col) positions to direction string.

    Args:
        path: list of (row, col) tuples

    Returns:
        str: direction sequence using R(right), L(left), U(up), D(down)
    """
    if len(path) < 2:
        return ""

    dir_map = {
        (0, 1): "R",
        (0, -1): "L",
        (-1, 0): "U",
        (1, 0): "D",
    }

    directions = []
    for i in range(1, len(path)):
        dr = path[i][0] - path[i - 1][0]
        dc = path[i][1] - path[i - 1][1]
        # Normalize for multi-step moves
        if dr != 0:
            dr = dr // abs(dr)
        if dc != 0:
            dc = dc // abs(dc)
        d = dir_map.get((dr, dc), "?")
        directions.append(d)

    return "".join(directions)


def compress_directions(directions_str):
    """Compress repeated directions: RRRRDDD -> 4R3D.

    Args:
        directions_str: str - raw direction sequence

    Returns:
        str: compressed direction sequence
    """
    if not directions_str:
        return ""

    compressed = []
    count = 1
    for i in range(1, len(directions_str)):
        if directions_str[i] == directions_str[i - 1]:
            count += 1
        else:
            if count > 1:
                compressed.append(f"{count}{directions_str[i-1]}")
            else:
                compressed.append(directions_str[i - 1])
            count = 1

    if count > 1:
        compressed.append(f"{count}{directions_str[-1]}")
    else:
        compressed.append(directions_str[-1])

    return "".join(compressed)


def solve_maze(image, start_color=(255, 0, 0), end_color=(0, 255, 0), wall_threshold=128):
    """End-to-end maze solver: detect start/end, binarize, solve with BFS.

    Args:
        image: PIL.Image - the maze image
        start_color: tuple - RGB color of start marker (default: red)
        end_color: tuple - RGB color of end marker (default: green)
        wall_threshold: int - grayscale threshold for walls

    Returns:
        dict with keys: 'path', 'directions', 'compressed', 'start', 'end', 'grid_size'
    """
    img_array = np.array(image.convert("RGB"))

    # Find start and end points
    start = find_colored_point(img_array, start_color)
    end = find_colored_point(img_array, end_color)

    if start is None:
        print("WARNING: Start point (red) not found, trying top-left area")
        start = (5, 5)
    if end is None:
        print("WARNING: End point (green) not found, trying bottom-right area")
        h, w = img_array.shape[:2]
        end = (h - 5, w - 5)

    print(f"Start: {start}, End: {end}")

    # Binarize
    binary = binarize_maze(image, wall_threshold)

    # Try solving at pixel level first (for small mazes)
    h, w = binary.shape
    if h * w < 500000:  # < 500K pixels, solve directly
        path = solve_bfs(binary, start, end)
        if path:
            directions = path_to_directions(path)
            compressed = compress_directions(directions)
            print(f"Solved at pixel level: {len(path)} steps, directions: {compressed[:50]}...")
            return {
                "path": path,
                "directions": directions,
                "compressed": compressed,
                "start": start,
                "end": end,
                "grid_size": (h, w),
            }

    # For larger mazes, downsample first
    cell_grid, cell_size = downsample_maze(binary)
    start_cell = (start[0] // cell_size, start[1] // cell_size)
    end_cell = (end[0] // cell_size, end[1] // cell_size)

    # Ensure start/end are on path cells
    if cell_grid[start_cell[0], start_cell[1]] == 1:
        start_cell = _find_nearest_path(cell_grid, start_cell)
    if cell_grid[end_cell[0], end_cell[1]] == 1:
        end_cell = _find_nearest_path(cell_grid, end_cell)

    path = solve_bfs(cell_grid, start_cell, end_cell)
    directions = path_to_directions(path)
    compressed = compress_directions(directions)

    print(f"Solved at cell level: {len(path)} steps, directions: {compressed[:50]}...")
    return {
        "path": path,
        "directions": directions,
        "compressed": compressed,
        "start": start_cell,
        "end": end_cell,
        "grid_size": cell_grid.shape,
    }


def _find_nearest_path(grid, pos):
    """Find nearest path cell to a given position."""
    h, w = grid.shape
    queue = deque([pos])
    visited = set([pos])

    while queue:
        r, c = queue.popleft()
        if grid[r, c] == 0:
            return (r, c)
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in visited:
                visited.add((nr, nc))
                queue.append((nr, nc))

    return pos  # fallback
