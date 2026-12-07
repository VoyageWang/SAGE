"""Grid cutter: slice an image into numbered tiles for puzzle reconstruction tasks."""

import numpy as np
from PIL import Image


def detect_grid_size(image, candidates=(3, 4, 5)):
    """Detect the grid size (n×n) by analyzing internal grid lines.

    Args:
        image: PIL.Image - the puzzle image
        candidates: tuple of possible grid sizes to check

    Returns:
        int: detected grid size (e.g., 3 for 3×3)
    """
    img_array = np.array(image.convert("L"))
    h, w = img_array.shape

    best_n = candidates[0]
    best_score = -1

    for n in candidates:
        score = 0
        # Check horizontal lines
        for i in range(1, n):
            y = int(i * h / n)
            band = img_array[max(0, y - 2):y + 3, :]
            # Grid lines tend to be uniform (low variance) and dark or light
            row_var = np.var(band, axis=0).mean()
            if row_var < 500:
                score += 1

        # Check vertical lines
        for i in range(1, n):
            x = int(i * w / n)
            band = img_array[:, max(0, x - 2):x + 3]
            col_var = np.var(band, axis=1).mean()
            if col_var < 500:
                score += 1

        if score > best_score:
            best_score = score
            best_n = n

    return best_n


def cut_grid(image, n):
    """Cut an image into n×n tiles, returning them in row-major order.

    Args:
        image: PIL.Image - the puzzle image
        n: int - grid size (e.g., 3 for 3×3 = 9 pieces)

    Returns:
        list of PIL.Image: tiles in row-major order (top-left to bottom-right)
    """
    w, h = image.size
    tile_w = w // n
    tile_h = h // n

    tiles = []
    for row in range(n):
        for col in range(n):
            x1 = col * tile_w
            y1 = row * tile_h
            x2 = x1 + tile_w
            y2 = y1 + tile_h
            tile = image.crop((x1, y1, x2, y2))
            tiles.append(tile)

    print(f"Cut {n}x{n} grid: {len(tiles)} tiles, each {tile_w}x{tile_h}px")
    return tiles


def get_tile_edges(tile, edge_width=10):
    """Extract edge strips from a tile for adjacency matching.

    Args:
        tile: PIL.Image - a single tile
        edge_width: int - pixel width of edge strip to extract

    Returns:
        dict with keys 'top', 'bottom', 'left', 'right', each a numpy array
    """
    arr = np.array(tile).astype(np.float32)
    return {
        "top": arr[:edge_width, :, :],
        "bottom": arr[-edge_width:, :, :],
        "left": arr[:, :edge_width, :],
        "right": arr[:, -edge_width:, :],
    }


def edge_similarity(edge_a, edge_b):
    """Compute similarity between two edge strips (lower = more similar).

    Args:
        edge_a: numpy array - edge strip from tile A
        edge_b: numpy array - edge strip from tile B

    Returns:
        float: mean absolute difference (0 = identical)
    """
    if edge_a.shape != edge_b.shape:
        return 9999.0
    return float(np.mean(np.abs(edge_a - edge_b)))


def compute_adjacency_scores(tiles, edge_width=10):
    """Compute pairwise adjacency scores between all tiles.

    Args:
        tiles: list of PIL.Image - the puzzle tiles
        edge_width: int - pixel width for edge comparison

    Returns:
        dict: {(i, j, direction): score} where direction is 'right' or 'below'
              Lower score = better match.
    """
    n = len(tiles)
    edges = [get_tile_edges(t, edge_width) for t in tiles]
    scores = {}

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # i's right edge vs j's left edge (i is left neighbor of j)
            scores[(i, j, "right")] = edge_similarity(
                edges[i]["right"], edges[j]["left"]
            )
            # i's bottom edge vs j's top edge (i is above j)
            scores[(i, j, "below")] = edge_similarity(
                edges[i]["bottom"], edges[j]["top"]
            )

    return scores


def visualize_arrangement(image, tiles, arrangement, n):
    """Reconstruct the image using a proposed arrangement for visual verification.

    Args:
        image: PIL.Image - original scrambled image (for size reference)
        tiles: list of PIL.Image - the cut tiles
        arrangement: list of int - piece indices in row-major order
        n: int - grid size

    Returns:
        PIL.Image: reconstructed image
    """
    tile_w, tile_h = tiles[0].size
    result = Image.new("RGB", (tile_w * n, tile_h * n))

    for pos, piece_idx in enumerate(arrangement):
        row = pos // n
        col = pos % n
        if 0 <= piece_idx < len(tiles):
            result.paste(tiles[piece_idx], (col * tile_w, row * tile_h))

    print(f"Reconstructed {n}x{n} image: {result.size}")
    return result
