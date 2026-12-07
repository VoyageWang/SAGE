"""Expression extractor: helpers for reading and computing math/symbolic content from images."""

import re
import numpy as np
from PIL import Image


def extract_numbers_from_region(image, region=None):
    """Crop a region and enhance it for number/symbol reading.

    Args:
        image: PIL.Image - source image
        region: tuple (x1, y1, x2, y2) or None for full image

    Returns:
        PIL.Image: enhanced crop suitable for OCR
    """
    if region:
        crop = image.crop(region)
    else:
        crop = image.copy()

    # Enhance contrast for better readability
    w, h = crop.size
    if w < 200 or h < 200:
        scale = max(200 / w, 200 / h, 2)
        crop = crop.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    print(f"Enhanced region: {crop.size}")
    return crop


def parse_math_expression(text):
    """Parse a simple math expression string and evaluate it.

    Args:
        text: str - math expression (e.g., "3 + 5 * 2", "sqrt(16)")

    Returns:
        float or None if parsing fails
    """
    # Clean up common OCR artifacts
    text = text.strip()
    text = text.replace("×", "*").replace("÷", "/")
    text = text.replace("−", "-").replace("–", "-")

    # Safe evaluation with math functions
    import math
    safe_dict = {
        "abs": abs, "round": round, "int": int, "float": float,
        "sqrt": math.sqrt, "pow": pow, "pi": math.pi, "e": math.e,
        "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "log": math.log, "log10": math.log10,
        "ceil": math.ceil, "floor": math.floor,
    }

    try:
        result = eval(text, {"__builtins__": {}}, safe_dict)
        return result
    except Exception:
        return None


def grid_to_values(image, n_rows, n_cols, margin=5):
    """Extract a grid of values from a table/matrix image.

    Divides the image into n_rows × n_cols cells and returns crops for each cell.

    Args:
        image: PIL.Image - image containing a grid/table
        n_rows: int - number of rows
        n_cols: int - number of columns
        margin: int - pixels to trim from each cell edge

    Returns:
        list of list of PIL.Image: cell crops [row][col]
    """
    w, h = image.size
    cell_w = w // n_cols
    cell_h = h // n_rows

    cells = []
    for r in range(n_rows):
        row = []
        for c in range(n_cols):
            x1 = c * cell_w + margin
            y1 = r * cell_h + margin
            x2 = (c + 1) * cell_w - margin
            y2 = (r + 1) * cell_h - margin
            cell = image.crop((x1, y1, x2, y2))
            row.append(cell)
        cells.append(row)

    print(f"Extracted {n_rows}x{n_cols} grid, cell size: {cell_w-2*margin}x{cell_h-2*margin}px")
    return cells


def detect_chart_type(image):
    """Detect the type of chart/graph in an image based on visual features.

    Args:
        image: PIL.Image - image potentially containing a chart

    Returns:
        str: one of 'bar', 'line', 'pie', 'scatter', 'table', 'equation', 'unknown'
    """
    arr = np.array(image.convert("RGB"))
    h, w = arr.shape[:2]

    # Check for dominant colors that indicate chart types
    # Pie charts have large colored segments
    # Bar charts have rectangular colored regions
    # Line charts have thin colored lines on white background

    # Simple heuristic: check if image is mostly white (equation/table)
    gray = np.array(image.convert("L"))
    white_ratio = (gray > 240).mean()

    if white_ratio > 0.7:
        return "equation"  # mostly white background = likely equation or table

    # Check for circular shapes (pie chart)
    center_region = arr[h//4:3*h//4, w//4:3*w//4]
    color_variance = np.var(center_region, axis=(0, 1)).mean()

    if color_variance > 3000:
        return "bar"  # high color variance in center = likely bar/pie

    return "unknown"


def highlight_region(image, region, color=(255, 0, 0), width=3):
    """Draw a rectangle on the image to highlight a region.

    Args:
        image: PIL.Image - source image
        region: tuple (x1, y1, x2, y2)
        color: tuple (R, G, B)
        width: int - line width

    Returns:
        PIL.Image: image with highlighted region
    """
    from PIL import ImageDraw
    img = image.copy()
    draw = ImageDraw.Draw(img)
    x1, y1, x2, y2 = region
    for i in range(width):
        draw.rectangle([x1 + i, y1 + i, x2 - i, y2 - i], outline=color)
    return img
