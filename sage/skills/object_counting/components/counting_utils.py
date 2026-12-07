"""Counting utilities for systematic object counting in images.

All coordinates use 0-1000 normalized system (matching Qwen3-VL training).
"""

from PIL import Image, ImageDraw
from typing import List, Tuple
import matplotlib.pyplot as plt
import math


def _show(img: Image.Image, title: str = ""):
    if img.width * img.height > 2_000_000:
        scale = (2_000_000 / (img.width * img.height)) ** 0.5
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)
    plt.figure(figsize=(min(20, max(4, img.width / 100)), min(20, max(3, img.height / 100))))
    plt.imshow(img)
    plt.axis('off')
    if title:
        plt.title(title, fontsize=10)
    plt.tight_layout()
    plt.show()
    plt.close()


def _to_pixels(image: Image.Image, x, y):
    w, h = image.size
    return int(x / 1000 * w), int(y / 1000 * h)


def mark_positions(
    image: Image.Image,
    positions: List[Tuple[float, float]],
    color: str = "red",
    radius: int = 15,
) -> Image.Image:
    """Mark found object positions on the image to track counting progress.

    Args:
        image: Source image
        positions: List of (x, y) center points in 0-1000 normalized coordinates
        color: Marker color
        radius: Marker radius in pixels

    Returns:
        Annotated image with numbered markers (also displayed)
    """
    vis = image.copy()
    draw = ImageDraw.Draw(vis)

    for i, (x, y) in enumerate(positions):
        px, py = _to_pixels(image, x, y)
        draw.ellipse(
            [px - radius, py - radius, px + radius, py + radius],
            outline=color, width=3
        )
        draw.text((px + radius + 2, py - radius), str(i + 1), fill=color)

    print(f"Marked {len(positions)} positions")
    _show(vis, f"Counted: {len(positions)} objects")
    return vis


def _bbox_to_pixels(image: Image.Image, bbox: Tuple[float, float, float, float]):
    w, h = image.size
    x1, y1, x2, y2 = bbox
    return (
        int(x1 / 1000 * w),
        int(y1 / 1000 * h),
        int(x2 / 1000 * w),
        int(y2 / 1000 * h),
    )


def mark_bboxes(
    image: Image.Image,
    boxes: List[Tuple[float, float, float, float]],
    color: str = "red",
) -> Image.Image:
    """Mark counted object bounding boxes with numbers."""
    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    for i, bbox in enumerate(boxes):
        px = _bbox_to_pixels(image, bbox)
        draw.rectangle(px, outline=color, width=3)
        draw.text((px[0] + 2, max(0, px[1] - 16)), str(i + 1), fill=color)
        print(f"Box {i + 1}: bbox_1000={tuple(round(v) for v in bbox)}")
    print(f"Marked {len(boxes)} bounding boxes")
    _show(vis, f"Counted boxes: {len(boxes)}")
    return vis


def summarize_candidates(
    positions: List[Tuple[float, float]],
    labels: List[str] = None,
) -> str:
    """Print and return a compact candidate list for count verification."""
    labels = labels or [f"candidate_{i+1}" for i in range(len(positions))]
    lines = []
    for label, (x, y) in zip(labels, positions):
        lines.append(f"{label}: center=[{x:.0f},{y:.0f}]")
    summary = "\n".join(lines)
    print(summary if summary else "No candidates")
    print(f"Candidate count: {len(positions)}")
    return summary


def check_near_border(
    position: Tuple[float, float],
    tile_bbox: Tuple[float, float, float, float],
    threshold: float = 30,
) -> bool:
    """Check if a position is near the border of a tile (potential duplicate).

    Args:
        position: (x, y) in 0-1000 coords
        tile_bbox: (x1, y1, x2, y2) of the tile in 0-1000 coords
        threshold: Distance threshold in 0-1000 units

    Returns:
        True if position is within threshold of any tile border
    """
    x, y = position
    x1, y1, x2, y2 = tile_bbox
    near_left = abs(x - x1) < threshold
    near_right = abs(x - x2) < threshold
    near_top = abs(y - y1) < threshold
    near_bottom = abs(y - y2) < threshold
    return near_left or near_right or near_top or near_bottom


def deduplicate_positions(
    positions: List[Tuple[float, float]],
    distance_threshold: float = 25.0,
) -> List[Tuple[float, float]]:
    """Greedy de-duplication for counted object centers in 0-1000 coords.

    Points within `distance_threshold` are treated as the same object.
    """
    unique: List[Tuple[float, float]] = []
    for x, y in positions:
        is_duplicate = False
        for ux, uy in unique:
            if math.hypot(x - ux, y - uy) <= distance_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            unique.append((x, y))
    print(
        f"Deduplicated positions: raw={len(positions)}, "
        f"unique={len(unique)}, threshold={distance_threshold}"
    )
    return unique
