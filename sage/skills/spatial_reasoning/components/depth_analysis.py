"""Estimate relative depth between objects using visual heuristics.

All coordinates use 0-1000 normalized system (matching Qwen3-VL training).
All printed output uses 0-1000 coords for training-consistent trajectories.
"""

from PIL import Image, ImageDraw
from typing import Tuple, Dict
import matplotlib.pyplot as plt


def _show(img: Image.Image, title: str = ""):
    """Display image via matplotlib so code_interpreter captures it."""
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


def _to_pixels(image: Image.Image, x1, y1, x2, y2):
    """Convert 0-1000 normalized coords to pixel coords."""
    w, h = image.size
    return int(x1 / 1000 * w), int(y1 / 1000 * h), int(x2 / 1000 * w), int(y2 / 1000 * h)


def estimate_relative_depth(
    image: Image.Image,
    bbox_a: Tuple[float, float, float, float],
    bbox_b: Tuple[float, float, float, float],
    label_a: str = "A",
    label_b: str = "B",
) -> Dict[str, str]:
    """Estimate which object is closer to the camera using visual heuristics.

    Args:
        image: The scene image
        bbox_a, bbox_b: (x1, y1, x2, y2) in 0-1000 normalized coordinates
        label_a, label_b: Labels for the objects

    Returns:
        Dict with 'closer', 'reasoning'. Also displays annotated image.
    """
    score_a, score_b = 0.0, 0.0
    reasons = []

    if bbox_a[3] > bbox_b[3] + 30:
        score_a += 1.0
        reasons.append(f"{label_a} is lower in frame (closer)")
    elif bbox_b[3] > bbox_a[3] + 30:
        score_b += 1.0
        reasons.append(f"{label_b} is lower in frame (closer)")

    area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
    area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
    if area_a > area_b * 1.5:
        score_a += 0.5
        reasons.append(f"{label_a} has larger apparent size")
    elif area_b > area_a * 1.5:
        score_b += 0.5
        reasons.append(f"{label_b} has larger apparent size")

    edge_margin = 20
    if bbox_a[3] >= 1000 - edge_margin and bbox_b[3] < 1000 - edge_margin:
        score_a += 2.0
        reasons.append(f"{label_a} touches bottom edge (edge-anchored)")
    elif bbox_b[3] >= 1000 - edge_margin and bbox_a[3] < 1000 - edge_margin:
        score_b += 2.0
        reasons.append(f"{label_b} touches bottom edge (edge-anchored)")

    if score_a > score_b + 0.3:
        closer = f"{label_a} is closer"
    elif score_b > score_a + 0.3:
        closer = f"{label_b} is closer"
    else:
        closer = "indeterminate (similar depth)"

    reasoning = "; ".join(reasons) if reasons else "no strong depth cues"
    print(f"Depth analysis: {closer}")
    print(f"Reasoning: {reasoning}")

    pa = _to_pixels(image, *bbox_a)
    pb = _to_pixels(image, *bbox_b)
    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    draw.rectangle(pa, outline="red", width=3)
    draw.rectangle(pb, outline="blue", width=3)
    draw.text((pa[0], pa[1] - 15), f"{label_a} ({score_a:.1f})", fill="red")
    draw.text((pb[0], pb[1] - 15), f"{label_b} ({score_b:.1f})", fill="blue")
    _show(vis, closer)

    return {"closer": closer, "reasoning": reasoning}
