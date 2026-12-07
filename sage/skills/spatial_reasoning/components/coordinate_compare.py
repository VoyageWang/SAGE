"""Compare spatial positions of two regions in an image.

All coordinates use 0-1000 normalized system (matching Qwen3-VL training).
All printed output uses 0-1000 coords for training-consistent trajectories.
"""

from PIL import Image, ImageDraw
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt


__all__ = ["crop_relation_region", "compare_positions", "estimate_relative_size"]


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


def _clamp(value: float, lo: float = 0, hi: float = 1000) -> float:
    return max(lo, min(hi, value))


def _expand_bbox(bbox: Tuple[float, float, float, float], margin: float) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    mx = bw * margin
    my = bh * margin
    return (_clamp(x1 - mx), _clamp(y1 - my), _clamp(x2 + mx), _clamp(y2 + my))


def crop_relation_region(
    image: Image.Image,
    region_bbox: Optional[Tuple[float, float, float, float]] = None,
    bbox_a: Optional[Tuple[float, float, float, float]] = None,
    bbox_b: Optional[Tuple[float, float, float, float]] = None,
    label_a: str = "A",
    label_b: str = "B",
    margin: float = 0.08,
    title: str = "Relation region",
) -> Image.Image:
    """Crop/display a region that preserves both targets for spatial comparison.

    Provide either `region_bbox` directly, or both `bbox_a` and `bbox_b` so the
    function can crop their union with margin. All coordinates are 0-1000.
    """
    if region_bbox is None:
        if bbox_a is None or bbox_b is None:
            raise ValueError("Provide region_bbox, or both bbox_a and bbox_b")
        region_bbox = (
            min(bbox_a[0], bbox_b[0]),
            min(bbox_a[1], bbox_b[1]),
            max(bbox_a[2], bbox_b[2]),
            max(bbox_a[3], bbox_b[3]),
        )

    rx1, ry1, rx2, ry2 = _expand_bbox(region_bbox, margin)
    px1, py1, px2, py2 = _to_pixels(image, rx1, ry1, rx2, ry2)
    crop = image.crop((px1, py1, px2, py2))

    draw = ImageDraw.Draw(crop)
    for color, label, bbox in (("red", label_a, bbox_a), ("blue", label_b, bbox_b)):
        if bbox is None:
            continue
        bx1, by1, bx2, by2 = _to_pixels(image, *bbox)
        local = (
            max(0, bx1 - px1),
            max(0, by1 - py1),
            min(crop.width, bx2 - px1),
            min(crop.height, by2 - py1),
        )
        if local[2] > local[0] and local[3] > local[1]:
            draw.rectangle(local, outline=color, width=3)
            draw.text((local[0], max(0, local[1] - 16)), label, fill=color)
        print(f"{label}: bbox_1000={tuple(round(v) for v in bbox)}")

    region = tuple(round(v) for v in (rx1, ry1, rx2, ry2))
    crop.info["bbox_1000"] = region
    print(f"Relation region: bbox_1000={region}, pixels={crop.size}")
    _show(crop, f"{title} [{region[0]},{region[1]},{region[2]},{region[3]}]")
    return crop


def get_center(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """Get center point of a bounding box (x1, y1, x2, y2) in 0-1000 coords."""
    return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2


def compare_positions(
    image: Image.Image,
    bbox_a: Tuple[float, float, float, float],
    bbox_b: Tuple[float, float, float, float],
    label_a: str = "A",
    label_b: str = "B",
    candidate_relations: List[str] = None,
) -> Dict[str, str]:
    """Compare spatial relationship between two bounding boxes and visualize.

    Args:
        image: The scene image
        bbox_a, bbox_b: (x1, y1, x2, y2) in 0-1000 normalized coordinates
        label_a, label_b: Labels for the objects

        candidate_relations: Optional answer-option texts such as
            ["left", "right", "in front", "behind"].

    Returns:
        Dict with horizontal/vertical/depth/summary and optional best_relation.
    """
    ca = get_center(bbox_a)
    cb = get_center(bbox_b)

    dx = ca[0] - cb[0]
    dy = ca[1] - cb[1]

    if abs(dx) < 20:
        h_rel = "aligned horizontally"
    elif dx < 0:
        h_rel = "to the left of"
    else:
        h_rel = "to the right of"

    if abs(dy) < 20:
        v_rel = "at the same height as"
    elif dy < 0:
        v_rel = "above"
    else:
        v_rel = "below"

    summary = f"{label_a} is {h_rel} {label_b} and {v_rel} {label_b}"

    # Depth estimate (heuristic: lower in frame + larger apparent size = closer to camera)
    area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
    area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
    depth_score_a, depth_score_b = 0.0, 0.0
    if bbox_a[3] > bbox_b[3] + 30:
        depth_score_a += 1.0
    elif bbox_b[3] > bbox_a[3] + 30:
        depth_score_b += 1.0
    if area_a > area_b * 1.5:
        depth_score_a += 0.5
    elif area_b > area_a * 1.5:
        depth_score_b += 0.5

    if depth_score_a > depth_score_b + 0.3:
        d_rel = f"in front of (closer to camera than)"
    elif depth_score_b > depth_score_a + 0.3:
        d_rel = f"behind (farther from camera than)"
    else:
        d_rel = "at similar depth as"

    summary += f" and {d_rel} {label_b}"

    print(f"{label_a} center: [{ca[0]:.0f},{ca[1]:.0f}], {label_b} center: [{cb[0]:.0f},{cb[1]:.0f}]")
    print(f"Result: {summary}")

    pa = _to_pixels(image, *bbox_a)
    pb = _to_pixels(image, *bbox_b)
    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    draw.rectangle(pa, outline="red", width=3)
    draw.rectangle(pb, outline="blue", width=3)
    draw.text((pa[0], pa[1] - 15), label_a, fill="red")
    draw.text((pb[0], pb[1] - 15), label_b, fill="blue")
    _show(vis, summary)

    result = {"horizontal": h_rel, "vertical": v_rel, "depth": d_rel, "summary": summary}
    if candidate_relations:
        result["best_relation"] = match_relation_to_options(result, candidate_relations)
    return result


def match_relation_to_options(comparison: Dict[str, str], options: List[str]) -> str:
    """Choose the option text that best matches compare_positions output."""
    if not options:
        return ""

    h = comparison.get("horizontal", "").lower()
    v = comparison.get("vertical", "").lower()
    d = comparison.get("depth", "").lower()
    scores = []
    for option in options:
        opt = option.lower()
        score = 0
        if "left" in opt and "left" in h:
            score += 2
        if "right" in opt and "right" in h:
            score += 2
        if "above" in opt and "above" in v:
            score += 2
        if "below" in opt and "below" in v:
            score += 2
        if "front" in opt and "front" in d:
            score += 3
        if "behind" in opt and "behind" in d:
            score += 3
        if ("near" in opt or "closer" in opt) and "front" in d:
            score += 2
        if ("far" in opt or "away" in opt) and "behind" in d:
            score += 2
        scores.append((score, option))

    scores.sort(reverse=True, key=lambda x: x[0])
    print("Option relation scores:")
    for score, option in scores:
        print(f"- {option}: {score}")
    best_score, best_option = scores[0]
    if best_score <= 0:
        print("Best relation: indeterminate")
        return "indeterminate"
    print(f"Best relation option: {best_option}")
    return best_option


def estimate_relative_size(
    bbox_a: Tuple[float, float, float, float],
    bbox_b: Tuple[float, float, float, float],
    label_a: str = "A",
    label_b: str = "B",
) -> str:
    """Compare apparent sizes as a proxy for relative distance. Coords in 0-1000."""
    area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
    area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])

    if area_a < 1 or area_b < 1:
        result = "indeterminate"
    elif area_a > area_b * 1.5:
        result = f"{label_a} appears closer (larger area)"
    elif area_b > area_a * 1.5:
        result = f"{label_b} appears closer (larger area)"
    else:
        result = "similar apparent size"

    print(result)
    return result
