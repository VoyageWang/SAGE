"""Color analysis utilities for identifying dominant colors in image regions.

All coordinates use 0-1000 normalized system (matching Qwen3-VL training).
"""

from PIL import Image
from typing import Tuple
import numpy as np
import matplotlib.pyplot as plt


MAX_TOOL_OUTPUT_PIXELS = 2_000_000
MAX_FIGURE_WIDTH_INCH = 20
MAX_FIGURE_HEIGHT_INCH = 20


def _fit_size_to_pixel_budget(width: int, height: int, max_pixels: int = MAX_TOOL_OUTPUT_PIXELS):
    """Return a size that will not exceed the downstream visual input budget."""
    if width * height <= max_pixels:
        return width, height
    scale = (max_pixels / (width * height)) ** 0.5
    return max(1, int(width * scale)), max(1, int(height * scale))


def _show(img: Image.Image, title: str = ""):
    if img.width * img.height > MAX_TOOL_OUTPUT_PIXELS:
        new_w, new_h = _fit_size_to_pixel_budget(img.width, img.height)
        img = img.resize((new_w, new_h), Image.LANCZOS)
    fig_w = min(MAX_FIGURE_WIDTH_INCH, max(4, img.width / 100))
    fig_h = min(MAX_FIGURE_HEIGHT_INCH, max(3, img.height / 100))
    plt.figure(figsize=(fig_w, fig_h))
    plt.imshow(img)
    plt.axis('off')
    if title:
        plt.title(title, fontsize=10)
    plt.tight_layout()
    plt.show()
    plt.close()


def _to_pixels(image: Image.Image, x1, y1, x2, y2):
    w, h = image.size
    return int(x1 / 1000 * w), int(y1 / 1000 * h), int(x2 / 1000 * w), int(y2 / 1000 * h)


# HSV hue ranges mapped to color names (hue is 0-179 in OpenCV convention)
_COLOR_MAP = [
    ((0, 10), "red"),
    ((10, 25), "orange"),
    ((25, 35), "yellow"),
    ((35, 85), "green"),
    ((85, 130), "blue"),
    ((130, 145), "purple"),
    ((145, 165), "pink"),
    ((165, 180), "red"),
]


def _hue_to_color(hue: float) -> str:
    """Map a hue value (0-179) to a color name."""
    for (lo, hi), name in _COLOR_MAP:
        if lo <= hue < hi:
            return name
    return "red"


def _confidence_rank(confidence: str) -> int:
    return {"low": 0, "medium": 1, "high": 2}.get(confidence, 0)


def _center_crop(crop: Image.Image, fraction: float = 0.65) -> Image.Image:
    """Return the central portion of a crop to reduce background dominance."""
    fraction = max(0.2, min(1.0, fraction))
    w, h = crop.size
    nw, nh = int(w * fraction), int(h * fraction)
    left = max(0, (w - nw) // 2)
    top = max(0, (h - nh) // 2)
    return crop.crop((left, top, left + nw, top + nh))


def analyze_dominant_color(crop: Image.Image, label: str = "Color analysis") -> Tuple[str, str]:
    """Analyze the dominant color of a cropped image using HSV histogram.

    Args:
        crop: PIL.Image to analyze

    Returns:
        Tuple of (color_name, confidence) where confidence is "high"/"medium"/"low"
    """
    arr = np.array(crop.convert("RGB"))

    # Convert to HSV (using manual conversion to avoid cv2 dependency)
    r, g, b = arr[:,:,0].astype(float), arr[:,:,1].astype(float), arr[:,:,2].astype(float)
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    diff = max_c - min_c

    # Value and Saturation
    v = max_c / 255.0
    s = np.where(max_c > 0, diff / max_c, 0)

    # Check for achromatic colors first (low saturation or extreme value)
    mean_s = np.mean(s)
    mean_v = np.mean(v)

    if mean_v < 0.15:
        print(f"{label}: black (mean_v={mean_v:.2f}, mean_s={mean_s:.2f})")
        return ("black", "high")
    if mean_v > 0.85 and mean_s < 0.15:
        print(f"{label}: white (mean_v={mean_v:.2f}, mean_s={mean_s:.2f})")
        return ("white", "high")
    if mean_s < 0.15:
        if mean_v > 0.5:
            print(f"{label}: gray/silver (mean_v={mean_v:.2f}, mean_s={mean_s:.2f})")
            return ("gray", "medium")
        else:
            print(f"{label}: dark gray/black (mean_v={mean_v:.2f}, mean_s={mean_s:.2f})")
            return ("black", "medium")

    # Compute hue for chromatic pixels
    hue = np.zeros_like(max_c)
    mask_r = (max_c == r) & (diff > 0)
    mask_g = (max_c == g) & (diff > 0)
    mask_b = (max_c == b) & (diff > 0)
    hue[mask_r] = (60 * ((g[mask_r] - b[mask_r]) / diff[mask_r]) + 360) % 360
    hue[mask_g] = (60 * ((b[mask_g] - r[mask_g]) / diff[mask_g]) + 120) % 360
    hue[mask_b] = (60 * ((r[mask_b] - g[mask_b]) / diff[mask_b]) + 240) % 360

    # Only consider chromatic pixels (saturation > 0.2)
    chromatic_mask = s > 0.2
    if np.sum(chromatic_mask) < 100:
        # Too few chromatic pixels
        if mean_v > 0.5:
            print(f"{label}: white/light (few chromatic pixels)")
            return ("white", "low")
        else:
            print(f"{label}: black/dark (few chromatic pixels)")
            return ("black", "low")

    chromatic_hues = hue[chromatic_mask] / 2.0  # Convert 0-360 to 0-179 range

    # Find dominant hue via histogram
    hist, bin_edges = np.histogram(chromatic_hues, bins=18, range=(0, 180))
    dominant_bin = np.argmax(hist)
    dominant_hue = (bin_edges[dominant_bin] + bin_edges[dominant_bin + 1]) / 2

    color_name = _hue_to_color(dominant_hue)
    dominance_ratio = hist[dominant_bin] / np.sum(hist)

    if dominance_ratio > 0.5:
        confidence = "high"
    elif dominance_ratio > 0.3:
        confidence = "medium"
    else:
        confidence = "low"

    # Check for brown (orange/red with low saturation and medium value)
    if color_name in ("orange", "red") and mean_s < 0.5 and 0.2 < mean_v < 0.6:
        color_name = "brown"

    print(f"{label}: {color_name} (hue={dominant_hue:.0f}, dominance={dominance_ratio:.1%}, confidence={confidence})")
    return (color_name, confidence)


def crop_and_analyze_color(
    image: Image.Image,
    bbox: Tuple[float, float, float, float],
    margin: float = 0.1,
) -> Tuple[str, str]:
    """Crop a region, enlarge it, and analyze its dominant color.

    Args:
        image: Source image
        bbox: (x1, y1, x2, y2) in 0-1000 normalized coordinates
        margin: Extra margin as fraction of box size

    Returns:
        Tuple of (color_name, confidence)
    """
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    mx, my = bw * margin, bh * margin
    nx1 = max(0, x1 - mx)
    ny1 = max(0, y1 - my)
    nx2 = min(1000, x2 + mx)
    ny2 = min(1000, y2 + my)

    px1, py1, px2, py2 = _to_pixels(image, nx1, ny1, nx2, ny2)
    crop = image.crop((px1, py1, px2, py2))

    # Enlarge for display
    min_dim = min(crop.width, crop.height)
    factor = 3 if min_dim < 600 else 2
    new_w, new_h = _fit_size_to_pixel_budget(crop.width * factor, crop.height * factor)
    enlarged = crop.resize((new_w, new_h), Image.LANCZOS)
    _show(enlarged, f"Color target [{int(nx1)},{int(ny1)},{int(nx2)},{int(ny2)}]")

    full_color, full_conf = analyze_dominant_color(crop, label="Full crop color")
    center = _center_crop(crop)
    center_color, center_conf = analyze_dominant_color(center, label="Center crop color")

    if _confidence_rank(center_conf) >= _confidence_rank(full_conf):
        print(f"Selected center color: {center_color} ({center_conf})")
        return center_color, center_conf

    print(f"Selected full-crop color: {full_color} ({full_conf})")
    return full_color, full_conf
