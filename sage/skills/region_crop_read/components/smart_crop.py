"""Smart cropping with mandatory size-adaptive enlargement.

All functions return PIL.Image objects, NOT text. After calling these functions,
visually read the text from the displayed output image.

IMPORTANT: Always pass the ORIGINAL `image` variable, never a previous crop.
The 0-1000 coordinates are calibrated to the original image dimensions.

All coordinates use 0-1000 normalized system (matching Qwen3-VL training).
"""

from PIL import Image
from typing import Tuple
import matplotlib.pyplot as plt


MAX_TOOL_OUTPUT_PIXELS = 2_000_000
MAX_FIGURE_WIDTH_INCH = 20
MAX_FIGURE_HEIGHT_INCH = 20


def _fit_size_to_pixel_budget(width: int, height: int, max_pixels: int = MAX_TOOL_OUTPUT_PIXELS):
    """Return a size that will not exceed the downstream visual input budget."""
    if width * height <= max_pixels:
        return width, height, 1.0
    scale = (max_pixels / (width * height)) ** 0.5
    return max(1, int(width * scale)), max(1, int(height * scale)), scale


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


def _to_norm(image: Image.Image, px1, py1, px2, py2):
    w, h = image.size
    return round(px1 / w * 1000), round(py1 / h * 1000), round(px2 / w * 1000), round(py2 / h * 1000)


def _clamp(val, lo, hi):
    return max(lo, min(hi, val))


def _get_enlarge_factor(crop: Image.Image) -> int:
    """Determine enlargement factor based on crop's smaller dimension."""
    min_dim = min(crop.width, crop.height)
    if min_dim < 400:
        return 10
    elif min_dim < 600:
        return 5
    elif min_dim < 1000:
        return 3
    else:
        return 2


def auto_enlarge(crop: Image.Image, min_factor: int = 2) -> Image.Image:
    """Enlarge a crop using size-adaptive factor. Always enlarges.

    Args:
        crop: The cropped image to enlarge
        min_factor: Minimum enlargement factor (default 2)

    Returns:
        Enlarged PIL.Image (also displayed automatically)
    """
    factor = max(min_factor, _get_enlarge_factor(crop))
    new_w = crop.width * factor
    new_h = crop.height * factor
    requested_w, requested_h = new_w, new_h
    new_w, new_h, scale = _fit_size_to_pixel_budget(new_w, new_h)

    result = crop.resize((new_w, new_h), Image.LANCZOS)
    if scale < 1.0:
        effective = new_w / crop.width
        print(
            f"Enlarged target {factor}x capped to {effective:.1f}x "
            f"by {MAX_TOOL_OUTPUT_PIXELS:,}px budget: {crop.size} -> {result.size} "
            f"(requested {requested_w}x{requested_h})"
        )
    else:
        print(f"Enlarged {factor}x: {crop.size} -> {result.size}")
    _show(result, f"Enlarged {factor}x")
    return result


def progressive_crop(
    image: Image.Image,
    x1: float, y1: float, x2: float, y2: float,
    margin_ratio: float = 0.25,
) -> Image.Image:
    """Crop a region with margin and display the result.

    IMPORTANT: `image` must be the ORIGINAL image, not a previous crop.
    The 0-1000 coordinates are calibrated to the original image dimensions.

    Args:
        image: Source image
        x1, y1, x2, y2: Bounding box in 0-1000 normalized coordinates
        margin_ratio: Extra margin as fraction of box size (default 25%)

    Returns:
        Cropped PIL.Image (also displayed automatically)
    """
    px1, py1, px2, py2 = _to_pixels(image, x1, y1, x2, y2)
    w, h = image.size
    bw, bh = px2 - px1, py2 - py1
    mx, my = int(bw * margin_ratio), int(bh * margin_ratio)

    cx1 = max(0, px1 - mx)
    cy1 = max(0, py1 - my)
    cx2 = min(w, px2 + mx)
    cy2 = min(h, py2 + my)

    crop = image.crop((cx1, cy1, cx2, cy2))
    nx1, ny1, nx2, ny2 = _to_norm(image, cx1, cy1, cx2, cy2)
    print(f"Cropped region [{nx1},{ny1},{nx2},{ny2}], size: {crop.size}")
    _show(crop, f"Crop [{nx1},{ny1},{nx2},{ny2}]")
    return crop


def crop_and_enlarge(
    image: Image.Image,
    bbox: Tuple[float, float, float, float],
    margin: float = 0.05,
    min_enlarge: int = 2,
) -> Image.Image:
    """Crop a region, then ALWAYS enlarge it for readability.

    IMPORTANT: `image` must be the ORIGINAL image, not a previous crop or enlarged result.
    The 0-1000 coordinates are calibrated to the original image dimensions.
    After calling this function, READ the text from the returned enlarged image.
    Do NOT pass the result back into another crop function.

    Args:
        image: Source image
        bbox: (x1, y1, x2, y2) in 0-1000 normalized coordinates
        margin: Extra margin as fraction of box size
        min_enlarge: Minimum enlargement factor

    Returns:
        Enlarged cropped PIL.Image (displayed automatically at each stage)
    """
    x1, y1, x2, y2 = bbox
    crop = progressive_crop(image, x1, y1, x2, y2, margin_ratio=margin)
    enlarged = auto_enlarge(crop, min_factor=min_enlarge)
    return enlarged


def center_size_to_bbox(
    cx: float, cy: float, width: float, height: float
) -> Tuple[float, float, float, float]:
    """Convert (center_x, center_y, width, height) to (x1, y1, x2, y2). All in 0-1000 coords."""
    return (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)
