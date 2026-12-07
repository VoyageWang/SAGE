"""Crop, enlarge, and display image regions for visual text reading.

These functions do NOT perform OCR — they crop and enlarge regions so that
YOU (the model) can visually read the text from the displayed image.
After calling these functions, look at the output image and read the text yourself.

All coordinates use 0-1000 normalized system (matching Qwen3-VL training).
"""

from PIL import Image
from typing import Tuple
import matplotlib.pyplot as plt
import numpy as np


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
    """Display image via matplotlib so code_interpreter captures it."""
    if img.width * img.height > MAX_TOOL_OUTPUT_PIXELS:
        new_w, new_h, _ = _fit_size_to_pixel_budget(img.width, img.height)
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


def _get_enlarge_factor(crop: Image.Image) -> int:
    """Size-adaptive enlargement factor based on crop's smaller dimension."""
    min_dim = min(crop.width, crop.height)
    if min_dim < 400:
        return 10
    elif min_dim < 600:
        return 5
    elif min_dim < 1000:
        return 3
    else:
        return 2


def _text_likelihood(crop: Image.Image) -> Tuple[str, float, float]:
    """Estimate whether a crop likely contains readable text-like structure."""
    arr = np.asarray(crop.convert("L"), dtype=np.float32)
    if arr.size == 0:
        return ("low", 0.0, 0.0)

    contrast = float(arr.std())
    gx = float(np.abs(np.diff(arr, axis=1)).mean()) if arr.shape[1] > 1 else 0.0
    gy = float(np.abs(np.diff(arr, axis=0)).mean()) if arr.shape[0] > 1 else 0.0
    edge_strength = (gx + gy) / 2.0

    if contrast < 12 or edge_strength < 6:
        level = "low"
    elif contrast < 22 or edge_strength < 11:
        level = "medium"
    else:
        level = "high"
    return (level, contrast, edge_strength)


def zoom_and_show(
    image: Image.Image,
    bbox: Tuple[float, float, float, float],
    margin: float = 0.05,
) -> Image.Image:
    """Crop a region from the ORIGINAL image, auto-enlarge, and display it.

    This does NOT return text — it returns the enlarged image.
    After calling this, visually read the text from the displayed output.

    IMPORTANT: `image` must be the original image, not a previous crop.

    Args:
        image: The ORIGINAL source image (use `image` variable)
        bbox: (x1, y1, x2, y2) in 0-1000 normalized coordinates
        margin: Extra margin as fraction of box size (default 5%)

    Returns:
        Enlarged PIL.Image (also displayed automatically)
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

    if crop.width < 1 or crop.height < 1:
        print(f"Invalid crop region, returning original")
        return image

    rnx1, rny1, rnx2, rny2 = _to_norm(image, px1, py1, px2, py2)
    print(f"Cropped [{rnx1},{rny1},{rnx2},{rny2}], size: {crop.size}")
    likelihood, contrast, edge_strength = _text_likelihood(crop)
    print(
        f"Text-likelihood: {likelihood} "
        f"(contrast={contrast:.1f}, edge={edge_strength:.1f})"
    )

    # Always enlarge with size-adaptive factor
    factor = _get_enlarge_factor(crop)
    new_w = crop.width * factor
    new_h = crop.height * factor
    requested_w, requested_h = new_w, new_h
    new_w, new_h, scale = _fit_size_to_pixel_budget(new_w, new_h)
    enlarged = crop.resize((new_w, new_h), Image.LANCZOS)
    if scale < 1.0:
        effective = new_w / crop.width
        print(
            f"Enlarged target {factor}x capped to {effective:.1f}x "
            f"by {MAX_TOOL_OUTPUT_PIXELS:,}px budget: {crop.size} -> {enlarged.size} "
            f"(requested {requested_w}x{requested_h})"
        )
    else:
        print(f"Enlarged {factor}x: {crop.size} -> {enlarged.size}")

    _show(enlarged, f"Enlarged [{rnx1},{rny1},{rnx2},{rny2}]")
    return enlarged


def two_stage_zoom(
    image: Image.Image,
    bbox: Tuple[float, float, float, float],
) -> Image.Image:
    """Two-stage crop: broad (30% margin) then tight (5% margin) + enlarge.

    Use this when you're not sure about exact coordinates — the broad crop
    lets you verify the target is there, then the tight crop focuses on it.

    IMPORTANT: `image` must be the original image, not a previous crop.

    Args:
        image: The ORIGINAL source image (use `image` variable)
        bbox: (x1, y1, x2, y2) in 0-1000 normalized coordinates

    Returns:
        Final enlarged PIL.Image (also displayed at each stage)
    """
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1

    # Stage 1: broad crop (30% margin) for verification
    mx1, my1 = bw * 0.3, bh * 0.3
    bx1 = max(0, x1 - mx1)
    by1 = max(0, y1 - my1)
    bx2 = min(1000, x2 + mx1)
    by2 = min(1000, y2 + my1)
    bpx1, bpy1, bpx2, bpy2 = _to_pixels(image, bx1, by1, bx2, by2)
    broad = image.crop((bpx1, bpy1, bpx2, bpy2))
    bnx1, bny1, bnx2, bny2 = _to_norm(image, bpx1, bpy1, bpx2, bpy2)
    print(f"Broad crop [{bnx1},{bny1},{bnx2},{bny2}], size: {broad.size}")
    _show(broad, f"Broad [{bnx1},{bny1},{bnx2},{bny2}]")

    # Stage 2: tight crop (5% margin) + enlarge
    return zoom_and_show(image, bbox, margin=0.05)
