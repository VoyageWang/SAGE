"""Grid-based visual search for locating objects in high-resolution images.

All coordinates use 0-1000 normalized system (matching Qwen3-VL training).
All printed output uses 0-1000 coords for training-consistent trajectories.
"""

from PIL import Image, ImageDraw
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt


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


def _to_pixels(image: Image.Image, x1, y1, x2, y2):
    w, h = image.size
    return int(x1 / 1000 * w), int(y1 / 1000 * h), int(x2 / 1000 * w), int(y2 / 1000 * h)


def _to_norm(image: Image.Image, px1, py1, px2, py2):
    w, h = image.size
    return round(px1 / w * 1000), round(py1 / h * 1000), round(px2 / w * 1000), round(py2 / h * 1000)


def _clamp(val, lo, hi):
    return max(lo, min(hi, val))


def grid_scan(
    image: Image.Image,
    grid_size: int = 3,
    overlap: float = 0.1,
) -> List[Image.Image]:
    """Divide image into grid tiles with overlap and display all in one figure.

    Args:
        image: Source image
        grid_size: Number of tiles per axis (3 = 9 tiles)
        overlap: Overlap fraction between adjacent tiles (0.1 = 10%)

    Returns:
        List of cropped tile images (also displayed with grid indices)
    """
    w, h = image.size
    tile_w = w / grid_size
    tile_h = h / grid_size
    ow = int(tile_w * overlap)
    oh = int(tile_h * overlap)

    tiles = []
    fig, axes = plt.subplots(grid_size, grid_size,
                             figsize=(3 * grid_size, 3 * grid_size))
    if grid_size == 1:
        axes = [[axes]]

    for row in range(grid_size):
        for col in range(grid_size):
            px1 = max(0, int(col * tile_w) - ow)
            py1 = max(0, int(row * tile_h) - oh)
            px2 = min(w, int((col + 1) * tile_w) + ow)
            py2 = min(h, int((row + 1) * tile_h) + oh)
            tile = image.crop((px1, py1, px2, py2))
            idx = row * grid_size + col
            nx1, ny1, nx2, ny2 = _to_norm(image, px1, py1, px2, py2)
            tile.info["tile_index"] = idx
            tile.info["bbox_1000"] = (nx1, ny1, nx2, ny2)
            tiles.append(tile)

            axes[row][col].imshow(tile)
            axes[row][col].set_title(f"Tile {idx} [{nx1},{ny1},{nx2},{ny2}]", fontsize=8)
            axes[row][col].axis('off')

    plt.suptitle(f"Grid scan: {grid_size}x{grid_size} ({len(tiles)} tiles)", fontsize=10)
    plt.tight_layout()
    plt.show()
    plt.close()

    print(f"Grid scan: {grid_size}x{grid_size} = {len(tiles)} tiles, overlap={overlap}")
    for tile in tiles:
        print(f"Tile {tile.info['tile_index']}: bbox_1000={tile.info['bbox_1000']}")
    return tiles


def grid_scan_with_bboxes(
    image: Image.Image,
    grid_size: int = 3,
    overlap: float = 0.15,
) -> List[Dict[str, object]]:
    """Grid scan that returns tile metadata explicitly.

    This is safer than relying on memory of the displayed figure: each result
    contains the tile index, 0-1000 bbox, and cropped PIL image.
    """
    tiles = grid_scan(image, grid_size=grid_size, overlap=overlap)
    results: List[Dict[str, object]] = []
    for tile in tiles:
        results.append({
            "index": tile.info.get("tile_index"),
            "bbox": tile.info.get("bbox_1000"),
            "image": tile,
        })
    return results


def crop_bbox(
    image: Image.Image,
    bbox: Tuple[float, float, float, float],
    title: str = "Crop",
) -> Image.Image:
    """Crop an explicit 0-1000 bbox and display it.

    Prefer this when you know a tile bbox from grid_scan_with_bboxes.
    """
    x1, y1, x2, y2 = bbox
    px1, py1, px2, py2 = _to_pixels(image, x1, y1, x2, y2)
    crop = image.crop((px1, py1, px2, py2))
    nx1, ny1, nx2, ny2 = _to_norm(image, px1, py1, px2, py2)
    crop.info["bbox_1000"] = (nx1, ny1, nx2, ny2)
    print(f"{title}: bbox_1000=[{nx1},{ny1},{nx2},{ny2}], pixels={crop.size}")
    _show(crop, f"{title} [{nx1},{ny1},{nx2},{ny2}]")
    return crop


def show_candidate_boxes(
    image: Image.Image,
    boxes: List[Tuple[float, float, float, float]],
    labels: List[str] = None,
) -> Image.Image:
    """Overlay candidate boxes on the original image for verification."""
    vis = image.copy()
    draw = ImageDraw.Draw(vis)
    labels = labels or [f"cand_{i+1}" for i in range(len(boxes))]
    colors = ["red", "blue", "lime", "orange", "cyan", "magenta", "yellow"]
    for i, bbox in enumerate(boxes):
        px = _to_pixels(image, *bbox)
        color = colors[i % len(colors)]
        draw.rectangle(px, outline=color, width=4)
        draw.text((px[0], max(0, px[1] - 18)), labels[i], fill=color)
        print(f"{labels[i]}: bbox_1000={tuple(round(v) for v in bbox)}")
    _show(vis, "Candidate boxes")
    return vis


def crop_region(
    image: Image.Image,
    cx: float, cy: float,
    size: float = 300,
) -> Image.Image:
    """Crop a square-ish region around a center point. Coords in 0-1000.

    Args:
        image: Source image
        cx, cy: Center point in 0-1000 normalized coordinates
        size: Region size in 0-1000 units (width and height)

    Returns:
        Cropped PIL.Image (also displayed automatically)
    """
    half = size / 2
    x1 = _clamp(cx - half, 0, 1000)
    y1 = _clamp(cy - half, 0, 1000)
    x2 = _clamp(cx + half, 0, 1000)
    y2 = _clamp(cy + half, 0, 1000)

    px1, py1, px2, py2 = _to_pixels(image, x1, y1, x2, y2)
    crop = image.crop((px1, py1, px2, py2))
    nx1, ny1, nx2, ny2 = _to_norm(image, px1, py1, px2, py2)
    print(f"Crop region center=[{cx:.0f},{cy:.0f}] size={size:.0f} -> [{nx1},{ny1},{nx2},{ny2}], pixels: {crop.size}")
    _show(crop, f"Region [{nx1},{ny1},{nx2},{ny2}]")
    return crop


def refine_crop(
    image: Image.Image,
    x1: float, y1: float, x2: float, y2: float,
    margin: float = 0.1,
) -> Image.Image:
    """Tight crop with small margin. Coords in 0-1000.

    Args:
        image: Source image
        x1, y1, x2, y2: Bounding box in 0-1000 normalized coordinates
        margin: Extra margin as fraction of box size

    Returns:
        Cropped PIL.Image (also displayed automatically)
    """
    bw = x2 - x1
    bh = y2 - y1
    mx = bw * margin
    my = bh * margin
    nx1 = _clamp(x1 - mx, 0, 1000)
    ny1 = _clamp(y1 - my, 0, 1000)
    nx2 = _clamp(x2 + mx, 0, 1000)
    ny2 = _clamp(y2 + my, 0, 1000)

    px1, py1, px2, py2 = _to_pixels(image, nx1, ny1, nx2, ny2)
    crop = image.crop((px1, py1, px2, py2))
    rnx1, rny1, rnx2, rny2 = _to_norm(image, px1, py1, px2, py2)
    print(f"Refined crop [{rnx1},{rny1},{rnx2},{rny2}], size: {crop.size}")
    _show(crop, f"Refined [{rnx1},{rny1},{rnx2},{rny2}]")
    return crop
