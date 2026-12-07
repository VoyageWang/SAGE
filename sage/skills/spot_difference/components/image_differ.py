"""Image differ: compare two images to find and highlight differences."""

import numpy as np
from PIL import Image, ImageDraw


def align_images(img1, img2):
    """Resize img2 to match img1 dimensions if they differ.

    Args:
        img1: PIL.Image - reference image
        img2: PIL.Image - comparison image

    Returns:
        tuple: (img1, img2) with matching dimensions
    """
    if img1.size != img2.size:
        img2 = img2.resize(img1.size, Image.LANCZOS)
        print(f"Resized img2 to match img1: {img1.size}")
    return img1, img2


def compute_diff_map(img1, img2, threshold=30):
    """Compute pixel-level difference map between two images.

    Args:
        img1: PIL.Image - first image
        img2: PIL.Image - second image
        threshold: int - minimum per-channel difference to count as changed

    Returns:
        numpy array (H, W) binary mask: 1 = different, 0 = same
    """
    img1, img2 = align_images(img1, img2)
    arr1 = np.array(img1.convert("RGB")).astype(np.float32)
    arr2 = np.array(img2.convert("RGB")).astype(np.float32)

    diff = np.abs(arr1 - arr2)
    # A pixel is "different" if any channel differs by more than threshold
    diff_mask = (diff.max(axis=2) > threshold).astype(np.uint8)

    total_pixels = diff_mask.size
    diff_pixels = diff_mask.sum()
    print(f"Diff map: {diff_pixels}/{total_pixels} pixels differ ({diff_pixels/total_pixels*100:.1f}%)")
    return diff_mask


def find_diff_regions(diff_mask, min_area=100):
    """Find connected regions of differences using flood fill.

    Args:
        diff_mask: numpy array (H, W) - binary difference mask
        min_area: int - minimum pixel area to count as a region

    Returns:
        list of dict: [{'bbox': (x1,y1,x2,y2), 'area': int, 'center': (cx,cy)}]
    """
    h, w = diff_mask.shape
    visited = np.zeros_like(diff_mask, dtype=bool)
    regions = []

    from collections import deque

    for y in range(h):
        for x in range(w):
            if diff_mask[y, x] == 1 and not visited[y, x]:
                # BFS flood fill
                queue = deque([(y, x)])
                visited[y, x] = True
                pixels = []

                while queue:
                    cy, cx = queue.popleft()
                    pixels.append((cy, cx))

                    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and diff_mask[ny, nx] == 1:
                            visited[ny, nx] = True
                            queue.append((ny, nx))

                if len(pixels) >= min_area:
                    ys = [p[0] for p in pixels]
                    xs = [p[1] for p in pixels]
                    regions.append({
                        "bbox": (min(xs), min(ys), max(xs), max(ys)),
                        "area": len(pixels),
                        "center": (int(np.mean(xs)), int(np.mean(ys))),
                    })

    regions.sort(key=lambda r: r["area"], reverse=True)
    print(f"Found {len(regions)} difference regions (min_area={min_area})")
    return regions


def highlight_differences(image, regions, color=(255, 0, 0), width=3):
    """Draw bounding boxes around difference regions on the image.

    Args:
        image: PIL.Image - base image to annotate
        regions: list of dict from find_diff_regions
        color: tuple (R, G, B) - box color
        width: int - line width

    Returns:
        PIL.Image: annotated image with highlighted regions
    """
    img = image.copy()
    draw = ImageDraw.Draw(img)

    for i, region in enumerate(regions):
        x1, y1, x2, y2 = region["bbox"]
        # Add padding
        pad = 5
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(img.width, x2 + pad), min(img.height, y2 + pad)

        for w_offset in range(width):
            draw.rectangle([x1 + w_offset, y1 + w_offset, x2 - w_offset, y2 - w_offset], outline=color)

        # Label
        draw.text((x1, y1 - 12), f"#{i+1}", fill=color)

    print(f"Highlighted {len(regions)} regions")
    return img


def create_diff_visualization(img1, img2, threshold=30):
    """Create a side-by-side visualization showing differences.

    Args:
        img1: PIL.Image - first image
        img2: PIL.Image - second image
        threshold: int - difference threshold

    Returns:
        PIL.Image: side-by-side comparison with differences highlighted
    """
    img1, img2 = align_images(img1, img2)
    diff_mask = compute_diff_map(img1, img2, threshold)
    regions = find_diff_regions(diff_mask)

    highlighted1 = highlight_differences(img1, regions, color=(255, 0, 0))
    highlighted2 = highlight_differences(img2, regions, color=(0, 255, 0))

    # Side by side
    w, h = img1.size
    combined = Image.new("RGB", (w * 2 + 10, h), (128, 128, 128))
    combined.paste(highlighted1, (0, 0))
    combined.paste(highlighted2, (w + 10, 0))

    return combined
