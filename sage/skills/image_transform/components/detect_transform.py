"""Detect the type of image transformation by analyzing visual cues.

All functions print results and display images so the model can see them.
"""

from PIL import Image
import numpy as np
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


# Ordered list of transforms to try if detection is uncertain
TRANSFORM_PRIORITY = [
    "rotate_180",
    "flip_horizontal",
    "flip_vertical",
    "rotate_180_flip_horizontal",
    "rotate_180_flip_vertical",
    "rotate_90",
    "rotate_270",
    "rotate_90_flip_horizontal",
    "rotate_90_flip_vertical",
    "rotate_270_flip_horizontal",
    "rotate_270_flip_vertical",
]


def detect_transform_type(image: Image.Image) -> str:
    """Analyze an image to detect if it has been transformed.

    Uses edge energy distribution across quadrants as a heuristic.
    Most text-heavy content has more energy at the top; if bottom
    has significantly more, the image may be flipped.

    Args:
        image: The potentially transformed image

    Returns:
        One of: 'none', 'rotate_90', 'rotate_180', 'rotate_270',
                'flip_horizontal', 'flip_vertical'
        Also prints the analysis and displays the image.
    """
    arr = np.array(image.convert("L"))
    h, w = arr.shape

    mid_h, mid_w = h // 2, w // 2
    quadrants = {
        "top_left": arr[:mid_h, :mid_w],
        "top_right": arr[:mid_h, mid_w:],
        "bottom_left": arr[mid_h:, :mid_w],
        "bottom_right": arr[mid_h:, mid_w:],
    }

    energies = {}
    for name, q in quadrants.items():
        gx = np.diff(q.astype(float), axis=1)
        gy = np.diff(q.astype(float), axis=0)
        energies[name] = float(np.mean(gx ** 2) + np.mean(gy ** 2))

    top = energies["top_left"] + energies["top_right"]
    bottom = energies["bottom_left"] + energies["bottom_right"]
    left = energies["top_left"] + energies["bottom_left"]
    right = energies["top_right"] + energies["bottom_right"]

    print(f"Edge energy — top: {top:.1f}, bottom: {bottom:.1f}, left: {left:.1f}, right: {right:.1f}")

    result = "none"
    if bottom > top * 1.5:
        result = "rotate_180"
    elif right > left * 2.0:
        result = "flip_horizontal"

    print(f"Detected transform: {result}")
    _show(image, f"Detected: {result}")
    return result
