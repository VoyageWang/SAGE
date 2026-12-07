"""Apply inverse transformations to restore original image orientation.

All functions display results so the model can see the restored image.
"""

from PIL import Image, ImageOps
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


def apply_inverse_transform(image: Image.Image, transform_type: str) -> Image.Image:
    """Apply the inverse of a detected transformation to restore the original.

    Args:
        image: The transformed image
        transform_type: One of 'rotate_90', 'rotate_180', 'rotate_270',
                        'flip_horizontal', 'flip_vertical',
                        'rotate_180_flip_horizontal',
                        'rotate_180_flip_vertical',
                        'rotate_90_flip_horizontal',
                        'rotate_90_flip_vertical',
                        'rotate_270_flip_horizontal',
                        'rotate_270_flip_vertical', 'none'

    Returns:
        The restored image (also displayed automatically)
    """
    ops = {
        "rotate_90": lambda img: img.rotate(270, expand=True),
        "rotate_180": lambda img: img.rotate(180, expand=True),
        "rotate_270": lambda img: img.rotate(90, expand=True),
        "flip_horizontal": lambda img: ImageOps.mirror(img),
        "flip_vertical": lambda img: ImageOps.flip(img),
        "rotate_180_flip_horizontal": lambda img: ImageOps.mirror(img).rotate(180, expand=True),
        "rotate_180_flip_vertical": lambda img: ImageOps.flip(img).rotate(180, expand=True),
        "rotate_90_flip_horizontal": lambda img: ImageOps.mirror(img).rotate(270, expand=True),
        "rotate_90_flip_vertical": lambda img: ImageOps.flip(img).rotate(270, expand=True),
        "rotate_270_flip_horizontal": lambda img: ImageOps.mirror(img).rotate(90, expand=True),
        "rotate_270_flip_vertical": lambda img: ImageOps.flip(img).rotate(90, expand=True),
        "none": lambda img: img,
    }
    fn = ops.get(transform_type)
    if fn is None:
        print(f"Unknown transform type: {transform_type}, returning original")
        return image

    result = fn(image)
    print(f"Applied inverse of '{transform_type}', result size: {result.size}")
    _show(result, f"Restored (inverse of {transform_type})")
    return result


def try_all_transforms(image: Image.Image):
    """Generator that yields (transform_name, restored_image) for each candidate.

    Ordered by likelihood. Each result is displayed automatically.
    """
    from .detect_transform import TRANSFORM_PRIORITY

    for t in TRANSFORM_PRIORITY:
        restored = apply_inverse_transform(image, t)
        yield t, restored


def show_transform_candidates(image: Image.Image) -> dict:
    """Display common transform candidates in one grid and return them by name.

    Use this when text remains mirrored/backwards after a simple rotation, or
    when the correct orientation is uncertain. Inspect the displayed grid,
    choose the candidate whose text is most readable, then crop/read from that
    returned image variable.
    """
    candidates = {
        "none": image,
        "rotate_90": image.rotate(270, expand=True),
        "rotate_180": image.rotate(180, expand=True),
        "rotate_270": image.rotate(90, expand=True),
        "flip_horizontal": ImageOps.mirror(image),
        "flip_vertical": ImageOps.flip(image),
        "rotate_180_flip_horizontal": ImageOps.mirror(image).rotate(180, expand=True),
        "rotate_180_flip_vertical": ImageOps.flip(image).rotate(180, expand=True),
        "rotate_90_flip_horizontal": ImageOps.mirror(image).rotate(270, expand=True),
        "rotate_90_flip_vertical": ImageOps.flip(image).rotate(270, expand=True),
        "rotate_270_flip_horizontal": ImageOps.mirror(image).rotate(90, expand=True),
        "rotate_270_flip_vertical": ImageOps.flip(image).rotate(90, expand=True),
    }

    fig, axes = plt.subplots(3, 4, figsize=(20, 14))
    for ax, (name, img) in zip(axes.ravel(), candidates.items()):
        ax.imshow(img)
        ax.set_title(name, fontsize=11)
        ax.axis("off")
    plt.tight_layout()
    plt.show()
    plt.close(fig)

    print("Displayed transform candidates. Choose the one with readable, non-mirrored text.")
    return candidates
