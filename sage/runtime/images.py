"""Prepare the image bytes seen by the conference models.

The SAGE authors reorganized the verl-derived resize and resampling logic for
this release. The upstream copyright and license are in THIRD_PARTY_NOTICES.md.
"""

import base64
import io
import math

from PIL import Image


def estimate_tokens(text: str) -> int:
    """Estimate the text budget at one token per four characters."""
    return len(text) // 4


def _resize_to_area(image: Image.Image, pixels: int, resample: Image.Resampling) -> Image.Image:
    scale = math.sqrt(pixels / (image.width * image.height))
    return image.resize((int(image.width * scale), int(image.height * scale)), resample)


def process_image(
    image: Image.Image, max_pixels: int = 2_000_000, min_pixels: int = 40_000, use_lanczos: bool = True,
) -> Image.Image:
    """Apply the reference evaluator's verl-derived image sizing, then convert to RGB.

    Resample after each constraint. Combining these passes into a single resize
    can produce the same dimensions with different pixels in the model input.
    """
    resample = Image.Resampling.LANCZOS if use_lanczos else Image.Resampling.NEAREST
    if image.width * image.height > max_pixels:
        image = _resize_to_area(image, max_pixels, resample)
    if image.width * image.height < min_pixels:
        image = _resize_to_area(image, min_pixels, resample)

    short_side = min(image.size)
    if short_side < 28:
        scale = 28 / short_side
        # The reference evaluator adds a pixel to both dimensions, even at an integer scale.
        size = (int(image.width * scale + 1), int(image.height * scale + 1))
        image = image.resize(size, resample)

    # At 200:1, widen the short dimension to bring the aspect ratio below 190:1.
    if image.width / image.height >= 200:
        image = image.resize((image.width, int(image.width / 190 + 1)), resample)
    if image.height / image.width >= 200:
        image = image.resize((int(image.height / 190 + 1), image.height), resample)
    return image if image.mode == "RGB" else image.convert("RGB")


def pil_to_base64_data_uri(
    pil_img: Image.Image, max_pixels: int = 2_000_000, min_pixels: int = 40_000, quality: int = 85,
) -> str:
    """Encode a model input as JPEG, compositing RGBA on white before resampling."""
    if pil_img.mode == "RGBA":
        background = Image.new("RGB", pil_img.size, "white")
        background.paste(pil_img, mask=pil_img.getchannel("A"))
        pil_img = background

    image = process_image(pil_img, max_pixels=max_pixels, min_pixels=min_pixels)
    with io.BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=quality)
        payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"
