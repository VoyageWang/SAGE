"""Deterministic component synthesis for candidate skill libraries.

This module turns mined training-side code patterns into small, conservative
helper modules under ``<skill>/components/``. It intentionally does not copy raw
trajectory code: generated helpers must be generic, importable, and compatible
with the orchestrator runtime where the SubAgent receives a PIL ``image``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import py_compile
import textwrap

from .operation_miner import OperationStats


@dataclass(frozen=True)
class ComponentBuildReport:
    skill: str
    path: str
    functions: list[str]
    reason: str

    def to_json(self) -> dict:
        return {
            "skill": self.skill,
            "path": self.path,
            "functions": self.functions,
            "reason": self.reason,
        }


def _write_python(path: Path, code: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(code).strip() + "\n")
    py_compile.compile(str(path), doraise=True)


def _append_component_contract(skill_md: Path, module: str, functions: list[str]) -> None:
    if not skill_md.exists():
        return
    text = skill_md.read_text()
    marker = "\n## Generated Components\n"
    if marker in text:
        text = text.split(marker, 1)[0].rstrip() + "\n"
    imports = ", ".join(functions)
    block = [
        marker.strip(),
        "",
        "The candidate generator added conservative helper functions mined from training-side tool patterns.",
        "Use them only when they directly match the subtask; otherwise write explicit code.",
        "",
        "```python",
        f"from components.{module} import {imports}",
        "```",
    ]
    skill_md.write_text(text.rstrip() + "\n\n" + "\n".join(block).rstrip() + "\n")


def _region_crop_read() -> tuple[str, list[str], str]:
    return (
        """
        from __future__ import annotations

        from typing import Tuple
        from PIL import Image, ImageEnhance
        import matplotlib.pyplot as plt


        def crop_bbox_1000(image: Image.Image, bbox: Tuple[float, float, float, float], margin: float = 0.02, min_size: int = 220) -> Image.Image:
            \"\"\"Crop a 0-1000 coordinate bbox from the original image and enlarge it for visual reading.\"\"\"
            w, h = image.size
            x1, y1, x2, y2 = bbox
            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1
            pad_x = (x2 - x1) * margin
            pad_y = (y2 - y1) * margin
            left = max(0, int((x1 - pad_x) / 1000 * w))
            top = max(0, int((y1 - pad_y) / 1000 * h))
            right = min(w, int((x2 + pad_x) / 1000 * w))
            bottom = min(h, int((y2 + pad_y) / 1000 * h))
            crop = image.crop((left, top, max(left + 1, right), max(top + 1, bottom)))
            scale = max(1, int(max(min_size / max(1, crop.size[0]), min_size / max(1, crop.size[1]))))
            return crop.resize((crop.size[0] * scale, crop.size[1] * scale), Image.Resampling.LANCZOS)


        def enhance_for_reading(crop: Image.Image, contrast: float = 1.6, sharpness: float = 1.4) -> Image.Image:
            \"\"\"Increase contrast and sharpness of a crop before visually reading text or fine detail.\"\"\"
            out = ImageEnhance.Contrast(crop.convert("RGB")).enhance(contrast)
            out = ImageEnhance.Sharpness(out).enhance(sharpness)
            return out


        def show_image(image: Image.Image, title: str = "") -> Image.Image:
            \"\"\"Display an image with matplotlib and return it unchanged.\"\"\"
            plt.figure(figsize=(8, 8))
            plt.imshow(image)
            plt.axis("off")
            if title:
                plt.title(title)
            plt.show()
            return image
        """,
        ["crop_bbox_1000", "enhance_for_reading", "show_image"],
        "crop/read code patterns",
    )


def _image_transform() -> tuple[str, list[str], str]:
    return (
        """
        from __future__ import annotations

        from PIL import Image, ImageOps
        import matplotlib.pyplot as plt


        def transform_candidates(image: Image.Image) -> dict[str, Image.Image]:
            \"\"\"Return common orientation candidates for rotated, mirrored, or flipped images.\"\"\"
            return {
                "original": image,
                "rot90": image.rotate(90, expand=True),
                "rot180": image.rotate(180, expand=True),
                "rot270": image.rotate(270, expand=True),
                "mirror": ImageOps.mirror(image),
                "flip": ImageOps.flip(image),
            }


        def show_candidates(candidates: dict[str, Image.Image], max_cols: int = 3) -> dict[str, Image.Image]:
            \"\"\"Display transform candidates in a compact grid for visual comparison.\"\"\"
            names = list(candidates)
            cols = max(1, min(max_cols, len(names)))
            rows = (len(names) + cols - 1) // cols
            plt.figure(figsize=(4 * cols, 4 * rows))
            for idx, name in enumerate(names, 1):
                plt.subplot(rows, cols, idx)
                plt.imshow(candidates[name])
                plt.title(name)
                plt.axis("off")
            plt.tight_layout()
            plt.show()
            return candidates
        """,
        ["transform_candidates", "show_candidates"],
        "rotation/flip/mirror code patterns",
    )


def _object_locator() -> tuple[str, list[str], str]:
    return (
        """
        from __future__ import annotations

        from typing import Iterable, Tuple
        from PIL import Image, ImageDraw
        import matplotlib.pyplot as plt


        def grid_bboxes(rows: int = 3, cols: int = 3) -> list[Tuple[int, int, int, int]]:
            \"\"\"Create 0-1000 coordinate grid cells for systematic visual search.\"\"\"
            boxes = []
            for r in range(rows):
                for c in range(cols):
                    boxes.append((int(c * 1000 / cols), int(r * 1000 / rows), int((c + 1) * 1000 / cols), int((r + 1) * 1000 / rows)))
            return boxes


        def crop_bbox_1000(image: Image.Image, bbox: Tuple[float, float, float, float]) -> Image.Image:
            \"\"\"Crop a 0-1000 coordinate bbox from the original image.\"\"\"
            w, h = image.size
            x1, y1, x2, y2 = bbox
            return image.crop((int(x1 / 1000 * w), int(y1 / 1000 * h), int(x2 / 1000 * w), int(y2 / 1000 * h)))


        def draw_bboxes_1000(image: Image.Image, bboxes: Iterable[Tuple[float, float, float, float]], color: str = "red") -> Image.Image:
            \"\"\"Draw 0-1000 coordinate boxes on a copy of the original image.\"\"\"
            out = image.copy().convert("RGB")
            w, h = out.size
            draw = ImageDraw.Draw(out)
            for bbox in bboxes:
                x1, y1, x2, y2 = bbox
                draw.rectangle((x1 / 1000 * w, y1 / 1000 * h, x2 / 1000 * w, y2 / 1000 * h), outline=color, width=max(2, w // 500))
            return out


        def show_image(image: Image.Image, title: str = "") -> Image.Image:
            \"\"\"Display an image with matplotlib and return it unchanged.\"\"\"
            plt.figure(figsize=(8, 8))
            plt.imshow(image)
            plt.axis("off")
            if title:
                plt.title(title)
            plt.show()
            return image
        """,
        ["grid_bboxes", "crop_bbox_1000", "draw_bboxes_1000", "show_image"],
        "localization/grid scan code patterns",
    )


def _spatial_reasoning() -> tuple[str, list[str], str]:
    return (
        """
        from __future__ import annotations

        from typing import Tuple


        def bbox_center(bbox: Tuple[float, float, float, float]) -> tuple[float, float]:
            \"\"\"Return the center point of a 0-1000 coordinate bbox.\"\"\"
            x1, y1, x2, y2 = bbox
            return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


        def compare_centers(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> dict[str, float | str]:
            \"\"\"Compare two 0-1000 bboxes by center displacement and coarse relation.\"\"\"
            ax, ay = bbox_center(a)
            bx, by = bbox_center(b)
            dx = ax - bx
            dy = ay - by
            horizontal = "left_of" if dx < 0 else "right_of"
            vertical = "above" if dy < 0 else "below"
            return {"dx": dx, "dy": dy, "horizontal": horizontal, "vertical": vertical}
        """,
        ["bbox_center", "compare_centers"],
        "coordinate comparison code patterns",
    )


def _math_reasoning() -> tuple[str, list[str], str]:
    return (
        """
        from __future__ import annotations

        from typing import Iterable


        def choose_closest_option(value: float, options: Iterable[float]) -> float:
            \"\"\"Return the numeric option closest to a computed visual value.\"\"\"
            opts = list(options)
            if not opts:
                raise ValueError("options must not be empty")
            return min(opts, key=lambda item: abs(float(item) - float(value)))


        def safe_ratio(numerator: float, denominator: float) -> float | None:
            \"\"\"Compute a ratio while returning None for zero denominators.\"\"\"
            if float(denominator) == 0.0:
                return None
            return float(numerator) / float(denominator)
        """,
        ["choose_closest_option", "safe_ratio"],
        "numeric computation code patterns",
    )


def _object_counting() -> tuple[str, list[str], str]:
    return (
        """
        from __future__ import annotations

        from typing import Iterable, Tuple


        def bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
            \"\"\"Compute IoU between two 0-1000 coordinate bboxes for deduplication.\"\"\"
            ax1, ay1, ax2, ay2 = a
            bx1, by1, bx2, by2 = b
            ix1, iy1 = max(ax1, bx1), max(ay1, by1)
            ix2, iy2 = min(ax2, bx2), min(ay2, by2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
            area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            denom = area_a + area_b - inter
            return inter / denom if denom else 0.0


        def dedupe_bboxes(bboxes: Iterable[Tuple[float, float, float, float]], iou_threshold: float = 0.5) -> list[Tuple[float, float, float, float]]:
            \"\"\"Deduplicate candidate object boxes with a simple IoU threshold.\"\"\"
            kept = []
            for box in bboxes:
                if all(bbox_iou(box, old) < iou_threshold for old in kept):
                    kept.append(box)
            return kept
        """,
        ["bbox_iou", "dedupe_bboxes"],
        "counting/deduplication code patterns",
    )


_TEMPLATES = {
    "region_crop_read": _region_crop_read,
    "image_transform": _image_transform,
    "object_locator": _object_locator,
    "spatial_reasoning": _spatial_reasoning,
    "math_reasoning": _math_reasoning,
    "object_counting": _object_counting,
}


def should_synthesize_component(stats: OperationStats) -> bool:
    """Return whether stats contain enough tool/code signal for a helper."""

    if stats.name not in _TEMPLATES:
        return False
    if stats.code_ops:
        return True
    return stats.actions.get("tool_call", 0) >= 2 or stats.actions.get("code_interpreter", 0) >= 2


def synthesize_components(
    operation_stats: dict[str, OperationStats],
    skill_library: str | Path,
    *,
    overwrite: bool = False,
) -> list[ComponentBuildReport]:
    """Write generated helper components for operations with repeated code signal."""

    root = Path(skill_library)
    reports: list[ComponentBuildReport] = []
    for name, stats in sorted(operation_stats.items()):
        if not should_synthesize_component(stats):
            continue
        template_fn = _TEMPLATES.get(name)
        if not template_fn:
            continue
        code, functions, reason = template_fn()
        component_path = root / name / "components" / "generated_helpers.py"
        if component_path.exists() and not overwrite:
            continue
        _write_python(component_path, code)
        _append_component_contract(root / name / "SKILL.md", "generated_helpers", functions)
        reports.append(ComponentBuildReport(name, str(component_path), functions, reason))
    return reports
