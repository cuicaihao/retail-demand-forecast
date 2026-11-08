"""Helpers for normalizing publication plot exports."""

from __future__ import annotations

from pathlib import Path

from PIL import Image


def normalize_image_width(image_path: Path, target_width: int = 1600) -> None:
    """Resize a PNG/WebP to a fixed width while preserving aspect ratio."""
    with Image.open(image_path) as image:
        source_width, source_height = image.size
        image_format = image.format
        dpi = image.info.get("dpi")
        if source_width == target_width:
            return
        target_height = round(source_height * target_width / source_width)
        resized = image.resize(
            (target_width, target_height),
            resample=Image.Resampling.LANCZOS,
        )

    if image_format == "PNG":
        save_options = {"format": "PNG"}
        if dpi:
            save_options["dpi"] = dpi
        resized.save(image_path, **save_options)
    elif image_format == "WEBP":
        resized.save(image_path, format="WEBP", quality=95, method=6)
    else:
        raise ValueError(f"Unsupported publication image format: {image_format}")
