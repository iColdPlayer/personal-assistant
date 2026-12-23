from __future__ import annotations

import base64
import io
from functools import lru_cache
from pathlib import Path

from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
MAX_IMAGE_DIM = 1600


@lru_cache(maxsize=32)
def _encode_cached(
    path_str: str, mtime: float, max_dim: int
) -> tuple[bytes, str] | None:
    path = Path(path_str)
    try:
        with Image.open(path) as source:
            if getattr(source, "is_animated", False):
                source.seek(0)
            frame = source.copy()
            source_format = (source.format or "").upper()
    except Exception:
        return None

    if source_format == "JPEG":
        output_format = "JPEG"
        mime_type = "image/jpeg"
        if frame.mode not in ("RGB", "L"):
            frame = frame.convert("RGB")
    else:
        output_format = "PNG"
        mime_type = "image/png"
        if frame.mode == "P":
            frame = frame.convert("RGBA")
        elif frame.mode not in ("RGB", "RGBA", "L", "LA"):
            frame = frame.convert("RGB")

    frame.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    if output_format == "JPEG":
        frame.save(buffer, format="JPEG", quality=85, optimize=True)
    else:
        frame.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue(), mime_type


def encode_image_for_model(
    path: Path, max_dim: int = MAX_IMAGE_DIM
) -> tuple[bytes, str] | None:
    """Return (image_bytes, mime_type), downscaled and normalized for vision models."""
    try:
        resolved = path.resolve()
        mtime = path.stat().st_mtime
    except OSError:
        return None
    return _encode_cached(str(resolved), mtime, max_dim)


def image_content_block(path: Path) -> dict[str, str] | None:
    """Return a LangChain/Gemini-compatible base64 image content block."""
    encoded = encode_image_for_model(path)
    if encoded is None:
        return None
    data, mime_type = encoded
    return {
        "type": "image",
        "source_type": "base64",
        "data": base64.b64encode(data).decode("ascii"),
        "mime_type": mime_type,
    }


def pil_image_content_block(
    image: Image.Image, max_dim: int = MAX_IMAGE_DIM
) -> dict[str, str]:
    """Normalize a PIL image into a base64 PNG content block."""
    frame = image
    if frame.mode == "P":
        frame = frame.convert("RGBA")
    elif frame.mode not in ("RGB", "RGBA", "L", "LA"):
        frame = frame.convert("RGB")
    frame = frame.copy()
    frame.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    frame.save(buffer, format="PNG", optimize=True)
    return {
        "type": "image",
        "source_type": "base64",
        "data": base64.b64encode(buffer.getvalue()).decode("ascii"),
        "mime_type": "image/png",
    }


def image_data_url(path: Path) -> str | None:
    """Return a data URL usable in an OpenAI-style image_url content block."""
    encoded = encode_image_for_model(path)
    if encoded is None:
        return None
    data, mime_type = encoded
    return f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"
