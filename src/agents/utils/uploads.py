from __future__ import annotations

import re
from pathlib import Path

UPLOAD_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".csv",
    ".txt",
    ".md",
}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


def sanitize_upload_name(name: str) -> str:
    """Return a safe basename for an uploaded file, or raise ValueError."""
    raw = str(name or "").replace("\\", "/").rsplit("/", 1)[-1]
    raw = _CONTROL_CHARS.sub("", raw).strip().lstrip(".")
    if not raw or raw in {".", ".."}:
        raise ValueError("invalid filename")

    suffix = Path(raw).suffix.lower()
    if suffix not in UPLOAD_SUFFIXES:
        raise ValueError(f"unsupported file type: {suffix or 'unknown'}")

    stem = raw[: -len(suffix)].strip() or "file"
    return f"{stem[:100]}{suffix}"


def unique_output_path(directory: Path, filename: str) -> Path:
    """Pick a non-colliding path inside directory, keeping the original name first."""
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / filename
    if not candidate.exists():
        return candidate

    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 2
    while True:
        candidate = directory / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def save_upload(filename: str, data: bytes, output_dir: Path) -> Path:
    """Validate and store an uploaded file in output_dir."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("file is larger than 25 MB")
    safe_name = sanitize_upload_name(filename)
    target = unique_output_path(output_dir, safe_name)
    target.write_bytes(data)
    return target
