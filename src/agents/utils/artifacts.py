from __future__ import annotations

from pathlib import Path


def delete_artifact(path: Path) -> None:
    """Delete an output artifact and its related sidecar files."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass

    suffix = path.suffix.lower()
    if suffix == ".png":
        sidecar = path.with_name(f"{path.stem}.chart.json")
        sidecar.unlink(missing_ok=True)
    elif suffix == ".mmd":
        for ext in (".md", ".diagram.json"):
            sidecar = path.with_name(f"{path.stem}{ext}")
            sidecar.unlink(missing_ok=True)
