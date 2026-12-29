from __future__ import annotations

import hashlib
from pathlib import Path

from langgraph.config import get_config

OUTPUT_DIR_NAME = "outputs"
_THREAD_MANIFEST_DIR = ".threads"


def _output_root() -> Path:
    return (Path.cwd() / OUTPUT_DIR_NAME).resolve()


def _manifest_path(thread_id: str) -> Path:
    digest = hashlib.sha256(thread_id.encode("utf-8")).hexdigest()
    return _output_root() / _THREAD_MANIFEST_DIR / f"{digest}.txt"


def current_thread_id() -> str | None:
    """Return the active LangGraph thread id, when inside a runnable context."""
    try:
        config = get_config()
    except RuntimeError:
        return None
    configurable = config.get("configurable") or {}
    value = configurable.get("thread_id") if isinstance(configurable, dict) else None
    if not value:
        metadata = config.get("metadata") or {}
        value = metadata.get("thread_id") if isinstance(metadata, dict) else None
    thread_id = str(value).strip() if value else ""
    return thread_id or None


def record_thread_file(path: Path, thread_id: str | None = None) -> None:
    """Associate an output file with the current (or given) chat thread."""
    tid = (thread_id or current_thread_id() or "").strip()
    if not tid:
        return

    root = _output_root()
    try:
        resolved = path.resolve()
    except OSError:
        return
    if resolved.parent != root or not resolved.is_file():
        return

    manifest = _manifest_path(tid)
    try:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("a", encoding="utf-8") as handle:
            handle.write(resolved.name + "\n")
    except OSError:
        pass


def _resolve_output_file(name: str) -> Path | None:
    raw = str(name or "").strip()
    if not raw or "/" in raw or "\\" in raw or raw.startswith(".") or ".." in raw:
        return None
    root = _output_root()
    candidate = (root / raw).resolve()
    if candidate.parent != root or not candidate.is_file():
        return None
    return candidate


def delete_artifact(path: Path) -> None:
    """Delete an output artifact and its related sidecar files."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass

    suffix = path.suffix.lower()
    if suffix == ".png":
        sidecar = path.with_name(f"{path.stem}.chart.json")
        try:
            sidecar.unlink(missing_ok=True)
        except OSError:
            pass
    elif suffix == ".mmd":
        for ext in (".md", ".diagram.json"):
            sidecar = path.with_name(f"{path.stem}{ext}")
            try:
                sidecar.unlink(missing_ok=True)
            except OSError:
                pass


def delete_thread_files(
    thread_id: str, extra_names: list[object] | None = None
) -> list[str]:
    """Delete all output files recorded for a chat thread and its manifest."""
    tid = str(thread_id or "").strip()
    if not tid:
        return []

    raw_names: list[object] = list(extra_names or [])
    manifest = _manifest_path(tid)
    if manifest.is_file():
        try:
            raw_names.extend(manifest.read_text(encoding="utf-8").splitlines())
        except OSError:
            pass

    deleted: list[str] = []
    seen: set[str] = set()
    for raw_name in raw_names:
        name = str(raw_name or "").strip()
        if not name or name in seen:
            continue
        seen.add(name)
        path = _resolve_output_file(name)
        if path is None:
            continue
        delete_artifact(path)
        deleted.append(path.name)

    try:
        manifest.unlink(missing_ok=True)
    except OSError:
        pass
    return deleted
