from __future__ import annotations

import mimetypes
import re
from pathlib import Path
from urllib.parse import quote

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

from agents.utils.artifacts import delete_thread_files, record_thread_file
from agents.utils.models import (
    default_model_key,
    model_id_for,
    model_is_configured,
    model_options,
)
from agents.utils.uploads import MAX_UPLOAD_BYTES, save_upload

OUTPUT_DIR = Path("outputs")
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")

_MIME_OVERRIDES = {
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xls": "application/vnd.ms-excel",
    ".csv": "text/csv; charset=utf-8",
    ".pdf": "application/pdf",
    ".docx": (
        "application/vnd.openxmlformats-officedocument."
        "wordprocessingml.document"
    ),
    ".pptx": (
        "application/vnd.openxmlformats-officedocument."
        "presentationml.presentation"
    ),
    ".md": "text/markdown; charset=utf-8",
    ".mmd": "text/plain; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".json": "application/json",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".jsx": "text/plain; charset=utf-8",
    ".ts": "text/plain; charset=utf-8",
    ".tsx": "text/plain; charset=utf-8",
    ".py": "text/plain; charset=utf-8",
    ".sql": "text/plain; charset=utf-8",
    ".sh": "text/plain; charset=utf-8",
    ".yaml": "text/plain; charset=utf-8",
    ".yml": "text/plain; charset=utf-8",
    ".svelte": "text/plain; charset=utf-8",
    ".vue": "text/plain; charset=utf-8",
}

def _output_root() -> Path:
    return (Path.cwd() / OUTPUT_DIR).resolve()


def _safe_name(raw: str) -> str | None:
    name = str(raw or "").strip()
    if (
        not name
        or "/" in name
        or "\\" in name
        or name in {".", ".."}
        or name.startswith(".")
        or ".." in name
        or _CONTROL_CHARS.search(name)
        or len(name) > 255
    ):
        return None
    return name


def _resolve_file(raw: str) -> Path | None:
    name = _safe_name(raw)
    if not name:
        return None
    root = _output_root()
    candidate = (root / name).resolve()
    if candidate.parent != root or not candidate.is_file():
        return None
    return candidate


def _is_download(request: Request) -> bool:
    value = request.query_params.get("download", "").strip().lower()
    return value in {"1", "true", "yes"}


async def list_models(request: Request) -> JSONResponse:
    models = [
        {
            "id": option.key,
            "label": option.label,
            "model": model_id_for(option),
            "provider": option.provider,
        }
        for option in model_options()
        if model_is_configured(option.key)
    ]
    default = default_model_key()
    if models and all(item["id"] != default for item in models):
        default = models[0]["id"]
    return JSONResponse({"models": models, "default": default})


async def get_file(request: Request) -> FileResponse | JSONResponse:
    path = _resolve_file(request.path_params.get("filename", ""))
    if path is None:
        return JSONResponse({"detail": "File not found"}, status_code=404)

    mime = _MIME_OVERRIDES.get(path.suffix.lower())
    if mime is None:
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"

    name = path.name
    ascii_name = name.encode("ascii", "ignore").decode().replace('"', "") or "file"
    disposition = "attachment" if _is_download(request) else "inline"
    headers = {
        "Content-Disposition": (
            f'{disposition}; filename="{ascii_name}"; '
            f"filename*=UTF-8''{quote(name)}"
        ),
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "no-cache",
    }
    return FileResponse(path, media_type=mime, headers=headers)


def _valid_thread_id(raw: object) -> str | None:
    thread_id = str(raw or "").strip()
    if not thread_id or len(thread_id) > 256:
        return None
    return thread_id


async def bind_thread_files(request: Request) -> JSONResponse:
    thread_id = _valid_thread_id(request.path_params.get("thread_id", ""))
    if thread_id is None:
        return JSONResponse({"detail": "Invalid thread id"}, status_code=400)
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"detail": "Invalid JSON body"}, status_code=400)

    raw_names = payload.get("names") if isinstance(payload, dict) else None
    if not isinstance(raw_names, list):
        return JSONResponse({"detail": "names must be a list"}, status_code=400)

    bound: list[str] = []
    for raw in raw_names:
        path = _resolve_file(raw)
        if path is None:
            continue
        record_thread_file(path, thread_id)
        bound.append(path.name)
    return JSONResponse({"names": bound})


async def delete_thread_files_endpoint(request: Request) -> JSONResponse:
    thread_id = _valid_thread_id(request.path_params.get("thread_id", ""))
    if thread_id is None:
        return JSONResponse({"detail": "Invalid thread id"}, status_code=400)

    extra_names: list[object] = []
    body = await request.body()
    if body:
        try:
            payload = await request.json()
        except Exception:
            return JSONResponse({"detail": "Invalid JSON body"}, status_code=400)
        if isinstance(payload, dict) and isinstance(payload.get("names"), list):
            extra_names = payload["names"]

    deleted = delete_thread_files(thread_id, extra_names)
    return JSONResponse({"deleted": deleted})


async def upload_file(request: Request) -> JSONResponse:
    raw_name = request.path_params.get("filename", "")
    try:
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > MAX_UPLOAD_BYTES:
            return JSONResponse(
                {"detail": "file is larger than 25 MB"}, status_code=413
            )

        chunks = bytearray()
        async for chunk in request.stream():
            chunks.extend(chunk)
            if len(chunks) > MAX_UPLOAD_BYTES:
                return JSONResponse(
                    {"detail": "file is larger than 25 MB"}, status_code=413
                )

        saved = save_upload(raw_name, bytes(chunks), _output_root())
    except ValueError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=400)
    except OSError as exc:
        return JSONResponse(
            {"detail": f"could not save file: {exc}"}, status_code=500
        )

    return JSONResponse(
        {"name": saved.name, "url": f"/files/{quote(saved.name)}"},
        status_code=201,
    )


app = Starlette(
    routes=[
        Route("/models", list_models, methods=["GET"]),
        Route("/files/{filename}", get_file, methods=["GET"]),
        Route("/files/{filename}", upload_file, methods=["POST"]),
        Route("/threads/{thread_id}/files", bind_thread_files, methods=["POST"]),
        Route(
            "/threads/{thread_id}/files",
            delete_thread_files_endpoint,
            methods=["DELETE"],
        ),
    ]
)
