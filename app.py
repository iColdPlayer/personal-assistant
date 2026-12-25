from __future__ import annotations

import html
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
os.chdir(ROOT)

from dotenv import load_dotenv

load_dotenv(ROOT / ".env", override=True)

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from agents.utils.artifacts import delete_artifact
from agents.utils.media import IMAGE_SUFFIXES, image_data_url
from agents.utils.models import (
    ModelConfigError,
    default_model_key,
    get_model_option,
    model_display_label,
    model_id_for,
    model_is_configured,
    model_options,
    resolve_model_key,
)
from agents.utils.titles import title_from_prompt
from agents.utils.uploads import UPLOAD_SUFFIXES, save_upload

OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
CHATS_FILE = Path(
    os.getenv("CHAT_HISTORY_FILE", str(OUTPUT_DIR / ".chat_sessions.json"))
)

DIAGRAM_SUFFIXES = {".mmd"}
SIDECAR_SUFFIXES = (".diagram.json", ".chart.json")
ARTIFACT_SUFFIXES = set(UPLOAD_SUFFIXES) | DIAGRAM_SUFFIXES
UPLOAD_FILE_TYPES = sorted(suffix.lstrip(".") for suffix in UPLOAD_SUFFIXES)
FILE_ICONS = {
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
    ".gif": "image",
    ".pdf": "picture_as_pdf",
    ".docx": "description",
    ".xlsx": "table_chart",
    ".pptx": "slideshow",
    ".txt": "article",
    ".md": "article",
    ".csv": "table_chart",
    ".mmd": "account_tree",
    ".json": "data_object",
}
MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv",
    ".mmd": "text/plain",
    ".json": "application/json",
}
EXAMPLE_PROMPTS = [
    ("Check my latest emails", "Check my latest emails", ":material/mail:"),
    (
        "Create a revenue chart",
        "Create a bar chart of revenue: Jan 12, Feb 18, Mar 15, Apr 22",
        ":material/bar_chart:",
    ),
    (
        "Draw a cloud architecture",
        "Draw a production web app architecture on AWS with CloudFront, ALB, ECS, and RDS",
        ":material/account_tree:",
    ),
    (
        "Find remote Python jobs",
        "Find remote Python jobs open to Indonesia",
        ":material/work:",
    ),
    (
        "Summarize a document",
        "Summarize my latest document",
        ":material/description:",
    ),
]

TOOL_ACTION_LABELS = {
    "check_inbox": "Checking your inbox",
    "search_emails": "Searching emails",
    "read_email": "Reading an email",
    "sync_inbox": "Syncing the email index",
    "send_email": "Sending an email",
    "reply_to_email": "Replying to an email",
    "calculator": "Doing the math",
    "web_search": "Searching the web",
    "list_files": "Looking through shared files",
    "read_document": "Reading a document",
    "create_docx": "Creating a Word document",
    "create_excel": "Creating an Excel workbook",
    "create_pdf": "Creating a PDF",
    "create_pptx": "Creating a presentation",
    "create_chart_or_diagram": "Creating a chart",
    "create_diagram": "Drawing a diagram",
    "search_jobs": "Searching for jobs",
    "read_job_post": "Reading a job post",
}

st.set_page_config(
    page_title="Personal Assistant",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"<style>{(ROOT / 'styles.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)


_SCROLL_TO_LATEST_HTML = """
<div class="scroll-to-latest" data-token="__TOKEN__" hidden></div>
<script>
(() => {
  const token = "__TOKEN__";
  const anchor = document.querySelector('[data-token="' + token + '"]');
  const jumpToLatest = () => {
    if (!anchor || !anchor.isConnected) return;

    // Target the latest message itself, never the chat input/composer.
    const messages = document.querySelectorAll('[data-testid="stChatMessage"]');
    const last = messages[messages.length - 1];
    if (!last) return;

    const scroller = document.getElementById('stMain') ||
      document.querySelector('[data-testid="stAppScrollToBottomContainer"]');
    if (!scroller) {
      last.scrollIntoView({ block: 'end' });
      return;
    }

    const scrollerRect = scroller.getBoundingClientRect();
    const messageRect = last.getBoundingClientRect();
    const composer = document.querySelector('[data-testid="stChatInput"]');
    const composerRect = composer ? composer.getBoundingClientRect() : null;

    let visibleBottom = scrollerRect.bottom - 16;
    if (composerRect && composerRect.top > scrollerRect.top) {
      visibleBottom = Math.min(visibleBottom, composerRect.top - 12);
    }

    if (messageRect.bottom > visibleBottom || messageRect.top < scrollerRect.top) {
      scroller.scrollTop += messageRect.bottom - visibleBottom;
      if (messageRect.top < scrollerRect.top) {
        scroller.scrollTop += messageRect.top - scrollerRect.top - 12;
      }
    }
  };

  jumpToLatest();
  requestAnimationFrame(jumpToLatest);
  window.setTimeout(jumpToLatest, 100);
  window.setTimeout(jumpToLatest, 300);
})();
</script>
"""


def _scroll_to_latest() -> None:
    token = uuid.uuid4().hex
    st.html(
        _SCROLL_TO_LATEST_HTML.replace("__TOKEN__", token),
        unsafe_allow_javascript=True,
    )


# ---------------------------------------------------------------------------
# Selection-based "Reply with quote" popup (custom component v2)
# ---------------------------------------------------------------------------
# Invisible component whose JS watches for mouse text selection inside chat
# messages, floats a "Reply" pill next to the selection, and sends the selected
# words back to Python as a `quote` trigger. Python stores them in
# st.session_state["quote"], which the composer banner picks up on the next run.
_QUOTE_POPUP_JS = """
export default function (component) {
  const { setTriggerValue } = component;
  // Keep the freshest emitter so re-renders never stack listeners.
  window.__stQuoteEmit = setTriggerValue;
  if (window.__stQuoteCleanup) return window.__stQuoteCleanup;

  const btn = document.createElement("button");
  btn.id = "st-quote-reply-popup";
  btn.type = "button";
  btn.setAttribute("aria-label", "Reply with quoted text");
  btn.textContent = "\\u275D Reply";
  btn.style.cssText = [
    "position:fixed",
    "z-index:999999",
    "display:none",
    "align-items:center",
    "gap:6px",
    "padding:6px 12px",
    "border:1px solid #D5DDD8",
    "border-radius:10px",
    "background:#FFFFFF",
    "color:#19211E",
    "font:500 12.5px -apple-system,BlinkMacSystemFont,'Inter','Segoe UI',Roboto,sans-serif",
    "box-shadow:0 4px 16px rgba(0,0,0,0.08)",
    "cursor:pointer",
  ].join(";");
  document.body.appendChild(btn);
  btn.addEventListener("mouseenter", () => { btn.style.background = "#EFF2EF"; });
  btn.addEventListener("mouseleave", () => { btn.style.background = "#FFFFFF"; });

  let selectedText = "";
  let debounceId = 0;

  const hide = () => {
    btn.style.display = "none";
    selectedText = "";
  };

  const show = () => {
    const sel = window.getSelection();
    const text = sel ? String(sel) : "";
    if (text.replace(/\\s+/g, " ").trim().length < 2) return hide();
    let anchor = null;
    try {
      anchor = sel.getRangeAt(0).commonAncestorContainer;
    } catch (err) {
      return hide();
    }
    const el = anchor && anchor.nodeType === 1 ? anchor : anchor && anchor.parentElement;
    if (!el || !el.closest('[data-testid="stChatMessage"]')) return hide();
    selectedText = text.trim().slice(0, 4000);
    const rect = sel.getRangeAt(0).getBoundingClientRect();
    btn.style.display = "inline-flex";
    const top = Math.max(rect.top - btn.offsetHeight - 8, 8);
    const left = Math.min(
      Math.max(rect.left + rect.width / 2 - btn.offsetWidth / 2, 8),
      window.innerWidth - btn.offsetWidth - 8
    );
    btn.style.top = top + "px";
    btn.style.left = left + "px";
  };

  const onSelectionChange = () => {
    window.clearTimeout(debounceId);
    debounceId = window.setTimeout(show, 60);
  };
  const onMouseDown = (event) => {
    if (!btn.contains(event.target)) hide();
  };
  const onScroll = () => hide();
  const onKey = (event) => {
    if (event.key === "Escape") hide();
  };

  document.addEventListener("selectionchange", onSelectionChange);
  document.addEventListener("mousedown", onMouseDown);
  document.addEventListener("scroll", onScroll, true);
  document.addEventListener("keydown", onKey);

  // Prevent the click from clearing the selection before we read it.
  btn.onmousedown = (event) => event.preventDefault();
  btn.onclick = () => {
    const text = selectedText;
    hide();
    if (!text) return;
    const sel = window.getSelection();
    if (sel) sel.removeAllRanges();
    const emit = window.__stQuoteEmit || setTriggerValue;
    emit("quote", text);
  };

  const cleanup = () => {
    document.removeEventListener("selectionchange", onSelectionChange);
    document.removeEventListener("mousedown", onMouseDown);
    document.removeEventListener("scroll", onScroll, true);
    document.removeEventListener("keydown", onKey);
    if (btn.parentNode) btn.parentNode.removeChild(btn);
    window.__stQuoteCleanup = undefined;
    window.__stQuoteEmit = undefined;
  };
  window.__stQuoteCleanup = cleanup;
  return cleanup;
}
"""

_QUOTE_POPUP = st.components.v2.component(
    "st_quote_popup",
    html='<div style="height:0;overflow:hidden" aria-hidden="true"></div>',
    js=_QUOTE_POPUP_JS,
)

_SIDEBAR_FILES_JS = """
export default function (component) {
  const { setTriggerValue } = component;
  window.__stSidebarFilesEmit = setTriggerValue;
  if (window.__stSidebarFilesCleanup) return window.__stSidebarFilesCleanup;

  const onClick = (event) => {
    const target = event.target.closest('[data-sidebar-file-action]');
    if (!target) return;
    const action = target.getAttribute('data-sidebar-file-action');
    const name = target.getAttribute('data-file');
    if (!action || !name) return;
    event.preventDefault();
    event.stopPropagation();
    const emit = window.__stSidebarFilesEmit || setTriggerValue;
    emit('action', { action, name });
  };

  document.addEventListener('click', onClick);
  const cleanup = () => {
    document.removeEventListener('click', onClick);
    window.__stSidebarFilesCleanup = undefined;
    window.__stSidebarFilesEmit = undefined;
  };
  window.__stSidebarFilesCleanup = cleanup;
  return cleanup;
}
"""

_SIDEBAR_FILES = st.components.v2.component(
    "st_sidebar_files",
    html='<div style="height:0;overflow:hidden" aria-hidden="true"></div>',
    js=_SIDEBAR_FILES_JS,
)


def _on_quote_change() -> None:
    """Store the mouse-selected quote from the popup component."""
    state = st.session_state.get("st_quote_popup")
    text = None
    if isinstance(state, dict):
        text = state.get("quote")
    elif state is not None:
        text = getattr(state, "quote", None)
    if text:
        st.session_state.quote = {
            "text": str(text)[:4000],
            "chat": st.session_state.get("active_chat"),
        }


def _on_sidebar_file_action() -> None:
    """Handle preview/delete clicks from the custom sidebar file cards."""
    state = st.session_state.get("sidebar_file_actions")
    action = None
    if isinstance(state, dict):
        action = state.get("action")
    elif state is not None:
        action = getattr(state, "action", None)
    if not isinstance(action, dict):
        return
    kind = str(action.get("action") or "")
    raw_name = str(action.get("name") or "").strip()
    if not raw_name:
        return
    path = OUTPUT_DIR / Path(raw_name).name
    if kind == "preview":
        if path.exists():
            st.session_state.preview_file = path.name
    elif kind == "delete":
        if path.exists():
            _delete_file(path)
        if st.session_state.get("preview_file") == path.name:
            st.session_state.pop("preview_file", None)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def _new_chat(model: str | None = None) -> dict[str, Any]:
    return {
        "id": uuid.uuid4().hex,
        "title": "New chat",
        "model": resolve_model_key(model or default_model_key()),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "messages": [],
    }


def _load_chats() -> list[dict[str, Any]]:
    if not CHATS_FILE.exists():
        return []
    try:
        data = json.loads(CHATS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    chats = []
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("messages"), list):
            item.setdefault("id", uuid.uuid4().hex)
            item.setdefault("title", "New chat")
            item["model"] = resolve_model_key(item.get("model"))
            for m in item["messages"]:
                if isinstance(m, dict) and not m.get("timestamp"):
                    raw_ts = m.get("ts")
                    if isinstance(raw_ts, str):
                        try:
                            m["timestamp"] = datetime.fromisoformat(
                                raw_ts
                            ).astimezone().strftime("%I:%M %p").lstrip("0")
                            continue
                        except ValueError:
                            pass
                    m["timestamp"] = datetime.now().strftime("%I:%M %p").lstrip("0")
            title = item.get("title") or "New chat"
            if title == "New chat" or title.endswith("…"):
                first_prompt = next(
                    (
                        m.get("content")
                        for m in item["messages"]
                        if m.get("role") == "user" and m.get("content")
                    ),
                    None,
                )
                if first_prompt:
                    item["title"] = title_from_prompt(first_prompt)
            chats.append(item)
    return chats


def _save_chats() -> None:
    CHATS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CHATS_FILE.with_suffix(".tmp")
    try:
        tmp.write_text(
            json.dumps(st.session_state.chats, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(CHATS_FILE)
    except OSError:
        pass


if "chats" not in st.session_state:
    st.session_state.chats = _load_chats() or [_new_chat()]
if "active_chat" not in st.session_state or not any(
    c.get("id") == st.session_state.active_chat for c in st.session_state.chats
):
    st.session_state.active_chat = st.session_state.chats[0]["id"]


def _active_chat() -> dict[str, Any]:
    # Ephemeral chat: not yet persisted, won't appear in the sidebar until
    # the user sends their first message.
    if st.session_state.get("temp_chat"):
        return {
            "id": "__temp__",
            "title": "New chat",
            "model": resolve_model_key(
                st.session_state.get("temp_chat_model") or default_model_key()
            ),
            "messages": [],
        }
    chat = next(
        (c for c in st.session_state.chats if c.get("id") == st.session_state.active_chat),
        None,
    )
    if chat is None:
        chat = st.session_state.chats[0]
        st.session_state.active_chat = chat["id"]
    return chat


def _title_from_prompt(prompt: str) -> str:
    return title_from_prompt(prompt)


# ---------------------------------------------------------------------------
# Artifacts / previews
# ---------------------------------------------------------------------------
def _is_artifact_file(path: Path) -> bool:
    if path.name.startswith(".") or not path.is_file():
        return False
    lower = path.name.lower()
    if lower.endswith(SIDECAR_SUFFIXES):
        return True
    return path.suffix.lower() in ARTIFACT_SUFFIXES


def _list_artifacts() -> list[Path]:
    if not OUTPUT_DIR.exists():
        return []
    files = [p for p in OUTPUT_DIR.iterdir() if _is_artifact_file(p)]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def _delete_file(path: Path) -> None:
    """Delete a file from outputs/ without touching chat history.

    Also removes related sidecar files (chart JSON for PNGs, Markdown +
    diagram metadata for Mermaid diagrams). Chat messages that reference
    the deleted file are left intact — they render "Artifact no longer
    exists" instead of crashing, so the chat survives file deletion.
    """
    delete_artifact(path)


def _session_file_groups(chat: dict[str, Any]) -> tuple[list[Path], list[Path]]:
    """Files shown in the sidebar: user uploads and assistant-created files."""
    uploaded: list[Path] = []
    uploaded_names: set[str] = set()
    for msg in chat.get("messages", []):
        if msg.get("role") != "user":
            continue
        for name in msg.get("attachments") or []:
            name = str(name)
            path = OUTPUT_DIR / name
            if name not in uploaded_names and path.exists():
                uploaded.append(path)
                uploaded_names.add(name)

    created: list[Path] = []
    created_names: set[str] = set()
    for msg in chat.get("messages", []):
        if msg.get("role") != "assistant":
            continue
        for name in msg.get("artifacts") or []:
            name = str(name)
            path = OUTPUT_DIR / name
            if (
                name not in uploaded_names
                and name not in created_names
                and path.exists()
            ):
                created.append(path)
                created_names.add(name)
    for path in _list_artifacts():
        if path.name not in uploaded_names and path.name not in created_names:
            created.append(path)
            created_names.add(path.name)
    return uploaded, created


def _file_badge(path: Path) -> str:
    return (path.suffix.lstrip(".").upper()[:4] or "FILE")


def _render_session_file_group(title: str, paths: list[Path], prefix: str) -> None:
    st.markdown(
        f'<div class="session-files-row"><span>{html.escape(title)}</span>'
        f'<span class="session-files-count">{len(paths)}</span></div>',
        unsafe_allow_html=True,
    )
    if not paths:
        return
    cards: list[str] = []
    for path in paths:
        badge = html.escape(_file_badge(path))
        name = html.escape(path.name, quote=True)
        cards.append(
            '<div class="session-file-card">'
            '<div class="session-file-open" role="button" tabindex="0" '
            f'data-sidebar-file-action="preview" data-file="{name}" '
            f'title="Preview {name}">'
            f'<span class="session-file-badge">{badge}</span>'
            f'<span class="session-file-name">{html.escape(path.name)}</span>'
            "</div>"
            '<span class="session-file-delete" role="button" tabindex="0" '
            f'data-sidebar-file-action="delete" data-file="{name}" '
            f'title="Delete {name}" aria-label="Delete {name}">×</span>'
            "</div>"
        )
    st.markdown(
        '<div class="session-file-list">' + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )


def _snapshot_outputs() -> dict[str, float]:
    snapshot: dict[str, float] = {}
    if not OUTPUT_DIR.exists():
        return snapshot
    for p in OUTPUT_DIR.iterdir():
        if _is_artifact_file(p):
            try:
                snapshot[p.name] = p.stat().st_mtime
            except OSError:
                pass
    return snapshot


def _file_icon(name: str) -> str:
    suffix = Path(name).suffix.lower()
    return f":material/{FILE_ICONS.get(suffix, 'draft')}:"


def _avatar(role: str) -> str:
    return ":material/person:" if role == "user" else ":material/auto_awesome:"


def _render_tools(tools: list[str]) -> None:
    if not tools:
        return
    chips = "".join(
        f'<span class="tool-chip">{html.escape(tool)}</span>' for tool in tools
    )
    st.markdown(f'<div class="tool-row">{chips}</div>', unsafe_allow_html=True)


def _tool_action_label(name: str | None) -> str:
    if not name:
        return "Using a tool"
    return TOOL_ACTION_LABELS.get(name, name.replace("_", " ").capitalize())


def _compact_text(value: Any, limit: int = 400) -> str:
    text = " ".join(str(value or "").split())
    if len(text) > limit:
        return text[: limit - 1].rstrip() + "…"
    return text


def _preview_text(value: Any, limit: int = 600) -> str:
    text = str(value or "").strip()
    text = "\n".join(line.rstrip() for line in text.splitlines())
    if len(text) > limit:
        return text[: limit - 1].rstrip() + "…"
    return text


def _format_tool_args(args: Any) -> str:
    if not isinstance(args, dict):
        return _compact_text(args, 180)
    priority = (
        "query",
        "file_path",
        "path",
        "expression",
        "url",
        "to",
        "recipient",
        "subject",
        "filename",
        "name",
        "title",
        "chart_type",
        "diagram_type",
    )
    parts: list[str] = []
    seen: set[str] = set()
    for key in priority:
        if key in args and args[key] not in (None, "", [], {}):
            parts.append(f"{key}: {_compact_text(args[key], 110)}")
            seen.add(key)
    if len(parts) < 3:
        for key, value in args.items():
            if key in seen or value in (None, "", [], {}):
                continue
            parts.append(f"{key}: {_compact_text(value, 80)}")
            if len(parts) >= 3:
                break
    return " · ".join(parts)[:280]


def _activity_summary(trace: list[dict[str, Any]], tools: list[str]) -> str:
    labels: list[str] = []
    for step in trace:
        if step.get("type") == "tool":
            label = str(step.get("label") or _tool_action_label(step.get("name")))
            if label and label not in labels:
                labels.append(label)
    if not labels:
        labels = [_tool_action_label(str(name)) for name in tools if name]
    if labels:
        return labels[0]
    count = max(len(trace), 1)
    return f"Agent activity · {count} step{'s' if count != 1 else ''}"


def _activity_html(trace: list[dict[str, Any]]) -> str:
    if not trace:
        return (
            '<div class="activity-list"><div class="activity-step">'
            '<span class="activity-dot is-running"></span>'
            '<div class="activity-body"><div class="activity-title">Thinking…</div>'
            "</div></div></div>"
        )

    rows: list[str] = []
    for step in trace:
        if step.get("type") == "thought":
            text = html.escape(str(step.get("text") or ""))
            if not text:
                continue
            rows.append(
                '<div class="activity-step">'
                '<span class="activity-dot is-done"></span>'
                f'<div class="activity-body"><div class="activity-thought">{text}</div></div>'
                "</div>"
            )
            continue

        name = str(step.get("name") or "")
        label = html.escape(str(step.get("label") or _tool_action_label(name)))
        tool_name = html.escape(name)
        status = str(step.get("status") or "done")
        dot_class = (
            "is-error"
            if status == "error"
            else ("is-running" if status == "running" else "is-done")
        )
        title = (
            f'<div class="activity-title">{label}'
            f'<span class="activity-tool">{tool_name}</span></div>'
        )
        args = str(step.get("args") or "")
        args_html = (
            f'<div class="activity-args">{html.escape(args)}</div>' if args else ""
        )
        result = str(step.get("result") or "")
        result_html = (
            f'<div class="activity-result">{html.escape(result)}</div>'
            if result
            else ""
        )
        rows.append(
            '<div class="activity-step">'
            f'<span class="activity-dot {dot_class}"></span>'
            f'<div class="activity-body">{title}{args_html}{result_html}</div>'
            "</div>"
        )
    return '<div class="activity-list">' + "".join(rows) + "</div>"


def _render_activity(
    trace: list[dict[str, Any]],
    tools: list[str],
    key: str,
    elapsed: Any = None,
) -> None:
    if not trace and not tools:
        return
    label = html.escape(_activity_summary(trace, tools))
    if trace:
        body = _activity_html(trace)
    else:
        chips = "".join(
            f'<span class="tool-chip">{html.escape(tool)}</span>' for tool in tools
        )
        body = f'<div class="tool-row">{chips}</div>'
    duration = ""
    if isinstance(elapsed, (int, float)):
        duration = f"{max(float(elapsed), 0.1):.1f}s"
    st.markdown(
        f'<details class="tool-box" data-key="{html.escape(key)}">'
        f'<summary><span class="tool-box-left"><span class="tool-box-check">✓</span>'
        f"<span>{label}</span></span>"
        f'<span class="tool-box-duration">{duration}</span></summary>'
        f'<div class="tool-box-body">{body}</div></details>',
        unsafe_allow_html=True,
    )


def _render_attachments(names: list[str], key_prefix: str) -> None:
    if not names:
        return
    with st.container(horizontal=True, gap="xsmall", wrap=True):
        for idx, name in enumerate(names):
            if st.button(
                name,
                icon=_file_icon(name),
                key=f"{key_prefix}_{idx}",
                type="tertiary",
                width="content",
                help=f"Preview {name}",
            ):
                if (OUTPUT_DIR / name).exists():
                    st.session_state.preview_file = name
                st.rerun()


def _chart_figure(meta: dict[str, Any]):
    labels = [str(x) for x in meta.get("labels", [])]
    values = [float(x) for x in meta.get("values", [])]
    chart_type = str(meta.get("chart_type", "bar"))
    title = str(meta.get("title", ""))

    if chart_type == "pie":
        fig = px.pie(names=labels, values=values, title=title, hole=0.4)
        fig.update_traces(textposition="inside", textinfo="percent+label")
    elif chart_type == "line":
        fig = px.line(x=labels, y=values, title=title, markers=True)
        fig.update_xaxes(title_text="")
        fig.update_yaxes(title_text="")
    else:
        fig = px.bar(x=labels, y=values, title=title, text=values)
        fig.update_traces(textposition="outside")
        top = max(values) if values else 1
        fig.update_layout(yaxis_range=[0, top * 1.16 if top > 0 else 1])
        fig.update_xaxes(title_text="")
        fig.update_yaxes(title_text="")

    fig.update_layout(
        margin=dict(l=10, r=10, t=55, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=(chart_type == "pie"),
    )
    return fig


def _format_docx(path: Path) -> str:
    import docx

    document = docx.Document(str(path))
    parts: list[str] = []
    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name if para.style else "").lower()
        if "title" in style:
            parts.append(f"# {text}")
        elif "heading 1" in style:
            parts.append(f"## {text}")
        elif "heading" in style:
            parts.append(f"### {text}")
        elif "list" in style:
            parts.append(f"- {text}")
        else:
            parts.append(text)

    for table in document.tables:
        rows = [
            [
                cell.text.strip().replace("\n", " ").replace("|", "\\|")
                for cell in row.cells
            ]
            for row in table.rows
        ]
        if not rows:
            continue
        width = max(len(row) for row in rows)
        rows = [row + [""] * (width - len(row)) for row in rows]
        lines = [
            "| " + " | ".join(rows[0]) + " |",
            "| " + " | ".join(["---"] * width) + " |",
        ]
        lines.extend("| " + " | ".join(row) + " |" for row in rows[1:])
        parts.append("\n".join(lines))
    return "\n\n".join(parts) or "_This document has no text._"


def _format_pptx(path: Path) -> str:
    from pptx import Presentation

    prs = Presentation(str(path))
    parts: list[str] = []
    for idx, slide in enumerate(prs.slides, start=1):
        parts.append(f"### Slide {idx}")
        for shape in slide.shapes:
            if not getattr(shape, "has_text_frame", False):
                continue
            for line in shape.text.strip().splitlines():
                cleaned = line.strip()
                if cleaned:
                    parts.append(f"- {cleaned}")
    return "\n".join(parts) or "_This presentation has no text._"


def _diagram_metadata(path: Path) -> dict[str, Any]:
    meta_path = path.with_name(f"{path.stem}.diagram.json")
    if not meta_path.exists():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


_MERMAID_VIEWER_TEMPLATE = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  html, body {
    margin: 0;
    padding: 0;
    height: 100%;
    background: transparent;
    overflow: hidden;
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
  }
  * { box-sizing: border-box; }
  .diagram-card {
    display: flex;
    flex-direction: column;
    height: 100%;
    background: #FFFFFF;
    border: 1px solid #E0E5E2;
    border-radius: 10px;
    overflow: hidden;
  }
  .diagram-toolbar {
    display: flex;
    align-items: center;
    gap: 10px;
    flex: 0 0 auto;
    min-height: 42px;
    padding: 7px 10px 7px 12px;
    background: #F6F7F4;
    border-bottom: 1px solid #E0E5E2;
  }
  .diagram-title {
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-size: 12px;
    font-weight: 600;
    color: #19211E;
  }
  .diagram-actions {
    display: flex;
    align-items: center;
    gap: 6px;
    margin-left: auto;
    flex: 0 0 auto;
    flex-wrap: wrap;
  }
  .diagram-actions button {
    appearance: none;
    background: #FFFFFF;
    border: 1px solid #D5DDD8;
    border-radius: 6px;
    padding: 4px 8px;
    font-family: inherit;
    font-size: 11px;
    font-weight: 600;
    line-height: 1.3;
    color: #3B4741;
    cursor: pointer;
    white-space: nowrap;
  }
  .diagram-actions button:hover {
    border-color: #009966;
    color: #009966;
  }
  .diagram-actions button#btn-png {
    background: #009966;
    color: #FFFFFF;
    border-color: #007A52;
  }
  .diagram-actions button#btn-png:hover {
    background: #007A52;
    color: #FFFFFF;
    border-color: #007A52;
  }
  #stage {
    flex: 1 1 auto;
    min-height: 0;
    overflow: auto;
    background: #FFFFFF;
  }
  #stage svg {
    width: 100% !important;
    height: 100% !important;
    max-width: 100% !important;
    max-height: 100% !important;
    display: block;
  }
  .is-fullscreen #stage {
    height: calc(100vh - 46px) !important;
  }
  #diagram-error {
    display: none;
    margin: 0;
    padding: 14px;
    height: 100%;
    overflow: auto;
    background: #FFFFFF;
    color: #B42318;
    font: 12px/1.5 ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    white-space: pre-wrap;
  }
  .source-drawer {
    flex: 0 0 auto;
    border-top: 1px solid #E0E5E2;
    background: #F6F7F4;
    font-size: 12px;
    color: #5B6963;
    padding: 8px 14px;
    max-height: 180px;
    overflow-y: auto;
  }
  .source-drawer summary {
    cursor: pointer;
    list-style: none;
    font-weight: 600;
    margin: 0;
    padding: 0;
  }
  .source-drawer summary::-webkit-details-marker { display: none; }
  .source-drawer pre {
    margin: 6px 0 0;
    padding: 0;
    background: transparent;
    border: none;
    overflow: auto;
    white-space: pre-wrap;
    word-break: break-all;
  }
  .source-drawer code {
    font: 11px/1.4 ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    color: #3B4741;
  }
  .source-drawer .source-row {
    display: flex;
    gap: 8px;
    margin-top: 6px;
  }
  .source-drawer button {
    appearance: none;
    background: #FFFFFF;
    border: 1px solid #D5DDD8;
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
    color: #3B4741;
    cursor: pointer;
  }
  .source-drawer button:hover {
    border-color: #009966;
    color: #009966;
  }
</style>
<script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/svg-pan-zoom@3.6.1/dist/svg-pan-zoom.min.js"></script>
</head>
<body>
<div class="diagram-card">
  <div class="diagram-toolbar">
    <span class="diagram-title">__MERMAID_TITLE__</span>
    <div class="diagram-actions">
      <button id="btn-reset" type="button">Reset View</button>
      <button id="btn-fullscreen" type="button">⛶ Full Screen</button>
      <button id="btn-mmd" type="button">MMD</button>
      <button id="btn-svg" type="button">Download SVG</button>
      <button id="btn-png" type="button">Download PNG</button>
    </div>
  </div>
  <div id="stage"></div>
  <details class="source-drawer">
    <summary>&lt;&gt; View Mermaid &amp; JSON source</summary>
    <div class="source-row">
      <div style="flex:1;">
        <pre><code id="mermaid-source-code">__MERMAID_SOURCE_ESCAPED__</code></pre>
      </div>
      <div style="flex:1; border-left: 1px solid #D5DDD8; padding-left: 10px;">
        <pre><code id="mermaid-meta-code">__MERMAID_META_JSON_ESCAPED__</code></pre>
      </div>
    </div>
    <div class="source-row">
      <button id="btn-copy-mm" type="button">Copy Mermaid</button>
      <button id="btn-copy-json" type="button">Copy JSON</button>
    </div>
  </details>
  <pre id="diagram-error"></pre>
</div>
<script>
(async () => {
  const source = __MERMAID_SOURCE__;
  const metaJson = __MERMAID_META_JSON__;
  const filenameBase = __MERMAID_FILENAME__;
  const svgId = "mmd_" + (crypto.randomUUID ? crypto.randomUUID() : Date.now().toString(36));
  const card = document.querySelector('.diagram-card');
  const stage = document.getElementById('stage');
  const errorEl = document.getElementById('diagram-error');
  const btnFullscreen = document.getElementById('btn-fullscreen');
  let panZoom = null;
  let rawSvg = "";
  let isFullscreen = false;

  const showFallback = (message) => {
    stage.style.display = 'none';
    errorEl.style.display = 'block';
    errorEl.textContent = (message ? message + "\n\n" : "") + source;
  };

  const buildStandaloneSvg = () => {
    const parser = new DOMParser();
    const doc = parser.parseFromString(rawSvg, 'image/svg+xml');
    const svg = doc.documentElement;
    const viewBox = (svg.getAttribute('viewBox') || '').trim().split(/[\s,]+/).map(Number);
    let minX = 0, minY = 0, width = 0, height = 0;
    if (viewBox.length === 4 && viewBox.every(Number.isFinite)) {
      [minX, minY, width, height] = viewBox;
    }
    if (!width || !height) {
      width = parseFloat(svg.getAttribute('width')) || 1200;
      height = parseFloat(svg.getAttribute('height')) || 800;
    }
    svg.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
    svg.setAttribute('width', String(width));
    svg.setAttribute('height', String(height));
    if (!svg.getAttribute('viewBox')) {
      svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    }
    const background = doc.createElementNS('http://www.w3.org/2000/svg', 'rect');
    background.setAttribute('x', String(minX));
    background.setAttribute('y', String(minY));
    background.setAttribute('width', String(width));
    background.setAttribute('height', String(height));
    background.setAttribute('fill', '#FFFFFF');
    svg.insertBefore(background, svg.firstChild);
    return {
      text: new XMLSerializer().serializeToString(svg),
      width,
      height,
    };
  };

  const downloadBlob = (blob, filename) => {
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  };

  const downloadSvg = () => {
    if (!rawSvg) return;
    const built = buildStandaloneSvg();
    downloadBlob(
      new Blob([built.text], { type: 'image/svg+xml;charset=utf-8' }),
      filenameBase + '.svg'
    );
  };

  const downloadPng = () => {
    if (!rawSvg) return;
    const built = buildStandaloneSvg();
    const dataUrl = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(built.text);
    const image = new Image();
    image.onload = () => {
      const scale = 2;
      const target = document.createElement('canvas');
      target.width = Math.max(1, Math.round(built.width * scale));
      target.height = Math.max(1, Math.round(built.height * scale));
      const ctx = target.getContext('2d');
      ctx.fillStyle = '#FFFFFF';
      ctx.fillRect(0, 0, target.width, target.height);
      ctx.drawImage(image, 0, 0, target.width, target.height);
      target.toBlob((png) => {
        if (png) downloadBlob(png, filenameBase + '.png');
      }, 'image/png');
    };
    image.onerror = () => showFallback('Could not export PNG.');
    image.src = dataUrl;
  };

  const downloadMmd = () => {
    if (!source) return;
    downloadBlob(
      new Blob([source], { type: 'text/plain;charset=utf-8' }),
      filenameBase + '.mmd'
    );
  };

  const toggleFullscreen = () => {
    if (!document.fullscreenElement) {
      card.requestFullscreen().catch(() => {});
    } else {
      document.exitFullscreen();
    }
  };

  const applyFullscreenUI = (fullscreen) => {
    isFullscreen = fullscreen;
    btnFullscreen.textContent = fullscreen ? '✕ Exit Full Screen' : '⛶ Full Screen';
    if (fullscreen) {
      card.classList.add('is-fullscreen');
      stage.style.height = 'calc(100vh - 46px)';
    } else {
      card.classList.remove('is-fullscreen');
      stage.style.height = '';
    }
    if (panZoom) {
      panZoom.resize();
      panZoom.fit();
      panZoom.center();
    }
  };

  document.addEventListener('fullscreenchange', () => {
    applyFullscreenUI(!!document.fullscreenElement);
  });

  btnFullscreen.addEventListener('click', toggleFullscreen);
  document.getElementById('btn-reset').addEventListener('click', () => {
    if (!panZoom) return;
    panZoom.reset();
    panZoom.fit();
    panZoom.center();
  });
  document.getElementById('btn-mmd').addEventListener('click', downloadMmd);
  document.getElementById('btn-svg').addEventListener('click', downloadSvg);
  document.getElementById('btn-png').addEventListener('click', downloadPng);
  document.getElementById('btn-copy-mm').addEventListener('click', () => {
    const code = document.getElementById('mermaid-source-code').textContent;
    navigator.clipboard.writeText(code).then(() => {
      const btn = document.getElementById('btn-copy-mm');
      const orig = btn.textContent;
      btn.textContent = 'Copied!';
      setTimeout(() => { btn.textContent = orig; }, 1500);
    });
  });
  document.getElementById('btn-copy-json').addEventListener('click', () => {
    const code = document.getElementById('mermaid-meta-code').textContent;
    navigator.clipboard.writeText(code).then(() => {
      const btn = document.getElementById('btn-copy-json');
      const orig = btn.textContent;
      btn.textContent = 'Copied!';
      setTimeout(() => { btn.textContent = orig; }, 1500);
    });
  });

  try {
    if (!window.mermaid || !window.svgPanZoom) {
      throw new Error('Diagram renderer failed to load from CDN.');
    }
    mermaid.initialize({
      startOnLoad: false,
      securityLevel: 'loose',
      theme: 'base',
      themeVariables: {
        background: '#FFFFFF',
        primaryColor: '#E7F5EE',
        primaryBorderColor: '#009966',
        primaryTextColor: '#19211E',
        lineColor: '#009966',
        secondaryColor: '#F2F7F4',
        tertiaryColor: '#FFFFFF',
        clusterBkg: '#F6F7F4',
        clusterBorder: '#009966',
        edgeLabelBackground: '#FFFFFF',
        actorBkg: '#E7F5EE',
        actorBorder: '#009966',
        actorTextColor: '#19211E',
        signalColor: '#009966',
        signalTextColor: '#19211E',
        attributeBackgroundColorOdd: '#F6F7F4',
        attributeBackgroundColorEven: '#FFFFFF',
        fontFamily: '-apple-system, BlinkMacSystemFont, Inter, sans-serif',
        fontSize: '13px'
      },
      flowchart: { curve: "linear", htmlLabels: false, padding: 14 },
      er: { useMaxWidth: false }
    });
    const cleanCode = source
      .replace(/<br\s*\/?>/gi, "\n")
      .replace(/&amp;/g, "&")
      .replace(/&lt;/g, "<")
      .replace(/&gt;/g, ">");
    const rendered = await mermaid.render(svgId, cleanCode);
    stage.innerHTML = rendered.svg;
    const svgEl = stage.querySelector('svg');
    if (!svgEl) throw new Error('Mermaid did not produce an SVG.');
    rawSvg = new XMLSerializer().serializeToString(svgEl);
    panZoom = svgPanZoom(svgEl, {
      zoomEnabled: true,
      zoomScaleSensitivity: 0.3,
      minZoom: 0.2,
      maxZoom: 10,
      controlIconsEnabled: false,
      fit: true,
      center: true,
      contain: true,
      dblClickZoomEnabled: false,
      mouseWheelZoomEnabled: true
    });
    panZoom.fit();
    panZoom.center();
  } catch (err) {
    showFallback(err && err.message ? err.message : String(err));
  }
})();
</script>
</body>
</html>
"""


def render_interactive_mermaid(
    source: str,
    alt: str = "Mermaid diagram",
    height: int = 480,
    msg_id: str | None = None,
    idx: int | None = None,
    meta_json: str | None = None,
) -> None:
    """Render Mermaid with pan/zoom plus SVG/MMD/PNG downloads inside a self-contained iframe."""
    source = source.strip()
    if not source:
        st.info("This Mermaid diagram is empty.")
        return
    title = (alt or "Mermaid diagram").strip() or "Mermaid diagram"
    filename_base = "".join(
        ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in title
    ).strip("-_") or "diagram"
    # Unique iframe identity: msg_id + idx keeps multiple diagrams in one
    # message from colliding; internal SVG ID uses crypto.randomUUID() for DOM safety.
    iframe_alt = f"{title} ({msg_id} #{idx})" if msg_id is not None else title
    document = (
        _MERMAID_VIEWER_TEMPLATE.replace("__MERMAID_TITLE__", html.escape(title))
        .replace("__MERMAID_SOURCE__", json.dumps(source))
        .replace("__MERMAID_SOURCE_ESCAPED__", html.escape(source))
        .replace(
            "__MERMAID_META_JSON__",
            json.dumps(meta_json) if meta_json is not None else "null",
        )
        .replace(
            "__MERMAID_META_JSON_ESCAPED__",
            html.escape(meta_json) if meta_json is not None else "",
        )
        .replace(
            "__MERMAID_FILENAME__",
            json.dumps(filename_base[:80]),
        )
    )
    st.iframe(document, width="stretch", height=height, alt=iframe_alt)


def _render_artifact(path: Path, key_prefix: str) -> None:
    suffix = path.suffix.lower()
    lower_name = path.name.lower()
    try:
        if lower_name.endswith(".diagram.json"):
            meta: dict[str, Any] = {}
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = loaded
            except Exception:
                meta = {}
            source = meta.get("mermaid")
            if not isinstance(source, str) or not source.strip():
                sibling = path.with_name(
                    path.name[: -len(".diagram.json")] + ".mmd"
                )
                if sibling.exists():
                    source = sibling.read_text(encoding="utf-8", errors="replace")
            if not isinstance(source, str) or not source.strip():
                st.info("This diagram metadata has no Mermaid source.")
            else:
                alt = path.stem.replace(".diagram", "").replace("_", " ").replace("-", " ").strip()
                if isinstance(meta.get("title"), str) and meta["title"].strip():
                    alt = meta["title"].strip()
                diagram_type = meta.get("diagram_type")
                diagram_type = (
                    diagram_type.strip()
                    if isinstance(diagram_type, str) and diagram_type.strip()
                    else "diagram"
                )
                render_interactive_mermaid(
                    source,
                    alt,
                    msg_id=key_prefix,
                    meta_json=json.dumps(meta, ensure_ascii=False),
                )

        elif lower_name.endswith(".chart.json"):
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("chart metadata must be a JSON object")
            st.plotly_chart(
                _chart_figure(loaded),
                width="stretch",
                key=f"{key_prefix}_chart_meta",
            )

        elif suffix in IMAGE_SUFFIXES:
            meta_path = path.with_name(f"{path.stem}.chart.json")
            interactive = False
            if suffix == ".png" and meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    st.plotly_chart(
                        _chart_figure(meta),
                        width="stretch",
                        key=f"{key_prefix}_plot",
                    )
                    interactive = True
                except Exception as exc:
                    st.caption(f"Interactive chart unavailable: {exc}")
            alt = path.stem.replace("_", " ").replace("-", " ").strip() or "image"
            if not interactive:
                st.image(str(path), width="stretch", alt=alt)
            else:
                with st.expander("Original PNG export"):
                    st.image(str(path), width="stretch", alt=alt)

        elif suffix == ".pdf":
            st.pdf(str(path), height=560, key=f"{key_prefix}_pdf")

        elif suffix == ".mmd":
            source = path.read_text(encoding="utf-8", errors="replace").strip()
            if not source:
                st.info("This Mermaid diagram is empty.")
            else:
                meta = _diagram_metadata(path)
                alt = path.stem.replace("_", " ").replace("-", " ").strip()
                if isinstance(meta.get("title"), str) and meta["title"].strip():
                    alt = meta["title"].strip()
                diagram_type = "diagram"
                if (
                    isinstance(meta.get("diagram_type"), str)
                    and meta["diagram_type"].strip()
                ):
                    diagram_type = meta["diagram_type"].strip()
                try:
                    render_interactive_mermaid(
                        source,
                        alt,
                        msg_id=key_prefix,
                        meta_json=json.dumps(meta, ensure_ascii=False),
                    )
                except Exception as exc:
                    st.warning(f"Interactive diagram preview unavailable: {exc}")
                    st.code(source, language="mermaid")

        elif suffix == ".docx":
            with st.container(height=520, border=True):
                st.markdown(_format_docx(path))

        elif suffix == ".pptx":
            with st.container(height=520, border=True):
                st.markdown(_format_pptx(path))

        elif suffix == ".xlsx":
            sheets = pd.read_excel(
                path, sheet_name=None, nrows=1000, engine="openpyxl"
            )
            if not sheets:
                st.info("This workbook has no sheets.")
            else:
                tabs = st.tabs(list(sheets.keys()))
                for tab, (name, frame) in zip(tabs, sheets.items()):
                    with tab:
                        if frame.empty:
                            st.caption(f"{name} is empty.")
                        else:
                            st.dataframe(frame, width="stretch", height=420)

        elif suffix == ".csv":
            frame = pd.read_csv(path, nrows=1000)
            st.dataframe(frame, width="stretch", height=420)

        elif suffix in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="replace")[:30_000]
            with st.container(height=520, border=True):
                st.markdown(text)
        else:
            st.info("No preview available for this file type.")
    except Exception as exc:
        st.warning(f"Preview unavailable: {exc}")

    # MMD download is handled inside the diagram toolbar; skip the bottom bar.
    if not (lower_name.endswith(".diagram.json") or suffix == ".mmd"):
        st.download_button(
            f"Download {path.name}",
            data=path.read_bytes(),
            file_name=path.name,
            mime=MIME_TYPES.get(suffix, "application/octet-stream"),
            key=f"{key_prefix}_download_{path.name}",
            icon=":material/download:",
            width="stretch",
        )


def _render_message_artifacts(names: list[str], key_prefix: str) -> None:
    paths: list[Path] = []
    for name in names:
        path = OUTPUT_DIR / name
        if not path.exists():
            st.caption(f"Artifact no longer exists: {name}")
            continue
        paths.append(path)
    diagram_stems = {path.stem for path in paths if path.suffix.lower() == ".mmd"}
    for path in paths:
        suffix = path.suffix.lower()
        lower_name = path.name.lower()
        if lower_name.endswith(".diagram.json"):
            # Diagram metadata is already embedded in the diagram card's
            # "View Mermaid & JSON source" drawer; never render a second box.
            continue
        if suffix == ".md" and path.stem in diagram_stems:
            # README-ready companion is still in outputs/ and the sidebar; keep
            # the chat focused on the rendered diagram itself.
            continue
        if suffix == ".mmd":
            # Everything (title, toolbar, stage, source drawer) lives inside
            # the self-contained iframe rendered by _render_artifact.
            _render_artifact(path, f"{key_prefix}_{path.name}")
        elif suffix in {".png", ".pdf"}:
            with st.container(border=True):
                st.markdown(
                    f"{_file_icon(path.name)} **{html.escape(path.name)}**"
                )
                _render_artifact(path, f"{key_prefix}_{path.name}")
        else:
            with st.expander(path.name, icon=_file_icon(path.name)):
                _render_artifact(path, f"{key_prefix}_{path.name}")


def _message_time(message: dict[str, Any]) -> str:
    raw = message.get("ts")
    if not isinstance(raw, str):
        return ""
    try:
        moment = datetime.fromisoformat(raw)
    except ValueError:
        return ""
    return moment.astimezone().strftime("%I:%M %p").lstrip("0")


def format_msg_time(iso_str: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_str)
    except (TypeError, ValueError):
        return ""
    time_part = dt.strftime("%I:%M %p").lstrip("0")
    if dt.date() == datetime.now().date():
        return time_part
    return f"{dt.strftime('%b')} {dt.day}, {time_part}"


def _format_message_time(message: dict[str, Any]) -> str:
    created_at = message.get("created_at")
    if isinstance(created_at, str) and created_at:
        formatted = format_msg_time(created_at)
        if formatted:
            return formatted
    return str(message.get("timestamp") or "")


def _copy_to_clipboard(text: str) -> None:
    """Copy text via the clipboard API (localhost is a secure context)."""
    payload = json.dumps(text).replace("</", "<\\/")
    st.html(
        "<script>navigator.clipboard.writeText(" + payload + ");</script>",
        unsafe_allow_javascript=True,
    )
    st.toast("Copied to clipboard", icon=":material/check:")


def _render_user_quote(quote: Any) -> None:
    """Quoted context rendered inside a user message that replies to an answer."""
    if isinstance(quote, dict) and str(quote.get("text") or "").strip():
        st.markdown(
            f'<div class="quote-in-bubble">'
            f"{html.escape(_compact_text(quote['text'], 300))}</div>",
            unsafe_allow_html=True,
        )


def _relative_time(ts: Any) -> str:
    if not ts:
        return ""
    try:
        moment = datetime.fromisoformat(str(ts))
    except ValueError:
        return ""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    delta = (datetime.now(timezone.utc) - moment.astimezone(timezone.utc)).total_seconds()
    if delta < 60:
        return "Just now"
    if delta < 3600:
        return f"{int(delta // 60)}m ago"
    if delta < 86400:
        return f"{int(delta // 3600)}h ago"
    return moment.astimezone().strftime("%b %d")


def _fill_composer(text: str) -> None:
    payload = json.dumps(text).replace("</", "<\\/")
    st.html(
        "<script>"
        "(() => {"
        "  const text = " + payload + ";"
        "  const ta = document.querySelector('[data-testid=\"stChatInputTextArea\"]');"
        "  if (!ta) return;"
        "  const proto = ta.tagName === 'TEXTAREA'"
        "    ? window.HTMLTextAreaElement.prototype"
        "    : window.HTMLDivElement.prototype;"
        "  const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;"
        "  if (setter) { setter.call(ta, text); } else { ta.textContent = text; }"
        "  ta.dispatchEvent(new Event('input', { bubbles: true }));"
        "  ta.focus();"
        "})();"
        "</script>",
        unsafe_allow_javascript=True,
    )


def _render_user_actions(chat: dict[str, Any], message: dict[str, Any], idx: int) -> None:
    """Timestamp and edit/regenerate/copy icons below the latest user bubble."""
    content = str(message.get("content") or "")
    timestamp = _format_message_time(message)
    with st.container(
        horizontal=True,
        vertical_alignment="center",
        gap="xsmall",
        key=f"user_actions_{chat['id']}_{idx}",
    ):
        if timestamp:
            st.markdown(
                f'<span class="msg-time">{html.escape(timestamp)}</span>',
                unsafe_allow_html=True,
            )
        if st.button(
            "Regenerate",
            key=f"user_regen_{chat['id']}_{idx}",
            icon=":material/refresh:",
            type="tertiary",
            width="content",
            help="Regenerate response",
        ):
            chat["messages"] = chat["messages"][: idx + 1]
            _save_chats()
            st.session_state.regenerate_turn = True
            st.rerun()
        if st.button(
            "Edit",
            key=f"user_edit_{chat['id']}_{idx}",
            icon=":material/edit:",
            type="tertiary",
            width="content",
            help="Edit message",
        ):
            _fill_composer(content)
        if st.button(
            "Copy",
            key=f"user_copy_{chat['id']}_{idx}_{message.get('ts', '')}",
            icon=":material/content_copy:",
            type="tertiary",
            width="content",
            help="Copy message",
        ):
            _copy_to_clipboard(content)


def _render_agent_header() -> None:
    """Emerald 'AI' avatar + label shown above each assistant answer."""
    st.markdown(
        '<div class="agent-header"><div class="agent-avatar">AI</div>'
        "<span>Your Best Personal Assistant</span></div>",
        unsafe_allow_html=True,
    )


def _speak_text(text: str) -> None:
    """Read text aloud in the browser via the Web Speech API."""
    payload = json.dumps(text).replace("</", "<\\/")
    st.html(
        "<script>"
        "(() => {"
        "  const text = " + payload + ";"
        "  if (!('speechSynthesis' in window)) return;"
        "  window.speechSynthesis.cancel();"
        "  window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));"
        "})();"
        "</script>",
        unsafe_allow_javascript=True,
    )


def _render_message_actions(chat: dict[str, Any], message: dict[str, Any], idx: int) -> None:
    """Icon action bar below each answer: copy, read aloud, feedback, regenerate."""
    is_last = idx == len(chat["messages"]) - 1
    content = str(message.get("content") or "")
    with st.container(
        horizontal=True,
        vertical_alignment="center",
        gap="xsmall",
        key=f"actions_{chat['id']}_{idx}",
    ):
        if st.button(
            "Copy",
            key=f"copy_{chat['id']}_{idx}_{message.get('ts', '')}",
            icon=":material/content_copy:",
            type="tertiary",
            width="content",
            help="Copy this answer to the clipboard",
        ):
            _copy_to_clipboard(content)

        if st.button(
            "Read aloud",
            key=f"read_{chat['id']}_{idx}_{message.get('ts', '')}",
            icon=":material/volume_up:",
            type="tertiary",
            width="content",
            help="Read this answer aloud",
        ):
            _speak_text(content)

        if not message.get("error"):
            value = st.feedback(
                "thumbs",
                key=f"fb_{chat['id']}_{idx}_{message.get('ts', '')}",
                default=message.get("feedback"),
            )
            if value != message.get("feedback"):
                message["feedback"] = value
                _save_chats()

        if is_last and st.button(
            "Regenerate",
            key=f"regen_{chat['id']}",
            icon=":material/refresh:",
            type="tertiary",
            width="content",
            help="Re-run the assistant on the last message",
        ):
            if chat["messages"] and chat["messages"][-1].get("role") == "assistant":
                chat["messages"].pop()
                _save_chats()
                st.session_state.regenerate_turn = True
            st.rerun()

        timestamp = _format_message_time(message)
        if timestamp:
            st.markdown(
                f'<span class="msg-time">{html.escape(timestamp)}</span>',
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
def _get_graph(model_key: str):
    from agents import graph as graph_module

    return graph_module.get_agent(model_key)


def _render_model_selector(chat: dict[str, Any]) -> str:
    current = resolve_model_key(chat.get("model"))
    if chat.get("model") != current:
        chat["model"] = current
        _save_chats()

    with st.container(key="model_dock"):
        with st.popover(
            "Agent · Select Models",
            key="model_picker",
            width="content",
        ):
            st.markdown(
                '<div class="model-menu-heading">Model</div>',
                unsafe_allow_html=True,
            )
            for option in model_options():
                configured = model_is_configured(option.key)
                is_current = option.key == current
                help_text = (
                    "Current model"
                    if is_current
                    else (
                        f"Requires {option.api_key_env} in .env"
                        if not configured
                        else f"Switch to {option.label}"
                    )
                )
                if st.button(
                    model_display_label(option.key),
                    key=f"model_choice_{option.key}",
                    icon=(
                        ":material/check:"
                        if is_current
                        else (
                            ":material/key_off:"
                            if not configured
                            else ":material/radio_button_unchecked:"
                        )
                    ),
                    type="secondary" if is_current else "tertiary",
                    width="stretch",
                    help=help_text,
                ):
                    if chat.get("model") != option.key:
                        chat["model"] = option.key
                        _save_chats()
                    st.rerun()

            if not model_is_configured(current):
                option = get_model_option(current)
                st.markdown(
                    f'<div class="model-menu-hint">Add <code>{html.escape(option.api_key_env)}</code> '
                    f"to <code>.env</code> and restart the app to use "
                    f"{html.escape(option.label)}.</div>",
                    unsafe_allow_html=True,
                )

    if model_is_configured(current):
        note = (
            '<div class="composer-note">AI can make mistakes. '
            "Double-check important information.</div>"
        )
    else:
        option = get_model_option(current)
        note = (
            '<div class="composer-note is-warning">Add '
            f"<code>{html.escape(option.api_key_env)}</code> to <code>.env</code> "
            f"and restart to use {html.escape(option.label)}.</div>"
        )
    st.markdown(note, unsafe_allow_html=True)
    return current


def _message_text_with_attachments(msg: dict[str, Any]) -> tuple[str, list[str]]:
    content = msg.get("content", "")
    text = content.strip() if isinstance(content, str) else str(content or "").strip()
    quote = msg.get("quote")
    if isinstance(quote, dict):
        quoted = _compact_text(quote.get("text", ""), 1500)
        if quoted:
            prefix = (
                "The user is replying to your previous message. Quoted part:\n"
                f'"""\n{quoted}\n"""\nAnswer the user\'s follow-up question about it.'
            )
            text = f"{prefix}\n\n{text}" if text else prefix
    attachments = [str(name) for name in (msg.get("attachments") or []) if name]
    if attachments:
        marker = "Attached file(s) saved in outputs/:\n" + "\n".join(
            f"- outputs/{name}" for name in attachments
        )
        text = f"{text}\n\n{marker}" if text else marker
    return text, attachments


def _to_langchain_messages(messages: list[dict[str, Any]]):
    from langchain_core.messages import AIMessage, HumanMessage

    valid = [msg for msg in messages if not msg.get("error")][-20:]
    latest_user_idx = max(
        (idx for idx, msg in enumerate(valid) if msg.get("role") == "user"),
        default=-1,
    )

    lc_messages = []
    for idx, msg in enumerate(valid):
        text, attachments = _message_text_with_attachments(msg)
        if not text:
            continue
        if msg.get("role") == "user":
            blocks: list[dict[str, Any]] = []
            if idx == latest_user_idx and attachments:
                image_urls = []
                for name in attachments:
                    if Path(name).suffix.lower() in IMAGE_SUFFIXES:
                        url = image_data_url(OUTPUT_DIR / name)
                        if url:
                            image_urls.append(url)
                if image_urls:
                    blocks.append({"type": "text", "text": text})
                    blocks.extend(
                        {"type": "image_url", "image_url": {"url": url}}
                        for url in image_urls
                    )
            lc_messages.append(HumanMessage(content=blocks or text))
        elif msg.get("role") == "assistant":
            lc_messages.append(AIMessage(content=text))
    return lc_messages


def _stringify_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if text:
                    parts.append(str(text))
        return "\n".join(parts).strip()
    return str(content or "")


def _tool_call_parts(call: Any) -> tuple[str | None, Any, str | None]:
    if isinstance(call, dict):
        return call.get("name"), call.get("args") or {}, call.get("id")
    return (
        getattr(call, "name", None),
        getattr(call, "args", None) or {},
        getattr(call, "id", None),
    )


def _process_trace_message(
    msg: Any,
    trace: list[dict[str, Any]],
    pending: dict[str, dict[str, Any]],
    seen_calls: set[str],
    on_change=None,
) -> bool:
    msg_type = getattr(msg, "type", None)
    changed = False

    if msg_type == "ai":
        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:
            return False
        thought = _compact_text(_stringify_content(getattr(msg, "content", "")), 500)
        if thought and (not trace or trace[-1] != {"type": "thought", "text": thought}):
            trace.append({"type": "thought", "text": thought})
            changed = True
        for call in tool_calls:
            name, args, call_id = _tool_call_parts(call)
            if call_id and call_id in seen_calls:
                continue
            if call_id:
                seen_calls.add(call_id)
            step = {
                "type": "tool",
                "id": call_id,
                "name": name or "tool",
                "label": _tool_action_label(name),
                "args": _format_tool_args(args),
                "status": "running",
                "result": "",
            }
            trace.append(step)
            if call_id:
                pending[call_id] = step
            changed = True
    elif msg_type == "tool":
        call_id = getattr(msg, "tool_call_id", None)
        name = getattr(msg, "name", None)
        step = pending.pop(call_id, None) if call_id else None
        if step is None:
            for candidate in reversed(trace):
                if (
                    candidate.get("type") == "tool"
                    and candidate.get("status") == "running"
                    and (not name or candidate.get("name") == name)
                ):
                    step = candidate
                    break
        if step is not None and step.get("status") != "running":
            return False
        if step is None:
            step = {
                "type": "tool",
                "id": call_id,
                "name": name or "tool",
                "label": _tool_action_label(name),
                "args": "",
                "status": "running",
                "result": "",
            }
            trace.append(step)
        status = getattr(msg, "status", None)
        step["status"] = "error" if status == "error" else "done"
        step["result"] = _preview_text(
            _stringify_content(getattr(msg, "content", "")), 600
        )
        changed = True

    if changed and on_change is not None:
        on_change(trace)
    return changed


def _provider_error_detail(exc: BaseException) -> str:
    body = getattr(exc, "body", None)
    candidates: list[str] = []
    if isinstance(body, dict):
        for key in ("detail", "message"):
            value = body.get(key)
            if isinstance(value, str) and value.strip():
                candidates.append(value.strip())
        nested = body.get("error")
        if isinstance(nested, dict):
            for key in ("message", "detail"):
                value = nested.get(key)
                if isinstance(value, str) and value.strip():
                    candidates.append(value.strip())
        elif isinstance(nested, str) and nested.strip():
            candidates.append(nested.strip())
    if not candidates:
        text = str(exc).strip()
        if " - " in text:
            tail = text.split(" - ", 1)[1].strip()
            if tail and not tail.lower().startswith("error code:"):
                candidates.append(tail)
        elif text and not text.lower().startswith("error code:"):
            candidates.append(text)
    for candidate in candidates:
        cleaned = _compact_text(candidate, 360)
        if cleaned:
            return cleaned
    return ""


def _agent_error_message(exc: BaseException, model_key: str) -> str:
    option = get_model_option(model_key)
    if isinstance(exc, ModelConfigError):
        return str(exc)

    model_id = model_id_for(option)
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    detail = _provider_error_detail(exc)
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        status = None

    if status == 404 or "modelnotfound" in name:
        message = (
            f"{option.label} could not find `{model_id}` with the configured API key. "
            f"Update `{option.model_env}` in .env to a model available to your "
            f"{option.label} account, then restart the app."
        )
        if detail:
            message += f" Provider detail: {detail}"
        return message
    if status in (401, 403) or "authentication" in name or "permissiondenied" in name:
        return (
            f"{option.label} rejected the API key. Check `{option.api_key_env}` in .env "
            "and restart the app."
        )
    if status == 429 or "ratelimit" in name:
        return (
            f"{option.label} is rate limiting requests. Wait a moment or switch "
            "models in the picker."
        )
    if status == 400 or "badrequest" in name:
        suffix = f": {detail}" if detail else "."
        return f"{option.label} rejected the request{suffix}"
    if status is not None and status >= 500:
        return (
            f"{option.label} is having a server problem (HTTP {status}). "
            "Try again shortly or switch models."
        )
    if "timeout" in name or "timed out" in text:
        return (
            f"{option.label} timed out while responding. Try again or switch "
            "models in the picker."
        )
    if "connection" in name or "connect" in text:
        return f"Could not reach {option.label}. Check your network and try again."
    reason = detail or _compact_text(str(exc), 300) or "unknown error"
    return f"{option.label} request failed: {reason}"


def _run_assistant_turn(chat: dict[str, Any], model_key: str) -> None:
    """Render the assistant reply for the current history, then persist and rerun."""
    with st.chat_message("assistant", avatar=_avatar("assistant")):
        _render_agent_header()
        live_trace: list[dict[str, Any]] = []
        with st.status("Thinking…", expanded=True) as agent_status:
            live_placeholder = agent_status.empty()

            def _on_trace(trace_snapshot: list[dict[str, Any]]) -> None:
                live_trace[:] = trace_snapshot
                if trace_snapshot:
                    last = trace_snapshot[-1]
                    if last.get("type") == "tool":
                        action = str(last.get("label") or "Using a tool")
                        suffix = "…" if last.get("status") == "running" else " · done"
                        agent_status.update(label=f"{action}{suffix}")
                    elif last.get("type") == "thought":
                        agent_status.update(label="Planning next step…")
                    live_placeholder.markdown(
                        _activity_html(trace_snapshot), unsafe_allow_html=True
                    )

            try:
                started = time.monotonic()
                content, artifacts, used_tools, trace = _run_agent(
                    chat["messages"], model_key, on_trace=_on_trace
                )
                elapsed_s = round(time.monotonic() - started, 1)
                agent_status.update(
                    label="Response ready", state="complete", expanded=False
                )
                assistant_message = {
                    "role": "assistant",
                    "content": content,
                    "model": model_key,
                    "artifacts": artifacts,
                    "tools": used_tools,
                    "trace": trace,
                    "elapsed_s": elapsed_s,
                    "created_at": datetime.now().isoformat(),
                    "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
            except Exception as exc:
                agent_status.update(
                    label="Request failed", state="error", expanded=False
                )
                assistant_message = {
                    "role": "assistant",
                    "content": _agent_error_message(exc, model_key),
                    "error": True,
                    "model": model_key,
                    "artifacts": [],
                    "tools": [],
                    "trace": live_trace,
                    "created_at": datetime.now().isoformat(),
                    "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }

    chat["messages"].append(assistant_message)
    _save_chats()
    st.session_state.scroll_to_latest = True
    st.rerun()


def _run_agent(
    messages: list[dict[str, Any]],
    model_key: str,
    on_trace=None,
) -> tuple[str, list[str], list[str], list[dict[str, Any]]]:
    before = _snapshot_outputs()
    payload = {"messages": _to_langchain_messages(messages)}
    agent = _get_graph(model_key)

    trace: list[dict[str, Any]] = []
    pending: dict[str, dict[str, Any]] = {}
    seen_calls: set[str] = set()
    collected: list[Any] = []
    final_state: dict[str, Any] | None = None

    stream_fn = getattr(agent, "stream", None)
    if callable(stream_fn):
        for chunk in stream_fn(payload, stream_mode=["updates", "values"]):
            if isinstance(chunk, tuple) and len(chunk) == 2:
                mode, data = chunk
            else:
                mode, data = "updates", chunk

            if mode == "values":
                if isinstance(data, dict) and isinstance(data.get("messages"), list):
                    final_state = data
                continue

            if mode != "updates" or not isinstance(data, dict):
                continue
            for node, update in data.items():
                if node == "trim_chat_history.before_model":
                    continue
                if not isinstance(update, dict):
                    continue
                update_messages = update.get("messages")
                if not isinstance(update_messages, list):
                    continue
                for msg in update_messages:
                    collected.append(msg)
                    _process_trace_message(
                        msg, trace, pending, seen_calls, on_change=on_trace
                    )

        if final_state is not None:
            result_messages = final_state.get("messages", [])
        else:
            result_messages = collected
    else:
        result = agent.invoke(payload)
        result_messages = result.get("messages", [])
        last_human = max(
            (
                idx
                for idx, msg in enumerate(result_messages)
                if getattr(msg, "type", None) == "human"
            ),
            default=-1,
        )
        new_messages = (
            result_messages[last_human + 1 :] if last_human >= 0 else result_messages
        )
        for msg in new_messages:
            _process_trace_message(msg, trace, pending, seen_calls)
        if trace and on_trace is not None:
            on_trace(trace)

    final = result_messages[-1] if result_messages else None
    content = _stringify_content(getattr(final, "content", "")) if final else ""
    if not content.strip():
        content = "Done."

    used_tools: list[str] = []
    for step in trace:
        if step.get("type") != "tool":
            continue
        name = str(step.get("name") or "")
        if name and name not in used_tools:
            used_tools.append(name)

    after = _snapshot_outputs()
    artifacts = [
        name
        for name, mtime in sorted(after.items(), key=lambda item: item[1])
        if name not in before or mtime > before[name] + 1e-6
    ]
    return content, artifacts, used_tools, trace


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
chat = _active_chat()

with st.sidebar:
    st.markdown(
        """
<div class="brand">
  <div class="brand-title"><span class="brand-dot"></span><span class="brand-name">iColdPlayer</span></div>
  <span class="status-pill">Ready</span>
</div>
""",
        unsafe_allow_html=True,
    )

    if st.button(
        "New Session",
        icon=":material/add:",
        type="primary",
        width="stretch",
        key="new_chat",
    ):
        # Start an ephemeral chat: not persisted to the sidebar until the user
        # sends their first message (like other AI chat frontends).
        st.session_state.temp_chat = True
        st.session_state.temp_chat_model = chat.get("model")
        st.session_state.active_chat = "__temp__"
        st.session_state.pop("preview_file", None)
        st.rerun()

    st.markdown('<div class="sidebar-label">Recent Tasks</div>', unsafe_allow_html=True)
    with st.container(gap="xsmall", key="chat_list"):
        for chat_item in st.session_state.chats:
            active = chat_item.get("id") == st.session_state.active_chat
            title = chat_item.get("title") or "New chat"
            col_open, col_delete = st.columns(
                [0.9, 0.1], gap="xsmall", vertical_alignment="center"
            )
            if col_open.button(
                title,
                key=f"{'active' if active else 'chat'}_chat_{chat_item['id']}",
                type="tertiary",
                width="stretch",
                wrap=False,
                help=title,
            ):
                st.session_state.temp_chat = False
                st.session_state.active_chat = chat_item["id"]
                st.session_state.pop("preview_file", None)
                st.rerun()
            if col_delete.button(
                "",
                icon=":material/close:",
                key=f"delete_chat_{chat_item['id']}",
                help="Delete chat",
                type="tertiary",
                width="stretch",
                size="small",
            ):
                st.session_state.chats = [
                    c
                    for c in st.session_state.chats
                    if c.get("id") != chat_item["id"]
                ]
                if not st.session_state.chats:
                    st.session_state.chats = [_new_chat(chat.get("model"))]
                if active:
                    st.session_state.active_chat = st.session_state.chats[0]["id"]
                _save_chats()
                st.rerun()

    _SIDEBAR_FILES(key="sidebar_file_actions", on_action_change=_on_sidebar_file_action)
    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
    uploaded_files, created_files = _session_file_groups(chat)
    total_files = len(uploaded_files) + len(created_files)
    with st.expander("SESSION FILES", expanded=False, key="session_files"):
        _render_session_file_group("Uploaded", uploaded_files, "uploaded")
        _render_session_file_group("Created by Agent", created_files, "created")
    st.html(
        "<script>"
        "(() => {"
        f"  const count = '{total_files}';"
        "  const apply = () => {"
        "    const summary = document.querySelector('.st-key-session_files summary');"
        "    if (summary) summary.setAttribute('data-count', count);"
        "  };"
        "  apply(); requestAnimationFrame(apply); setTimeout(apply, 80);"
        "})();"
        "</script>",
        unsafe_allow_javascript=True,
    )

    workspace = html.escape(str(Path.cwd()))
    st.markdown(
        f'<div class="sidebar-footer"><span class="sidebar-workspace" '
        f'title="{workspace}">Workspace: {workspace}</span>'
        '<span class="sidebar-connected">● Connected</span></div>',
        unsafe_allow_html=True,
    )

# The sidebar loop used `chat_item`; resolve the active chat again for the main view.
chat = _active_chat()


# ---------------------------------------------------------------------------
# Model switcher
# ---------------------------------------------------------------------------
selected_model = _render_model_selector(chat)


# ---------------------------------------------------------------------------
# Main preview panel
# ---------------------------------------------------------------------------
preview_name = st.session_state.get("preview_file")
if preview_name:
    preview_path = OUTPUT_DIR / preview_name
    if preview_path.exists():
        # Breathing room between the preview card and the chat message above it.
        st.markdown(
            '<div style="height: 16px;"></div>', unsafe_allow_html=True
        )
        with st.container(border=True):
            head_col, close_col = st.columns(
                [0.9, 0.1], gap="xsmall", vertical_alignment="center"
            )
            head_col.markdown(
                f"{_file_icon(preview_path.name)} "
                f"**{html.escape(preview_path.name)}**"
            )
            if close_col.button(
                "Close",
                key="close_preview",
                type="tertiary",
                width="stretch",
                size="small",
            ):
                st.session_state.pop("preview_file", None)
                st.rerun()
            _render_artifact(preview_path, "main_preview")
    else:
        st.session_state.pop("preview_file", None)


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------
title = chat.get("title") or "New chat"
st.markdown(
    f'<div class="chat-header">{html.escape(title)}</div>',
    unsafe_allow_html=True,
)
if not chat["messages"]:
    st.markdown(
        """
<div class="hero-wrap">
  <div class="hero-badge">✦</div>
  <h1 class="hero-title">How can I help you today?</h1>
  <p class="hero-sub">Ask about email, documents, research, or attach a file.</p>
</div>
""",
        unsafe_allow_html=True,
    )
    cols = st.columns(2, gap="small")
    for idx, (label, example_prompt, icon) in enumerate(EXAMPLE_PROMPTS):
        if cols[idx % 2].button(
            label,
            icon=icon,
            key=f"example_{idx}",
            width="stretch",
            type="secondary",
        ):
            st.session_state.pending_prompt = example_prompt
            st.rerun()
else:
    last_user_idx = max(
        (
            idx
            for idx, msg in enumerate(chat["messages"])
            if msg.get("role") == "user"
        ),
        default=-1,
    )
    for idx, message in enumerate(chat["messages"]):
        role = message.get("role", "assistant")
        content = message.get("content", "")
        with st.chat_message(role, avatar=_avatar(role)):
            if role == "user":
                _render_user_quote(message.get("quote"))
            if role == "assistant":
                _render_agent_header()
                trace = message.get("trace") or []
                tools = message.get("tools") or []
                if trace or tools:
                    _render_activity(
                        trace,
                        tools,
                        f"activity_{chat['id']}_{idx}",
                        elapsed=message.get("elapsed_s"),
                    )
            if message.get("error"):
                st.error(content or "Request failed.")
            elif content:
                st.markdown(content)
            if role == "user":
                _render_attachments(
                    message.get("attachments") or [],
                    f"attach_{chat['id']}_{idx}",
                )
            artifacts = message.get("artifacts") or []
            if artifacts:
                _render_message_artifacts(artifacts, f"msg_{chat['id']}_{idx}")
            if role == "assistant" and content:
                _render_message_actions(chat, message, idx)
        if role == "user" and idx == last_user_idx and content:
            _render_user_actions(chat, message, idx)

if st.session_state.pop("regenerate_turn", False):
    if chat["messages"] and chat["messages"][-1].get("role") == "user":
        _run_assistant_turn(chat, selected_model)

if st.session_state.pop("scroll_to_latest", False):
    _scroll_to_latest()

for upload_error in st.session_state.pop("upload_errors", []):
    st.warning(upload_error)

# Mount the selection-popup component on every run (invisible, height 0).
# Its on_quote_change callback stores mouse-selected text in
# st.session_state["quote"] before this script body continues.
_QUOTE_POPUP(
    key="st_quote_popup",
    data={"chat": chat["id"]},
    on_quote_change=_on_quote_change,
)

quote = st.session_state.get("quote")
if (
    isinstance(quote, dict)
    and quote.get("chat") == chat["id"]
    and str(quote.get("text") or "").strip()
):
    quoted_text = _compact_text(quote["text"], 160)
    with st.container(border=True, key="quote_banner"):
        quote_head, quote_cancel = st.columns(
            [0.92, 0.08], gap="xsmall", vertical_alignment="center"
        )
        quote_head.markdown(
            '<div class="quote-strip">'
            '<span class="quote-strip-icon">'
            '<svg viewBox="0 0 24 24" width="18" height="18" fill="none" '
            'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
            'stroke-linejoin="round"><path d="M15 5l7 7-7 7"/>'
            '<path d="M22 12H12a6 6 0 0 0-6 6v1"/></svg>'
            "</span>"
            f'<span class="quote-strip-text">“{html.escape(quoted_text)}”</span>'
            '<span class="quote-tag">Quote</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        quote_head.caption(f"Replying to: {quoted_text}")
        if quote_cancel.button(
            "Cancel",
            key="quote_cancel",
            icon=":material/close:",
            type="tertiary",
            width="content",
            size="small",
            help="Stop replying to this message",
        ):
            st.session_state.pop("quote", None)
            st.rerun()
    st.html(
        "<script>"
        "(() => {"
        "  const place = () => {"
        "    const banner = document.querySelector('.st-key-quote_banner');"
        "    const input = document.querySelector('[data-testid=\"stChatInput\"] > div')"
        "      || document.querySelector('[data-testid=\"stChatInput\"]');"
        "    if (!banner || !input) return;"
        "    const r = input.getBoundingClientRect();"
        "    banner.style.setProperty('position', 'fixed', 'important');"
        "    banner.style.setProperty('left', r.left + 'px', 'important');"
        "    banner.style.setProperty('right', 'auto', 'important');"
        "    banner.style.setProperty('width', r.width + 'px', 'important');"
        "    banner.style.setProperty('max-width', 'none', 'important');"
        "    banner.style.setProperty('transform', 'none', 'important');"
        "    banner.style.setProperty('bottom', (window.innerHeight - r.top) + 'px', 'important');"
        "    banner.style.setProperty('margin', '0', 'important');"
        "  };"
        "  place();"
        "  requestAnimationFrame(place);"
        "  setTimeout(place, 60);"
        "  setTimeout(place, 250);"
        "  window.addEventListener('resize', place);"
        "  const input = document.querySelector('[data-testid=\"stChatInput\"] > div')"
        "    || document.querySelector('[data-testid=\"stChatInput\"]');"
        "  if (input && window.ResizeObserver) {"
        "    if (window.__quoteBannerObserver) window.__quoteBannerObserver.disconnect();"
        "    window.__quoteBannerObserver = new ResizeObserver(place);"
        "    window.__quoteBannerObserver.observe(input);"
        "  }"
        "})();"
        "</script>",
        unsafe_allow_javascript=True,
    )

submission = st.chat_input(
    "Reply to Coding Agent...",
    accept_file="multiple",
    file_type=UPLOAD_FILE_TYPES,
    max_upload_size=25,
    submit_mode="disable",
)
pending_prompt = st.session_state.pop("pending_prompt", None)
prompt_text = ""
uploaded_files: list[Any] = []
if pending_prompt is not None:
    prompt_text = str(pending_prompt).strip()
elif submission is not None:
    prompt_text = (submission.text or "").strip()
    uploaded_files = list(submission.files or [])

if prompt_text or uploaded_files:
    # Convert the ephemeral chat into a real persisted chat on first message,
    # so it appears in the sidebar only after the user has actually sent something.
    if st.session_state.get("temp_chat"):
        new_chat = _new_chat(st.session_state.get("temp_chat_model"))
        st.session_state.chats.insert(0, new_chat)
        st.session_state.active_chat = new_chat["id"]
        st.session_state.temp_chat = False
        _save_chats()
        chat = _active_chat()

    attachment_names: list[str] = []
    upload_errors: list[str] = []
    for uploaded_file in uploaded_files:
        try:
            saved = save_upload(
                str(uploaded_file.name),
                uploaded_file.getvalue(),
                OUTPUT_DIR,
            )
            attachment_names.append(saved.name)
        except (ValueError, OSError) as exc:
            upload_errors.append(f"{uploaded_file.name}: {exc}")

    if upload_errors:
        st.session_state.upload_errors = upload_errors
    if not prompt_text and not attachment_names:
        st.rerun()

    user_message: dict[str, Any] = {
        "role": "user",
        "content": prompt_text,
        "created_at": datetime.now().isoformat(),
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    quote = st.session_state.pop("quote", None)
    if (
        isinstance(quote, dict)
        and quote.get("chat") == chat["id"]
        and str(quote.get("text") or "").strip()
    ):
        user_message["quote"] = {"text": str(quote["text"])[:4000]}
    if attachment_names:
        user_message["attachments"] = attachment_names
    chat["messages"].append(user_message)
    if chat.get("title", "New chat") == "New chat":
        fallback_title = (
            Path(attachment_names[0]).stem.replace("_", " ").replace("-", " ")
            if attachment_names
            else "New chat"
        )
        chat["title"] = _title_from_prompt(prompt_text or fallback_title)
    _save_chats()

    with st.chat_message("user", avatar=_avatar("user")):
        _render_user_quote(user_message.get("quote"))
        if prompt_text:
            st.markdown(prompt_text)
        _render_attachments(attachment_names, "attach_current")
    _scroll_to_latest()
    _run_assistant_turn(chat, selected_model)
