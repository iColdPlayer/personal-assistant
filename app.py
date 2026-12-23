from __future__ import annotations

import html
import json
import os
import sys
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

load_dotenv(ROOT / ".env")

import pandas as pd
import plotly.express as px
import streamlit as st

from agents.utils.media import IMAGE_SUFFIXES, image_data_url
from agents.utils.models import (
    default_model_key,
    get_model_option,
    model_display_label,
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

ARTIFACT_SUFFIXES = set(UPLOAD_SUFFIXES)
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
}
EXAMPLE_PROMPTS = [
    ("Check my latest emails", "Check my latest emails", ":material/mail:"),
    (
        "Create a revenue chart",
        "Create a bar chart of revenue: Jan 12, Feb 18, Mar 15, Apr 22",
        ":material/bar_chart:",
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

st.set_page_config(
    page_title="Personal Assistant",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
:root {
  --app-bg: #ffffff;
  --app-surface: #f8fafc;
  --app-surface-2: #f1f5f9;
  --app-border: #e2e8f0;
  --app-border-soft: #f1f5f9;
  --app-text: #0f172a;
  --app-muted: #64748b;
  --app-muted-2: #94a3b8;
  --app-accent: #4f46e5;
  --app-accent-hover: #4338ca;
  --app-accent-soft: #eef2ff;
}

/* Clean up Streamlit chrome */
[data-testid="stHeader"] { background: transparent !important; height: 2.25rem !important; }
[data-testid="stToolbar"],
[data-testid="stAppDeployButton"],
[data-testid="stMainMenu"],
[data-testid="stDecoration"],
#MainMenu,
footer { display: none !important; }
[data-testid="stAppViewContainer"] { background: var(--app-bg); }
[data-testid="stMainBlockContainer"] {
  max-width: 840px !important;
  padding: 0.75rem 1.5rem 4.5rem !important;
}
[data-testid="stBottomBlockContainer"] {
  max-width: 840px !important;
  margin-left: auto !important;
  margin-right: auto !important;
  padding: 0.35rem 1.5rem 1rem !important;
}
[data-testid="stBottom"] {
  background: linear-gradient(180deg, rgba(255,255,255,0) 0%, #fff 30%) !important;
}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] { gap: 0.6rem !important; }
[data-testid="stMarkdownContainer"]:has(> .brand),
[data-testid="stMarkdownContainer"]:has(> .sidebar-label),
[data-testid="stMarkdownContainer"]:has(> .sidebar-footer),
[data-testid="stMarkdownContainer"]:has(> .hero-wrap),
[data-testid="stMarkdownContainer"]:has(> .chat-header),
[data-testid="stMarkdownContainer"]:has(> .model-bar-label),
[data-testid="stMarkdownContainer"]:has(> .model-hint),
[data-testid="stMarkdownContainer"]:has(> .tool-row) {
  margin-bottom: 0 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
  width: 268px !important;
  min-width: 268px !important;
  background: var(--app-surface) !important;
  border-right: 1px solid var(--app-border) !important;
}
[data-testid="stSidebarContent"] { padding: 0 !important; }
[data-testid="stSidebarHeader"] {
  height: 2rem !important;
  margin: 0 !important;
  padding: 0.25rem 0.35rem 0 0 !important;
}
[data-testid="stSidebarUserContent"] {
  padding: 0.2rem 0.75rem 1rem !important;
}
[data-testid="stSidebarUserContent"] [data-testid="stVerticalBlock"] { gap: 0.35rem !important; }
[data-testid="stSidebarCollapseButton"] button { color: var(--app-muted-2) !important; }

.brand { display: flex; align-items: center; gap: 10px; padding: 2px 2px 8px; }
.brand-mark {
  width: 30px; height: 30px; border-radius: 9px;
  display: flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, #4f46e5, #7c3aed);
  color: #fff; font-size: 15px; line-height: 1;
  box-shadow: 0 3px 8px rgba(79, 70, 229, 0.25);
}
.brand-name { font-size: 14px; font-weight: 650; color: var(--app-text); line-height: 1.2; letter-spacing: -0.01em; }
.brand-sub { font-size: 10.5px; color: var(--app-muted-2); margin-top: 2px; }
.sidebar-label {
  font-size: 10.5px; font-weight: 600; letter-spacing: 0.06em;
  text-transform: uppercase; color: var(--app-muted-2);
  margin: 10px 2px 2px;
}
.sidebar-footer {
  font-size: 10.5px; color: var(--app-muted-2);
  margin-top: 12px; padding: 10px 2px 0;
  border-top: 1px solid var(--app-border);
}

[data-testid="stSidebar"] button {
  justify-content: flex-start !important;
  text-align: left !important;
  min-height: 31px !important;
  padding: 4px 9px !important;
  border-radius: 8px !important;
  font-size: 12.5px !important;
  line-height: 1.25 !important;
  transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}
[data-testid="stSidebar"] button p { text-align: left !important; font-size: 12.5px !important; font-weight: 500; }
[data-testid="stSidebar"] button > div,
[data-testid="stSidebar"] button > div > span {
  justify-content: flex-start !important;
  width: 100% !important;
  text-align: left !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] {
  color: #475569 !important;
  border: 1px solid transparent !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"]:hover {
  background: #edf1f7 !important;
  color: var(--app-text) !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-tertiary"] p {
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}

.st-key-new_chat button {
  justify-content: center !important;
  text-align: center !important;
  min-height: 35px !important;
  background: var(--app-accent) !important;
  border: 1px solid var(--app-accent) !important;
  color: #fff !important;
  box-shadow: 0 2px 6px rgba(79, 70, 229, 0.22);
}
.st-key-new_chat button:hover {
  background: var(--app-accent-hover) !important;
  border-color: var(--app-accent-hover) !important;
}
.st-key-new_chat button p { color: #fff !important; font-weight: 600 !important; text-align: center !important; }
.st-key-new_chat button > div,
.st-key-new_chat button > div > span {
  justify-content: center !important;
  text-align: center !important;
}
.st-key-new_chat button [data-testid="stIconMaterial"] { color: #fff !important; }

[class*="st-key-delete_chat_"] button > div,
[class*="st-key-delete_chat_"] button > div > span {
  justify-content: center !important;
  width: auto !important;
}

[class*="st-key-active_chat_"] button {
  background: var(--app-accent-soft) !important;
  border: 1px solid #c7d2fe !important;
  color: #3730a3 !important;
}
[class*="st-key-active_chat_"] button:hover { background: #e0e7ff !important; }
[class*="st-key-active_chat_"] button p { color: #3730a3 !important; font-weight: 600 !important; }

[class*="st-key-delete_chat_"] button {
  width: 26px !important;
  min-width: 26px !important;
  min-height: 26px !important;
  padding: 2px !important;
  color: var(--app-muted-2) !important;
  opacity: 0.5;
}
[class*="st-key-delete_chat_"] button:hover {
  color: #dc2626 !important;
  background: #fef2f2 !important;
  opacity: 1;
}
[class*="st-key-delete_chat_"] button [data-testid="stIconMaterial"] { font-size: 16px !important; }

/* Model switcher */
.model-bar-label {
  display: flex; align-items: center; gap: 7px;
  font-size: 10.5px; font-weight: 600; letter-spacing: 0.06em;
  text-transform: uppercase; color: var(--app-muted-2);
  white-space: nowrap; padding: 2px 0;
}
.model-bar-label::before {
  content: ""; width: 6px; height: 6px; border-radius: 999px;
  background: var(--app-accent); box-shadow: 0 0 0 3px var(--app-accent-soft);
}
[class*="st-key-model_select_"] [role="group"] {
  min-height: 34px !important;
  padding: 3px 10px !important;
  border-radius: 9px !important;
  border: 1px solid var(--app-border) !important;
  background: #fff !important;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
}
[class*="st-key-model_select_"] [role="group"]:hover {
  border-color: #c7d2fe !important;
}
[class*="st-key-model_select_"] [role="group"]:focus-within {
  border-color: #a5b4fc !important;
  box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.1) !important;
}
[class*="st-key-model_select_"] input {
  font-size: 12.5px !important;
  font-weight: 500 !important;
  color: #334155 !important;
}
.model-hint {
  font-size: 11px; line-height: 1.45; color: #92400e;
  background: #fffbeb; border: 1px solid #fde68a;
  border-radius: 8px; padding: 5px 9px; margin-top: -2px;
}
.model-hint code {
  font-size: 10.5px; background: #fef3c7; color: #78350f;
  border-radius: 4px; padding: 1px 4px;
}

/* Hero / empty chat */
.hero-wrap { text-align: center; padding: 2.4rem 0 1.4rem; }
.hero-badge {
  width: 42px; height: 42px; margin: 0 auto 14px;
  border-radius: 12px; display: flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, #4f46e5, #7c3aed);
  color: #fff; font-size: 20px; line-height: 1;
  box-shadow: 0 8px 20px rgba(79, 70, 229, 0.22);
}
.hero-title {
  font-size: clamp(1.5rem, 3vw, 2rem); font-weight: 650;
  color: var(--app-text); margin: 0; letter-spacing: -0.03em;
}
.hero-sub {
  color: var(--app-muted); font-size: 0.9rem;
  margin: 0.45rem auto 0; max-width: 480px; line-height: 1.5;
}

[class*="st-key-example_"] button {
  justify-content: flex-start !important;
  background: #fff !important;
  border: 1px solid var(--app-border) !important;
  color: #334155 !important;
  border-radius: 10px !important;
  padding: 9px 12px !important;
  min-height: 40px !important;
  font-size: 12.5px !important;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
[class*="st-key-example_"] button:hover {
  border-color: #c7d2fe !important;
  background: var(--app-surface) !important;
  color: #3730a3 !important;
  box-shadow: 0 2px 8px rgba(79, 70, 229, 0.08);
}
[class*="st-key-example_"] button > div,
[class*="st-key-example_"] button > div > span {
  justify-content: flex-start !important;
  width: 100% !important;
  text-align: left !important;
}
[class*="st-key-example_"] button p { font-size: 12.5px !important; font-weight: 500 !important; text-align: left !important; }
[class*="st-key-example_"] button [data-testid="stIconMaterial"] {
  color: #6366f1 !important;
  font-size: 18px !important;
}

/* Chat stream */
.chat-header {
  display: flex; align-items: center; gap: 8px;
  font-size: 13px; font-weight: 600; color: #334155;
  padding: 2px 0 8px; margin: 0;
  border-bottom: 1px solid var(--app-border-soft);
}
.chat-header-dot {
  width: 6px; height: 6px; border-radius: 999px;
  background: var(--app-accent);
  box-shadow: 0 0 0 3px var(--app-accent-soft);
}

[data-testid="stChatMessage"] {
  background: transparent !important;
  border: 0 !important;
  border-radius: 10px !important;
  padding: 4px 6px !important;
  margin: 0 !important;
  gap: 10px !important;
  align-items: flex-start !important;
}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {
  background: var(--app-surface) !important;
  border: 1px solid var(--app-border-soft) !important;
  padding: 8px 12px !important;
}
[data-testid="stChatMessageContent"] {
  padding: 0 !important;
  margin: 1px 0 !important;
  gap: 0.25rem !important;
}
[data-testid="stChatMessage"] [data-testid="stVerticalBlock"] { gap: 0.25rem !important; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
  margin-bottom: 0 !important;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
  margin: 0 0 0.35rem !important;
  line-height: 1.55 !important;
  font-size: 0.875rem !important;
  color: #1e293b;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p:last-child { margin-bottom: 0 !important; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ul {
  margin: 0.25rem 0 0.35rem !important;
  padding-left: 1.15rem !important;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {
  margin: 0.15rem 0 !important;
  font-size: 0.875rem !important;
  line-height: 1.5 !important;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li p { margin: 0 !important; }

[data-testid^="stChatMessageAvatar"] {
  width: 28px !important;
  height: 28px !important;
  min-width: 28px !important;
  border-radius: 8px !important;
  background: var(--app-accent-soft) !important;
  color: var(--app-accent) !important;
}
[data-testid^="stChatMessageAvatar"] span {
  color: var(--app-accent) !important;
  font-size: 17px !important;
}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid^="stChatMessageAvatar"] {
  background: #eef2f7 !important;
}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid^="stChatMessageAvatar"] span {
  color: #475569 !important;
}

.tool-row { display: flex; flex-wrap: wrap; gap: 5px; margin: 0; }
.tool-chip {
  font-size: 10.5px; font-weight: 500; color: var(--app-muted);
  background: var(--app-surface-2); border: 1px solid var(--app-border);
  padding: 1px 7px; border-radius: 999px; line-height: 1.5;
}

[class*="st-key-attach_"] button {
  min-height: 26px !important;
  padding: 2px 9px !important;
  border-radius: 8px !important;
  background: #fff !important;
  border: 1px solid var(--app-border) !important;
  color: #475569 !important;
  box-shadow: none !important;
}
[class*="st-key-attach_"] button:hover {
  border-color: #c7d2fe !important;
  background: var(--app-accent-soft) !important;
  color: #3730a3 !important;
}
[class*="st-key-attach_"] button > div,
[class*="st-key-attach_"] button > div > span {
  justify-content: flex-start !important;
  text-align: left !important;
}
[class*="st-key-attach_"] button p {
  font-size: 11.5px !important;
  font-weight: 500 !important;
  text-align: left !important;
}
[class*="st-key-attach_"] button [data-testid="stIconMaterial"] {
  font-size: 15px !important;
  color: #6366f1 !important;
}

/* Expanders, previews, downloads */
[data-testid="stExpander"] { border: 0 !important; }
[data-testid="stExpander"] details {
  border: 1px solid var(--app-border) !important;
  border-radius: 10px !important;
  background: #fff !important;
}
[data-testid="stExpander"] summary {
  padding: 0.5rem 0.75rem !important;
  font-size: 0.78rem !important;
  color: #475569 !important;
}
[data-testid="stExpander"] summary:hover { background: var(--app-surface) !important; }
[data-testid="stDownloadButton"] button {
  min-height: 32px !important;
  font-size: 12px !important;
}

/* Chat input */
[data-testid="stChatInput"] > div {
  background: #fff !important;
  border: 1px solid var(--app-border) !important;
  border-radius: 13px !important;
  padding: 7px 9px 7px 13px !important;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05) !important;
  transition: border-color 0.15s ease, box-shadow 0.15s ease;
}
[data-testid="stChatInput"] > div:focus-within {
  border-color: #a5b4fc !important;
  box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.1), 0 2px 10px rgba(15, 23, 42, 0.05) !important;
}
[data-testid="stChatInputTextArea"] {
  font-size: 13.5px !important;
  color: var(--app-text) !important;
}
[data-testid="stChatInputTextArea"]::placeholder { color: var(--app-muted-2) !important; }
[data-testid="stChatInputWaveform"] { display: none !important; }
[data-testid="stChatInputFileUploadButton"] button { color: var(--app-muted) !important; border-radius: 8px !important; }
[data-testid="stChatInputFileUploadButton"] button:hover {
  color: var(--app-accent) !important;
  background: var(--app-accent-soft) !important;
}
[data-testid="stChatInputSubmitButton"] { border-radius: 8px !important; }
[data-testid="stChatInputSubmitButton"]:not(:disabled) {
  background: var(--app-accent) !important;
  color: #fff !important;
}
[data-testid="stChatInputSubmitButton"]:not(:disabled):hover { background: var(--app-accent-hover) !important; }

h1, h2, h3, h4, h5 { color: var(--app-text); letter-spacing: -0.02em; }
[data-testid="stCaptionContainer"] p { font-size: 11.5px; color: var(--app-muted-2); }
</style>
""",
    unsafe_allow_html=True,
)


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
def _list_artifacts() -> list[Path]:
    if not OUTPUT_DIR.exists():
        return []
    files = [
        p
        for p in OUTPUT_DIR.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in ARTIFACT_SUFFIXES
    ]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def _snapshot_outputs() -> dict[str, float]:
    snapshot: dict[str, float] = {}
    if not OUTPUT_DIR.exists():
        return snapshot
    for p in OUTPUT_DIR.iterdir():
        if (
            p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in ARTIFACT_SUFFIXES
        ):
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


def _render_artifact(path: Path, key_prefix: str) -> None:
    suffix = path.suffix.lower()
    try:
        if suffix in IMAGE_SUFFIXES:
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
            if not interactive:
                st.image(str(path), width="stretch")
            else:
                with st.expander("Original PNG export"):
                    st.image(str(path), width="stretch")

        elif suffix == ".pdf":
            st.pdf(str(path), height=560, key=f"{key_prefix}_pdf")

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
    for name in names:
        path = OUTPUT_DIR / name
        if not path.exists():
            st.caption(f"Artifact no longer exists: {name}")
            continue
        suffix = path.suffix.lower()
        with st.expander(
            name,
            icon=_file_icon(name),
            expanded=suffix in {".png", ".pdf"},
        ):
            _render_artifact(path, f"{key_prefix}_{name}")


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
def _get_graph(model_key: str):
    from agents import graph as graph_module

    return graph_module.get_agent(model_key)


def _render_model_selector(chat: dict[str, Any]) -> str:
    keys = [option.key for option in model_options()]
    current = resolve_model_key(chat.get("model"))
    if chat.get("model") != current:
        chat["model"] = current
        _save_chats()

    label_col, select_col = st.columns(
        [0.14, 0.86], gap="small", vertical_alignment="center"
    )
    label_col.markdown(
        '<div class="model-bar-label">Model</div>',
        unsafe_allow_html=True,
    )
    selected = select_col.selectbox(
        "Model",
        keys,
        index=keys.index(current),
        format_func=model_display_label,
        key=f"model_select_{chat['id']}",
        label_visibility="collapsed",
        help="Choose the model for this chat. Configure API keys in .env and restart.",
    )
    selected = resolve_model_key(selected)
    if selected != chat.get("model"):
        chat["model"] = selected
        _save_chats()

    if not model_is_configured(selected):
        option = get_model_option(selected)
        st.markdown(
            f'<div class="model-hint">Add <code>{option.api_key_env}</code> to '
            f"<code>.env</code> and restart the app to use {html.escape(option.label)}.</div>",
            unsafe_allow_html=True,
        )
    return selected


def _message_text_with_attachments(msg: dict[str, Any]) -> tuple[str, list[str]]:
    content = msg.get("content", "")
    text = content.strip() if isinstance(content, str) else str(content or "").strip()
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


def _run_agent(
    messages: list[dict[str, Any]], model_key: str
) -> tuple[str, list[str], list[str]]:
    before = _snapshot_outputs()
    result = _get_graph(model_key).invoke(
        {"messages": _to_langchain_messages(messages)}
    )
    result_messages = result.get("messages", [])

    final = result_messages[-1] if result_messages else None
    content = _stringify_content(getattr(final, "content", "")) if final else ""
    if not content.strip():
        content = "Done."

    last_human = max(
        (
            idx
            for idx, msg in enumerate(result_messages)
            if getattr(msg, "type", None) == "human"
        ),
        default=-1,
    )
    new_messages = result_messages[last_human + 1 :] if last_human >= 0 else result_messages
    used_tools: list[str] = []
    for msg in new_messages:
        for call in getattr(msg, "tool_calls", None) or []:
            name = call.get("name") if isinstance(call, dict) else getattr(call, "name", None)
            if name and name not in used_tools:
                used_tools.append(name)
        if getattr(msg, "type", None) == "tool":
            name = getattr(msg, "name", None)
            if name and name not in used_tools:
                used_tools.append(name)

    after = _snapshot_outputs()
    artifacts = [
        name
        for name, mtime in sorted(after.items(), key=lambda item: item[1])
        if name not in before or mtime > before[name] + 1e-6
    ]
    return content, artifacts, used_tools


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
chat = _active_chat()

with st.sidebar:
    st.markdown(
        """
<div class="brand">
  <div class="brand-mark">✦</div>
  <div>
    <div class="brand-name">Personal Assistant</div>
    <div class="brand-sub">Email · Docs · Research · Charts</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    if st.button(
        "New chat",
        icon=":material/add:",
        type="primary",
        width="stretch",
        key="new_chat",
    ):
        new_chat = _new_chat(chat.get("model"))
        st.session_state.chats.insert(0, new_chat)
        st.session_state.active_chat = new_chat["id"]
        st.session_state.pop("preview_file", None)
        _save_chats()
        st.rerun()

    st.markdown('<div class="sidebar-label">Chats</div>', unsafe_allow_html=True)
    with st.container(gap="xsmall"):
        for chat in st.session_state.chats:
            active = chat.get("id") == st.session_state.active_chat
            title = chat.get("title") or "New chat"
            col_open, col_delete = st.columns(
                [0.88, 0.12], gap="xsmall", vertical_alignment="center"
            )
            if col_open.button(
                title,
                key=f"{'active' if active else 'chat'}_chat_{chat['id']}",
                type="tertiary",
                width="stretch",
                wrap=False,
                help=title,
            ):
                st.session_state.active_chat = chat["id"]
                st.rerun()
            if col_delete.button(
                "",
                icon=":material/close:",
                key=f"delete_chat_{chat['id']}",
                help="Delete chat",
                type="tertiary",
                width="stretch",
                size="small",
            ):
                st.session_state.chats = [
                    c for c in st.session_state.chats if c.get("id") != chat["id"]
                ]
                if not st.session_state.chats:
                    st.session_state.chats = [_new_chat()]
                if active:
                    st.session_state.active_chat = st.session_state.chats[0]["id"]
                _save_chats()
                st.rerun()

    st.markdown(
        '<div class="sidebar-label">Files</div>',
        unsafe_allow_html=True,
    )
    files = _list_artifacts()
    if not files:
        st.caption("Files created by the assistant will appear here.")
    else:
        with st.container(gap="xsmall"):
            for path in files[:8]:
                if st.button(
                    path.name,
                    icon=_file_icon(path.name),
                    key=f"preview_file_{path.name}",
                    type="tertiary",
                    width="stretch",
                    wrap=False,
                    help=f"Preview {path.name}",
                ):
                    st.session_state.preview_file = path.name
                    st.rerun()
            if len(files) > 8:
                st.caption(f"+{len(files) - 8} more files in outputs/")

    st.markdown(
        '<div class="sidebar-footer">Local UI · Files live in outputs/</div>',
        unsafe_allow_html=True,
    )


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
    title = chat.get("title") or "New chat"
    st.markdown(
        f'<div class="chat-header"><span class="chat-header-dot"></span>'
        f"{html.escape(title)}</div>",
        unsafe_allow_html=True,
    )
    for idx, message in enumerate(chat["messages"]):
        role = message.get("role", "assistant")
        with st.chat_message(role, avatar=_avatar(role)):
            content = message.get("content", "")
            if message.get("error"):
                st.error(content or "Request failed.")
            elif content:
                st.markdown(content)
            if role == "user":
                _render_attachments(
                    message.get("attachments") or [],
                    f"attach_{chat['id']}_{idx}",
                )
            _render_tools(message.get("tools") or [])
            artifacts = message.get("artifacts") or []
            if artifacts:
                _render_message_artifacts(artifacts, f"msg_{chat['id']}_{idx}")

for upload_error in st.session_state.pop("upload_errors", []):
    st.warning(upload_error)

submission = st.chat_input(
    "Message or attach files…",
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

    user_message: dict[str, Any] = {"role": "user", "content": prompt_text}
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
        if prompt_text:
            st.markdown(prompt_text)
        _render_attachments(attachment_names, "attach_current")

    with st.chat_message("assistant", avatar=_avatar("assistant")):
        with st.spinner("Thinking…"):
            try:
                content, artifacts, used_tools = _run_agent(
                    chat["messages"], selected_model
                )
                assistant_message = {
                    "role": "assistant",
                    "content": content,
                    "model": selected_model,
                    "artifacts": artifacts,
                    "tools": used_tools,
                }
            except Exception as exc:
                assistant_message = {
                    "role": "assistant",
                    "content": f"Request failed ({type(exc).__name__}): {exc}",
                    "error": True,
                    "artifacts": [],
                    "tools": [],
                }

    chat["messages"].append(assistant_message)
    _save_chats()
    st.rerun()
