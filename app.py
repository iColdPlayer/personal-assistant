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

load_dotenv(ROOT / ".env", override=True)

import pandas as pd
import plotly.express as px
import streamlit as st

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
  --app-sidebar-w: 0px;
}
[data-testid="stAppViewContainer"]:has(
  [data-testid="stSidebar"]:not([data-collapsed="true"])
) {
  --app-sidebar-w: 268px;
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
  padding: 0.75rem 1.5rem 7.25rem !important;
}
[data-testid="stBottomBlockContainer"] {
  max-width: 840px !important;
  margin-left: auto !important;
  margin-right: auto !important;
  padding: 0.35rem 1.5rem 3.05rem !important;
}
[data-testid="stBottom"] {
  background: linear-gradient(180deg, rgba(255,255,255,0) 0%, #fff 24%) !important;
}
[data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] { gap: 0.6rem !important; }
[data-testid="stMarkdownContainer"]:has(> .brand),
[data-testid="stMarkdownContainer"]:has(> .sidebar-label),
[data-testid="stMarkdownContainer"]:has(> .sidebar-footer),
[data-testid="stMarkdownContainer"]:has(> .hero-wrap),
[data-testid="stMarkdownContainer"]:has(> .chat-header),
[data-testid="stMarkdownContainer"]:has(> .composer-note),
[data-testid="stMarkdownContainer"]:has(> .tool-row),
[data-testid="stMarkdownContainer"]:has(> .activity-list) {
  margin-bottom: 0 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
  width: 268px !important;
  min-width: 268px !important;
  background: var(--app-surface) !important;
  border-right: 1px solid var(--app-border) !important;
}
[data-testid="stSidebar"][data-collapsed="true"] {
  width: 0 !important;
  min-width: 0 !important;
  max-width: 0 !important;
  border-right: 0 !important;
  overflow: hidden !important;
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

/* Floating model picker docked at the bottom-right of the composer */
.composer-note {
  position: fixed;
  left: max(
    calc(var(--app-sidebar-w) + 1.5rem),
    calc(
      var(--app-sidebar-w) + (100vw - var(--app-sidebar-w) - 840px) / 2 + 1.5rem
    )
  );
  bottom: 1.08rem;
  z-index: 1000000;
  font-size: 11px;
  line-height: 1.3;
  color: var(--app-muted-2);
  pointer-events: none;
  white-space: nowrap;
}
.composer-note.is-warning { color: #92400e; }
.composer-note code {
  font-size: 10px;
  background: #fef3c7;
  color: #78350f;
  border-radius: 4px;
  padding: 1px 4px;
}
.st-key-model_dock {
  position: fixed !important;
  right: max(
    1.5rem,
    calc((100vw - var(--app-sidebar-w) - 840px) / 2 + 1.5rem)
  );
  bottom: 0.62rem !important;
  z-index: 1000001 !important;
  width: auto !important;
  max-width: min(390px, calc(100vw - 3rem));
  margin: 0 !important;
  padding: 0 !important;
}
.st-key-model_dock > div { gap: 0 !important; }
.st-key-model_dock [data-testid="stVerticalBlock"] { gap: 0 !important; }
.st-key-model_picker { width: auto !important; }
.st-key-model_picker button {
  min-height: 28px !important;
  height: 28px !important;
  padding: 2px 11px !important;
  border-radius: 9px !important;
  background: #f1f3f5 !important;
  border: 1px solid transparent !important;
  box-shadow: none !important;
  color: #3f4652 !important;
  max-width: 100% !important;
}
.st-key-model_picker button:hover {
  background: #e9ecef !important;
  border-color: #dfe3e8 !important;
}
.st-key-model_picker button > div { min-width: 0 !important; }
.st-key-model_picker button p {
  font-size: 11.5px !important;
  font-weight: 500 !important;
  line-height: 1.2 !important;
  white-space: nowrap !important;
  overflow: hidden !important;
  text-overflow: ellipsis !important;
}
.st-key-model_picker button [data-testid="stIconMaterial"] {
  font-size: 15px !important;
  color: #6b7280 !important;
}
[data-testid="stPopoverBody"] {
  border-radius: 14px !important;
  border: 1px solid var(--app-border) !important;
  box-shadow: 0 12px 34px rgba(15, 23, 42, 0.14), 0 2px 8px rgba(15, 23, 42, 0.06) !important;
  padding: 0.4rem !important;
  min-width: 280px !important;
}
.model-menu-heading {
  font-size: 10.5px;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--app-muted-2);
  padding: 4px 9px 6px;
}
[class*="st-key-model_choice_"] { width: 100% !important; }
[class*="st-key-model_choice_"] button {
  display: flex !important;
  align-items: center !important;
  justify-content: flex-start !important;
  width: 100% !important;
  min-height: 34px !important;
  padding: 5px 9px !important;
  border-radius: 8px !important;
  border: 0 !important;
  background: transparent !important;
  box-shadow: none !important;
  color: #1f2937 !important;
  text-align: left !important;
}
[class*="st-key-model_choice_"] button:hover {
  background: #f3f4f6 !important;
}
[class*="st-key-model_choice_"] button > div,
[class*="st-key-model_choice_"] button > div > span {
  display: flex !important;
  align-items: center !important;
  justify-content: flex-start !important;
  width: 100% !important;
  min-width: 0 !important;
  text-align: left !important;
}
[class*="st-key-model_choice_"] button p {
  font-size: 12.5px !important;
  font-weight: 500 !important;
  line-height: 1.3 !important;
  text-align: left !important;
  white-space: nowrap !important;
  overflow: hidden !important;
  text-overflow: ellipsis !important;
}
[class*="st-key-model_choice_"] button [data-testid="stIconMaterial"] {
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  flex: 0 0 18px !important;
  width: 18px !important;
  min-width: 18px !important;
  margin-right: 8px !important;
  font-size: 17px !important;
  line-height: 1 !important;
  color: #9ca3af !important;
}
[class*="st-key-model_choice_"] button[data-testid="stBaseButton-secondary"] {
  background: #f3f4f6 !important;
}
[class*="st-key-model_choice_"] button[data-testid="stBaseButton-secondary"] [data-testid="stIconMaterial"] {
  color: var(--app-accent) !important;
}
.model-menu-hint {
  font-size: 11px;
  line-height: 1.45;
  color: #92400e;
  background: #fffbeb;
  border: 1px solid #fde68a;
  border-radius: 8px;
  padding: 7px 9px;
  margin: 4px 4px 2px;
}
.model-menu-hint code {
  font-size: 10.5px;
  background: #fef3c7;
  color: #78350f;
  border-radius: 4px;
  padding: 1px 4px;
}

@media (max-width: 760px) {
  .composer-note { display: none !important; }
  .st-key-model_dock {
    right: 0.85rem !important;
    max-width: calc(100vw - 1.7rem);
  }
  [data-testid="stBottomBlockContainer"] {
    padding-left: 0.85rem !important;
    padding-right: 0.85rem !important;
  }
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
  border-radius: 18px !important;
  padding: 0 !important;
  margin: 0 !important;
  gap: 0 !important;
  width: fit-content !important;
  max-width: min(84%, 690px) !important;
  align-items: flex-start !important;
}
[data-testid="stChatMessage"]:not(:has([aria-label="Chat message from user"])) {
  align-self: flex-start !important;
  margin-right: auto !important;
  margin-left: 0 !important;
  width: 100% !important;
  max-width: 100% !important;
  padding: 0 !important;
}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) {
  align-self: flex-end !important;
  background: #f3f4f6 !important;
  border: 1px solid #eceff3 !important;
  border-radius: 18px !important;
  padding: 10px 14px !important;
  margin-left: auto !important;
  margin-right: 0 !important;
  max-width: min(78%, 640px) !important;
  box-shadow: 0 1px 1px rgba(15, 23, 42, 0.02);
}
[data-testid^="stChatMessageAvatar"] { display: none !important; }
[data-testid="stChatMessageContent"] {
  padding: 0 !important;
  margin: 0 !important;
  gap: 0.25rem !important;
  width: 100% !important;
}
[data-testid="stChatMessage"] [data-testid="stVerticalBlock"] { gap: 0.25rem !important; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
  margin-bottom: 0 !important;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
  margin: 0 0 0.4rem !important;
  line-height: 1.62 !important;
  font-size: 0.9rem !important;
  color: #1f2937;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p:last-child { margin-bottom: 0 !important; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ul {
  margin: 0.25rem 0 0.45rem !important;
  padding-left: 1.15rem !important;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {
  margin: 0.18rem 0 !important;
  font-size: 0.9rem !important;
  line-height: 1.58 !important;
  color: #1f2937;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li p { margin: 0 !important; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [data-testid="stMarkdownContainer"] li {
  color: #111827;
}
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) [class*="st-key-attach_"] {
  justify-content: flex-start;
}

/* Agent activity / tool trace */
[class*="st-key-activity_"] { margin: 0 0 0.25rem !important; }
[class*="st-key-activity_"] details {
  border: 0 !important;
  border-radius: 0 !important;
  background: transparent !important;
}
[class*="st-key-activity_"] summary {
  padding: 2px 0 5px !important;
  font-size: 12px !important;
  color: var(--app-muted) !important;
  min-height: 24px !important;
}
[class*="st-key-activity_"] summary:hover {
  background: transparent !important;
  color: #334155 !important;
}
[class*="st-key-activity_"] summary p { font-size: 12px !important; font-weight: 500 !important; }
[class*="st-key-activity_"] [data-testid="stExpanderDetails"] {
  padding: 2px 0 4px !important;
}
.activity-list {
  display: flex;
  flex-direction: column;
  gap: 9px;
  padding: 3px 0 2px;
}
.activity-step {
  display: flex;
  align-items: flex-start;
  gap: 8px;
}
.activity-dot {
  width: 7px;
  height: 7px;
  margin-top: 5px;
  border-radius: 999px;
  flex: 0 0 7px;
  background: #cbd5e1;
}
.activity-dot.is-running {
  background: var(--app-accent);
  box-shadow: 0 0 0 3px var(--app-accent-soft);
}
.activity-dot.is-done { background: #10b981; }
.activity-dot.is-error { background: #ef4444; }
.activity-body { min-width: 0; flex: 1; }
.activity-title {
  font-size: 12px;
  font-weight: 600;
  color: #334155;
  line-height: 1.4;
}
.activity-tool {
  font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 10.5px;
  font-weight: 500;
  color: #64748b;
  background: #f1f5f9;
  border-radius: 5px;
  padding: 1px 5px;
  margin-left: 5px;
}
.activity-args {
  font-size: 11px;
  color: #64748b;
  line-height: 1.45;
  margin-top: 2px;
  word-break: break-word;
}
.activity-result {
  font-size: 11px;
  color: #475569;
  line-height: 1.5;
  margin-top: 5px;
  padding: 6px 8px;
  border: 1px solid #eef2f6;
  border-radius: 8px;
  background: #f8fafc;
  white-space: pre-wrap;
  word-break: break-word;
  max-height: 120px;
  overflow: auto;
}
.activity-thought {
  font-size: 11.5px;
  color: #475569;
  line-height: 1.5;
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
    names: list[str] = []
    for step in trace:
        if step.get("type") == "tool":
            name = str(step.get("name") or "")
            if name and name not in names:
                names.append(name)
    if not names:
        names = [str(name) for name in tools if name]
    if names:
        shown = ", ".join(names[:3])
        if len(names) > 3:
            shown += f" +{len(names) - 3}"
        return f"Agent activity · {shown}"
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


def _render_activity(trace: list[dict[str, Any]], tools: list[str], key: str) -> None:
    if not trace and not tools:
        return
    with st.expander(
        _activity_summary(trace, tools),
        icon=":material/psychology:",
        expanded=False,
        key=key,
    ):
        if trace:
            st.markdown(_activity_html(trace), unsafe_allow_html=True)
        else:
            _render_tools(tools)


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
                    st.mermaid_chart(source, width="stretch", alt=alt)
                    st.caption(
                        f"Mermaid {diagram_type} · Use the viewer toolbar to open "
                        "full screen or download as PNG."
                    )
                except Exception as exc:
                    st.warning(f"Interactive diagram preview unavailable: {exc}")
                    st.code(source, language="mermaid")
                with st.expander("Mermaid source", icon=":material/code:"):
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
        if suffix == ".md" and path.stem in diagram_stems:
            # README-ready companion is still in outputs/ and the sidebar; keep
            # the chat focused on the rendered diagram itself.
            continue
        if suffix == ".mmd":
            meta = _diagram_metadata(path)
            fallback_title = path.stem.replace("_", " ").replace("-", " ").strip()
            title = fallback_title
            if isinstance(meta.get("title"), str) and meta["title"].strip():
                title = meta["title"].strip()
            with st.container(border=True):
                st.markdown(
                    f":material/account_tree: **{html.escape(title)}**"
                )
                description = meta.get("description")
                if isinstance(description, str) and description.strip():
                    st.caption(description.strip())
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
            model_display_label(current),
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
  <div class="brand-mark">✦</div>
  <div>
    <div class="brand-name">Personal Assistant</div>
    <div class="brand-sub">Email · Docs · Charts · Diagrams</div>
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
        for chat_item in st.session_state.chats:
            active = chat_item.get("id") == st.session_state.active_chat
            title = chat_item.get("title") or "New chat"
            col_open, col_delete = st.columns(
                [0.88, 0.12], gap="xsmall", vertical_alignment="center"
            )
            if col_open.button(
                title,
                key=f"{'active' if active else 'chat'}_chat_{chat_item['id']}",
                type="tertiary",
                width="stretch",
                wrap=False,
                help=title,
            ):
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
            if role == "assistant":
                trace = message.get("trace") or []
                tools = message.get("tools") or []
                if trace or tools:
                    _render_activity(trace, tools, f"activity_{chat['id']}_{idx}")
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
                content, artifacts, used_tools, trace = _run_agent(
                    chat["messages"], selected_model, on_trace=_on_trace
                )
                agent_status.update(
                    label="Response ready", state="complete", expanded=False
                )
                assistant_message = {
                    "role": "assistant",
                    "content": content,
                    "model": selected_model,
                    "artifacts": artifacts,
                    "tools": used_tools,
                    "trace": trace,
                }
            except Exception as exc:
                agent_status.update(
                    label="Request failed", state="error", expanded=False
                )
                assistant_message = {
                    "role": "assistant",
                    "content": _agent_error_message(exc, selected_model),
                    "error": True,
                    "model": selected_model,
                    "artifacts": [],
                    "tools": [],
                    "trace": live_trace,
                }

    chat["messages"].append(assistant_message)
    _save_chats()
    st.rerun()
