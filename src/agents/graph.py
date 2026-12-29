from __future__ import annotations
import hashlib
import os
import sqlite3
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    after_agent,
    before_model,
    dynamic_prompt,
)
from langchain_core.caches import BaseCache
from langchain_core.globals import set_llm_cache
from langchain_core.load import dumps, loads
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.config import get_config

from .emails.tools import EMAIL_TOOLS
from .jobs.tools import JOB_TOOLS
from .office.tools import OFFICE_TOOLS
from .heavyduty.tools import CODING_TOOLS
from .others.tools import OTHER_TOOLS, get_user_time_context
from .utils.models import (
    build_chat_model,
    default_model_key,
    get_model_option,
    model_id_for,
    model_is_configured,
    resolve_model_key,
)


# 1. PERSISTENT DISK CACHE: Survives server restarts, zero extra packages, auto-invalidates on prompt/input changes
class PersistentSQLiteCache(BaseCache):
    """Zero-dependency SQLite cache using Python's built-in sqlite3."""

    def __init__(
        self,
        db_path: str | None = None,
    ):
        self.db_path = db_path or os.getenv(
            "LANGCHAIN_CACHE_PATH", ".langchain_cache.db"
        )
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)"
        )
        self.conn.commit()

    def _key(self, prompt: str, llm_string: str) -> str:
        return hashlib.sha256(f"{llm_string}::{prompt}".encode("utf-8")).hexdigest()

    def lookup(self, prompt: str, llm_string: str):
        row = self.conn.execute(
            "SELECT v FROM cache WHERE k = ?", (self._key(prompt, llm_string),)
        ).fetchone()
        return loads(row[0]) if row else None

    def update(self, prompt: str, llm_string: str, return_val) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO cache (k, v) VALUES (?, ?)",
            (self._key(prompt, llm_string), dumps(return_val)),
        )
        self.conn.commit()

    def clear(self, **kwargs) -> None:
        self.conn.execute("DELETE FROM cache")
        self.conn.commit()


set_llm_cache(PersistentSQLiteCache())


# 2. MULTI-PROVIDER MODELS (selected per chat from the Streamlit UI)
ALL_TOOLS = [*EMAIL_TOOLS, *OTHER_TOOLS, *OFFICE_TOOLS, *JOB_TOOLS, *CODING_TOOLS]
DIRECT_TOOLS = {x.name for x in ALL_TOOLS if getattr(x, "return_direct", False)}

EMAIL_KEYWORDS = (
    "email", "mail", "inbox", "reply", "send", "kirim", "pesan", "cek",
    "check", "message", "messages", "unread", "belum dibaca", "draft",
    "subject", "lampiran", "attachment", "tagihan", "invoice", "receipt",
    "booking", "confirmation",
)
JOB_KEYWORDS = (
    "job", "jobs", "work", "hiring", "role", "remote", "karir", "loker",
    "vacancy", "lowongan", "internship", "freelance",
)
OFFICE_KEYWORDS = (
    "pdf", "docx", "word", "excel", "xlsx", "spreadsheet", "ppt", "pptx",
    "slide", "presentation", "presentasi", "document", "dokumen", "file",
    "files", "chart", "diagram", "grafik", "read_document", "baca file", "laporan",
    "report", "resume", "cv", "surat", "image", "gambar", "foto", "photo",
    "picture", "upload", "unggah", "lampiran", "attachment", "outputs",
    "architecture", "infra", "infrastructure", "topology", "flowchart",
    "sequence diagram", "mermaid", "erd", "mindmap", "arsitektur",
    "infrastruktur", "topologi", "alur", "aws", "gcp", "azure", "kubernetes",
    "microservice", "workflow", "draw diagram", "gambar diagram",
)
OTHER_KEYWORDS = (
    "calculate", "calculator", "math", "hitung", "search", "web", "news",
    "latest", "current", "price", "harga", "cuaca", "weather", "today",
    "terbaru", "sekarang", "kapan", "who", "what", "why", "how",
)
CODING_KEYWORDS = (
    "code", "coding", "kode", "ngoding", "script", "program", "programming",
    "debug", "bug", "error", "traceback", "syntax", "refactor", "algorithm",
    "function", "class", "api", "endpoint", "json", "regex", "sql",
    "python", "javascript", "typescript", "html", "css", "git", "docker",
    "react", "golang", "rust", "svelte", "jsx", "tsx",
    "preview", "webpage", "website", "landing page", "frontend", "mockup",
    "component", "save", "simpan", "download", "export", "file",
)


EMAIL_TOOL_NAMES = {t.name for t in EMAIL_TOOLS}
JOB_TOOL_NAMES = {t.name for t in JOB_TOOLS}
OFFICE_TOOL_NAMES = {t.name for t in OFFICE_TOOLS}
OTHER_TOOL_NAMES = {t.name for t in OTHER_TOOLS}
CODING_TOOLS_NAMES = {t.name for t in CODING_TOOLS}


def _content_text(content) -> str:
    """Extract only text from string or multimodal content blocks."""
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
        return " ".join(parts)
    return str(content or "")


def _recent_text(messages) -> str:
    """Last few human/assistant messages so short confirmations keep context."""
    parts = []
    for msg in reversed(messages):
        if msg.type in ("human", "ai"):
            text = _content_text(msg.content)
            if text:
                parts.append(text.lower())
            if len(parts) >= 4:
                break
    return "\n".join(reversed(parts))


def _active_groups(text: str) -> set[str]:
    groups = set()
    if any(k in text for k in EMAIL_KEYWORDS):
        groups.add("email")
    if any(k in text for k in JOB_KEYWORDS):
        groups.add("job")
    if any(k in text for k in OFFICE_KEYWORDS):
        groups.add("office")
    if any(k in text for k in CODING_KEYWORDS):
        groups.add("coding")
    if not groups or any(k in text for k in OTHER_KEYWORDS):
        groups.add("other")
    return groups


def _tool_names_for(groups: set[str]) -> set[str]:
    names = {"list_files", "read_document"}
    if "email" in groups:
        names |= EMAIL_TOOL_NAMES
    if "job" in groups:
        names |= JOB_TOOL_NAMES
    if "office" in groups:
        names |= OFFICE_TOOL_NAMES
    if "other" in groups:
        names |= OTHER_TOOL_NAMES
    if "coding" in groups:
        names |= CODING_TOOLS_NAMES
    return names


class ModelSelectionMiddleware(AgentMiddleware):
    """Override the agent model when a run passes configurable.model."""

    def _select(self, request: ModelRequest) -> ModelRequest:
        try:
            config = get_config()
        except RuntimeError:
            return request
        configurable = config.get("configurable") or {}
        if not isinstance(configurable, dict):
            return request
        requested = configurable.get("model") or configurable.get("model_id")
        if not requested:
            return request
        try:
            key = resolve_model_key(str(requested))
            if not model_is_configured(key):
                return request
            return request.override(model=_chat_model_for(key))
        except Exception:
            return request

    def wrap_model_call(self, request, handler):
        return handler(self._select(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._select(request))


class DynamicToolFilter(AgentMiddleware):
    """Only send tools relevant to the current task to the LLM.

    Cuts tool schema tokens + model decision latency while keeping every
    capability available when the conversation actually needs it.
    """

    def _filter(self, request: ModelRequest) -> ModelRequest:
        text = _recent_text(request.messages)
        allowed = _tool_names_for(_active_groups(text))
        if not allowed:
            return request
        filtered = [
            t
            for t in request.tools
            if (getattr(t, "name", None) or (t.get("name") if isinstance(t, dict) else None))
            in allowed
        ]
        return request.override(tools=filtered) if filtered else request

    def wrap_model_call(self, request, handler):
        return handler(self._filter(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._filter(request))


# 3. MODULAR, DETERMINISTIC PROMPTS (Static prefix first so Gemini implicit caching stays active)
CORE_PROMPT = """You are a direct, factual assistant.
<output_rules>
- Answer immediately. No intros, filler, or storytelling.
- Never invent facts, emails, or URLs. If data is missing, state it plainly.
- When calling `create_pdf` or `create_docx`, put EVERY bullet (`- `) and EVERY category (`**Label:** ...`) on its own new line.
- For every Mermaid diagram code block, start the source with `%% title: <concise title based on the user's request>`.
</output_rules>
<tool_rules>
- Math: use `calculator`.
- Current events/facts/prices/versions: use `web_search` with the current date below. Only re-search if results lack facts. Cite source links & dates.
- Shared files: user uploads and generated files live in `outputs/` across all chats. Use `list_files` to discover them and `read_document(file_path="outputs/<name>")` to read documents/PDFs or view images before answering about them.
</tool_rules>"""

CODING_PROMPT = """<coding_rules>
- For short code snippets or explanations, write code directly inside fenced markdown code blocks.
- Whenever the user asks to create, build, preview, save, or download an HTML webpage, interactive UI, React/Svelte component, or standalone code file, ALWAYS call `create_code_file` immediately (e.g., `preview.html`, `App.jsx`) instead of dumping long raw HTML into chat or using `create_docx`/`create_pdf`.
- Pass complete, runnable source code with zero placeholders or truncation.
</coding_rules>"""


EMAIL_PROMPT = """<email_rules>
- Checking/listing inbox or latest mail: call `check_inbox` directly (never sync_inbox first).
- Topic search over mail: call `search_emails` (auto-syncs if index is empty). Use `read_email` ONLY for a full body of an id you actually need.
- Sending: NEVER call `send_email` or `reply_to_email` first. Output the draft (**To**, **Subject**, **Body**) and ask confirmation. Only send after user confirms (e.g., 'yes', 'kirim', 'gas').
</email_rules>"""

JOB_PROMPT = """<job_rules>
- Use `search_jobs` (and `read_job_post` for details) for remote roles open to Indonesia/APAC/Worldwide.
- STRICTLY EXCLUDE: category/browse links, AI-training/talent farms (micro1, Outlier, Turing, Mercor, Arc, etc.), and US/EU/UK/LATAM/visa-restricted roles.
- REQUIRED FORMAT per job: **Role & Company** | **Compensation** | **Location/Timezone** | **Key Stack** | **Direct Apply Link**.
</job_rules>"""

OFFICE_PROMPT = """<file_rules>
- All user-uploaded and assistant-generated files are stored in the shared local `outputs/` folder and are available in every chat.
- When the user mentions files, documents, images, or attachments without giving an exact filename, call `list_files` first.
- Read a file with `read_document(file_path="outputs/<filename>")`. It supports PDF, images, DOCX, PPTX, XLSX, CSV, TXT, Markdown, and Mermaid.
- Files attached to the current user message are listed in the message text; read them before answering questions about their content.
- Never guess file contents. Base answers only on `read_document` results.
- Diagram requests (architecture, infrastructure, cloud/network topology, data flow): call `create_diagram` with structured data — optional `groups` (VPCs, zones, tiers, clusters; nest with `parent`), `nodes` (concise labels; shape rounded/box/database/decision; optional group), and labeled `edges`. The tool generates valid Mermaid, renders the diagram directly in the chat, and saves `.mmd` plus README-ready `.md` in `outputs/`. Never claim a diagram was saved without calling the tool.
- Database ERD requests: call `create_diagram` with `diagram_type="erd"`, `tables` (name plus columns with `name`, `data_type`, optional `key` PK/FK/UK), and `relations` (`from_table`, `to_table`, `cardinality` like `||--o{` or `||--||`, optional `label`). It generates a Mermaid `erDiagram` and the same `.mmd`, `.md`, and `.diagram.json` outputs.
- ASCII-only diagram requests: draw the ASCII diagram directly in your reply inside a fenced text block.
</file_rules>"""


@dynamic_prompt
def inject_dynamic_context(request: ModelRequest) -> str:
    """Dynamically injects ONLY the prompt rules needed for the user's current message."""
    configurable = get_config().get("configurable", {})
    user_ip = configurable.get("user_ip", "")
    live_time_str = get_user_time_context(user_ip)

    context_text = _recent_text(request.messages)
    groups = _active_groups(context_text)

    sections = [CORE_PROMPT]

    if "email" in groups:
        sections.append(EMAIL_PROMPT)
    if "job" in groups:
        sections.append(JOB_PROMPT)
    if "office" in groups:
        sections.append(OFFICE_PROMPT)
    if "coding" in groups:
        sections.append(CODING_PROMPT)

    # Keep live time at the very bottom so Gemini caches the static prompt prefix above it
    sections.append(f"<context>\n{live_time_str}\n</context>")
    return "\n\n".join(sections)


# 4. SAFE HISTORY TRIMMER: Caps context to last 10 messages and NEVER returns an empty list
@before_model
def trim_chat_history(state, runtime):
    """Trim old turns while preserving valid message boundaries."""
    msgs = state.get("messages", [])
    if len(msgs) <= 10:
        return None
    sliced = msgs[-10:]
    while sliced and sliced[0].type == "tool":
        sliced = sliced[1:]
    return {"messages": sliced} if sliced else None


@after_agent
def direct_ai_bubble(state, runtime):
    last_msg = state["messages"][-1]
    if isinstance(last_msg, ToolMessage) and last_msg.name in DIRECT_TOOLS:
        return {"messages": [AIMessage(content=str(last_msg.content))]}
    return None


_AGENT_CACHE: dict[str, object] = {}


_MODEL_CACHE: dict[str, object] = {}


def _chat_model_for(key: str):
    resolved = resolve_model_key(key)
    cache_key = _agent_cache_key(resolved)
    model = _MODEL_CACHE.get(cache_key)
    if model is None:
        model = build_chat_model(resolved)
        _MODEL_CACHE[cache_key] = model
    return model


def _build_agent(model_key: str | None = None):
    key = resolve_model_key(model_key)
    return create_agent(
        model=build_chat_model(key),
        tools=ALL_TOOLS,
        middleware=[
            trim_chat_history,
            ModelSelectionMiddleware(),
            DynamicToolFilter(),
            inject_dynamic_context,
            # direct_ai_bubble, removed for temporary
        ],
        name="Your AI Bestfriend",
    )


def _agent_cache_key(key: str) -> str:
    option = get_model_option(key)
    base_url = option.default_base_url or ""
    if option.base_url_env:
        configured = os.getenv(option.base_url_env, "").strip()
        if configured:
            base_url = configured
    return f"{option.key}|{model_id_for(option)}|{base_url}"


def get_agent(model_key: str | None = None):
    """Return a cached agent for the requested model key and resolved model ID."""
    key = resolve_model_key(model_key)
    cache_key = _agent_cache_key(key)
    agent = _AGENT_CACHE.get(cache_key)
    if agent is None:
        agent = _build_agent(key)
        _AGENT_CACHE[cache_key] = agent
    return agent


DEFAULT_MODEL_KEY = default_model_key()
graph = get_agent(DEFAULT_MODEL_KEY)