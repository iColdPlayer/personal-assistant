# AI Personal Assistance

## Current features
- [x] Modern local Streamlit chat UI (`app.py`)
  - Persistent chat history, sidebar navigation, and generated chat titles
  - Multi-file chat input with attachment chips and clickable file previews
  - Interactive Plotly charts, document previews, and file downloads
  - Per-chat model selector with missing-key guidance
- [x] Multi-provider model switching: Google Gemini, Anthropic Claude, NVIDIA Nemotron, DeepSeek, and Groq
- [x] Shared local file workspace in `outputs/`
  - Upload images, PDFs, DOCX, PPTX, XLSX, CSV, TXT, and Markdown (up to 25 MB each)
  - Files are shared across all chats through `list_files` and `read_document`
  - Agent can inspect images, scanned/image-only PDFs, DOCX tables, and slide text
- [x] Document reading and generation: DOCX, PDF, PPTX, XLSX, CSV, TXT, and Markdown
- [x] Gmail integration: inbox checks, search, reading, sending, and replies
  - Automatic recovery when Gmail refresh tokens are expired, revoked, or invalid
- [x] Google Calendar events: create, invite participants, reschedule/update, and delete
- [x] Web search and browsing
- [x] Safeguards for destructive actions using user confirmation
- [ ] Coding agents

## Recent additions & fixes
- Built and polished the local Streamlit chat UI with theme styling, responsive message layout, chat history, and file previews.
- Added multi-file uploads saved into `outputs/` with filename sanitization, duplicate-name handling, and a 25 MB limit.
- Added cross-chat file tools: `list_files` and expanded `read_document` for images, PPTX, CSV, TXT, Markdown, DOCX tables, and scanned PDFs.
- Added multimodal file handling so uploaded images and file paths are passed to the selected model.
- Added the per-chat model switcher with Gemini, Claude, NVIDIA NIM, DeepSeek, and Groq providers plus `.env`-based configuration.
- Added Gmail re-authentication handling for expired/revoked refresh tokens and malformed token files.
- Added generated chart metadata so PNG chart artifacts open as interactive Plotly charts.
- Added unit tests for uploads, file tools, model configuration, model switching, chat titles, chart artifacts, Gmail recovery, and Streamlit flows (46 tests passing).

## Todo
- [ ] Speech to text: Transcribe into text.
- [ ] Automated meeting minutes (_Notulen_): Real-time voice listening and summarize for meetings.
- [ ] Automated Social Media Postings: Automated post to any social media including Twitter, Facebook, Instagram, TikTok, etc.


## Quickstart

1. Sync the project with `uv`:

```bash
uv sync --dev
```

2. Configure environment:

```bash
cp .env.example .env
```

3. Run the Streamlit chat UI locally:

```bash
streamlit run app.py
# or: make ui
```

Or use the LangGraph dev server / LangSmith:

```bash
uv run langgraph dev
```

> **Secrets:** keep real API keys and OAuth files in `.env`, `credentials.json`, and `token.json` only. These files, `outputs/`, local caches, and `.streamlit/secrets.toml` are gitignored; use `.env.example` as the safe template.

The Streamlit UI stores chat history in `outputs/.chat_sessions.json`, saves uploaded attachments and generated documents in `outputs/`, and makes every file in `outputs/` available to any chat through the agent's `list_files` and `read_document` tools. Attach images, PDFs, Word documents, PowerPoint slides, Excel workbooks, CSVs, text, or Markdown files directly from the chat input.

### Switching models

Use the **Model** selector at the top of the chat to switch between configured providers. Each chat remembers its selected model. Add API keys to `.env` and restart Streamlit to enable a provider:

| Model | Required variables | Notes |
| --- | --- | --- |
| Gemini | `GOOGLE_API_KEY`, `GOOGLE_MODEL` | Default Google model |
| Claude | `ANTHROPIC_API_KEY`, `CLAUDE_MODEL` | Anthropic messages API |
| NVIDIA Nemotron | `NVIDIA_API_KEY`, `NVIDIA_MODEL`, optional `NVIDIA_BASE_URL` | OpenAI-compatible NVIDIA NIM endpoint |
| DeepSeek | `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`, optional `DEEPSEEK_BASE_URL` | OpenAI-compatible endpoint |
| Groq | `GROQ_API_KEY`, `GROQ_MODEL` | Groq LPU models |

Set `DEFAULT_MODEL` to choose which model new chats start with (`gemini`, `claude`, `nvidia`, `deepseek`, or `groq`). To use different model IDs from a provider, update the matching `*_MODEL` variable in `.env` (for example `NVIDIA_MODEL=nvidia/nemotron-3-ultra-550b-a55b` or `DEEPSEEK_MODEL=deepseek-v4.1`) and restart the app. `MODEL_MAX_TOKENS` optionally caps response length.

## Tests and lint

```bash
make test
make integration-tests
make lint
make format
```

Integration tests are skipped unless `ANTHROPIC_API_KEY` is set.

## Reference docs

- LangChain quickstart: https://docs.langchain.com/oss/python/langchain/quickstart
- LangChain deployment: https://docs.langchain.com/oss/python/langchain/deploy
