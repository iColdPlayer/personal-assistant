# AI Personal Assistant

## Current features
- [x] Modern local Streamlit chat UI (`app.py`)
  - Persistent chat history, sidebar navigation, and generated chat titles
  - Multi-file chat input with attachment chips and clickable file previews
  - Interactive Plotly charts, Mermaid architecture/infrastructure diagrams, document previews, and file downloads
  - Per-chat model selector with missing-key guidance
  - Per-answer action row: thumbs feedback (saved into chat history), copy to clipboard, and one-click regenerate of the latest reply
  - Quote-reply by mouse selection: highlight any words in an answer, click the floating "❝ Reply" pill, and ask a follow-up about exactly that text
  - Message timestamps with a model · time caption under each answer
- [x] Multi-provider model switching: Google Gemini, Anthropic Claude, NVIDIA Nemotron, DeepSeek, and Groq
- [x] Shared local file workspace in `outputs/`
  - Upload images, PDFs, DOCX, PPTX, XLSX, CSV, TXT, and Markdown (up to 25 MB each)
  - Files are shared across all chats through `list_files` and `read_document`
  - Agent can inspect images, scanned/image-only PDFs, DOCX tables, and slide text
- [x] Document reading and generation: DOCX, PDF, PPTX, XLSX, CSV, TXT, and Markdown
- [x] Diagram generation: Mermaid architecture, infrastructure, and flow diagrams with nested groups and labeled connections
  - Ask for a diagram in chat and the agent calls `create_diagram` with structured nodes, groups, and edges
  - Renders directly in the chat with an interactive `.mmd` preview (fullscreen + PNG download), plus a README-ready `.md` with a fenced Mermaid block
  - Optional ASCII preview inside the Markdown output; ASCII-only requests are drawn directly in chat
- [x] Gmail integration: inbox checks, search, reading, sending, and replies
  - Automatic recovery when Gmail refresh tokens are expired, revoked, or invalid
- [x] Google Calendar events: create, invite participants, reschedule/update, and delete
- [x] Web search and browsing
- [x] Safeguards for destructive actions using user confirmation
- [x] Docker image with health check, non-root user, and persistent `outputs/` volume
- [x] GitHub Actions CI/CD: unit tests, Docker build verification, and GHCR image publishing
- [x] MIT License
- [ ] Coding agents

## Recent additions & fixes
- Soft Oat & Emerald Mint UI theme overhaul (sidebar, topbar, chat messages, composer, message actions, brand FocusAgent).
- Sidebar: collapsible SESSION FILES expander with Uploaded vs Created by Agent groups, file cards with extension badges and click-to-preview, divider, + New Session ⌘K alignment.
- Sidebar footer showing actual live working directory (`Path.cwd()`) instead of hardcoded `./app`.
- Quote/reply strip attached above the chat input, unified with the composer shell, with inset quote pill and cancel X.
- Composer send button changed to a compact square arrow-only button (removed "Send" text).
- Model picker moved to top-right topbar pill ("Agent · Build Mode").
- Mermaid diagram pipeline: database ERD support (`diagram_type="erd"`, tables/columns with PK/FK/UK keys, relations with cardinality/labels) in `CreateDiagramInput`/`to_mermaid`/`create_diagram`; new interactive Mermaid viewer with pan/zoom, Reset View, Download SVG, and 2x PNG export styled in the app palette; `.diagram.json` and `.chart.json` sidecars now listed under SESSION FILES -> Created by Agent and open interactively when clicked.
- Added multi-file uploads saved into `outputs/` with filename sanitization, duplicate-name handling, and a 25 MB limit.
- Added cross-chat file tools: `list_files` and expanded `read_document` for images, PPTX, CSV, TXT, Markdown, DOCX tables, and scanned PDFs.
- Added multimodal file handling so uploaded images and file paths are passed to the selected model.
- Added the per-chat model switcher with Gemini, Claude, NVIDIA NIM, DeepSeek, and Groq providers plus `.env`-based configuration.
- Added Gmail re-authentication handling for expired/revoked refresh tokens and malformed token files.
- Added generated chart metadata so PNG chart artifacts open as interactive Plotly charts.
- Added Mermaid diagram generation (`create_diagram`): architecture/infrastructure diagrams render directly in the chat from structured nodes/groups/edges, and are saved as `.mmd` with fullscreen/PNG viewer support, a README-ready `.md`, and optional ASCII preview. Requires Streamlit 1.69+.
- Added unit tests for uploads, file tools, diagram generation, model configuration, model switching, chat titles, chart artifacts, Gmail recovery, and Streamlit flows.
- Added the per-answer action row below every assistant reply: thumbs feedback persisted to chat history, clipboard copy, and regenerate for the latest answer, with a model · time caption.
- Added selection-based quote replies via a custom Streamlit component v2 popup: select words in any answer, click the floating "Reply" pill, and the quote attaches to your next message as a quote card in history and as explicit quoted context for the model.
- Added message timestamps (`ts`) on user and assistant messages, accessible alt text for generated images, and unit tests for message actions, quote follow-ups, feedback persistence, timestamps, and the quote popup component (`tests/unit_tests/test_chat_actions.py`).
- Added Docker image build with `.dockerignore`, container health check, non-root runtime user, and persistent `outputs/` volume.
- Added GitHub Actions workflow for unit tests and Docker image build/publish to GitHub Container Registry.
- Added MIT License.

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

### Run with Docker

Build the image locally:

```bash
docker build -t personal-assistant .
```

Run the Streamlit UI with your `.env` file and a persistent shared files volume:

```bash
docker run -d \
  --name personal-assistant \
  -p 8501:8501 \
  --env-file .env \
  -v "$(pwd)/outputs:/app/outputs" \
  personal-assistant
```

Open <http://localhost:8501>. The image does not bake in `.env` or OAuth secrets; `--env-file .env` injects configuration at runtime. The `outputs/` bind mount keeps uploaded files, generated documents, and chat history (`.chat_sessions.json`) on the host across container restarts.

To use Gmail or Google Calendar from Docker, mount your existing Google OAuth files when starting the container:

```bash
docker run -d \
  --name personal-assistant \
  -p 8501:8501 \
  --env-file .env \
  -v "$(pwd)/outputs:/app/outputs" \
  -v "$(pwd)/credentials.json:/app/credentials.json:ro" \
  -v "$(pwd)/token.json:/app/token.json" \
  personal-assistant
```

Both OAuth files must already exist on the host (complete the local Google authentication flow once before mounting them).

Useful commands:

```bash
docker ps                                  # check container and health status
docker logs -f personal-assistant          # follow logs
docker rm -f personal-assistant            # stop and remove the container
```

### Switching models

Use the **Model** selector at the bottom-right of the composer to switch between configured providers. Each chat remembers its selected model. Add API keys to `.env` and restart Streamlit to enable a provider:

| Model | Required variables | Notes |
| --- | --- | --- |
| Gemini | `GOOGLE_API_KEY`, `GOOGLE_MODEL` | Default Google model |
| Claude | `ANTHROPIC_API_KEY`, `CLAUDE_MODEL` | Anthropic messages API |
| NVIDIA Nemotron | `NVIDIA_API_KEY`, `NVIDIA_MODEL`, optional `NVIDIA_BASE_URL` | OpenAI-compatible NVIDIA NIM endpoint |
| DeepSeek | `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`, optional `DEEPSEEK_BASE_URL` | OpenAI-compatible endpoint |
| Groq | `GROQ_API_KEY`, `GROQ_MODEL` | Groq LPU models |

Set `DEFAULT_MODEL` to choose which model new chats start with (`gemini`, `claude`, `nvidia`, `deepseek`, or `groq`). To use different model IDs from a provider, update the matching `*_MODEL` variable in `.env` (for example `NVIDIA_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b` or `DEEPSEEK_MODEL=deepseek-v4.1`) and restart the app. `MODEL_MAX_TOKENS` optionally caps response length. NVIDIA NIM model IDs must be available to your NVIDIA account; if one returns HTTP 404, switch `NVIDIA_MODEL` to another ID returned by `https://integrate.api.nvidia.com/v1/models` and restart.

## Tests and lint

```bash
make test
make integration-tests
make lint
make format
```

Integration tests are skipped unless `ANTHROPIC_API_KEY` is set.

## CI/CD

The GitHub Actions workflow in `.github/workflows/deploy.yml` runs on pushes, pull requests, version tags (`v*`), and manual dispatch:

- **Unit tests**: installs `requirements.txt` plus `pytest`/`pytest-asyncio` on Python 3.12 and runs `tests/unit_tests`.
- **Docker**: builds the image with Buildx for every run and publishes it to GitHub Container Registry (GHCR) when pushing to `dev`, `master`, `main`, or a `v*` tag.

Published images use `ghcr.io/<owner>/<repo>` with branch, `sha-<short>`, and SemVer tags; the default branch also receives `latest`. Pull requests build the image without pushing. For this repository, pull the published `dev` image with:

```bash
docker pull ghcr.io/icoldplayer/personal-assistant:dev
```

## License

Released under the [MIT License](LICENSE).

## Reference docs

- LangChain quickstart: https://docs.langchain.com/oss/python/langchain/quickstart
- LangChain deployment: https://docs.langchain.com/oss/python/langchain/deploy
