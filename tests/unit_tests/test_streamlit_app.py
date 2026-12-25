from pathlib import Path
import json
import uuid

from langchain_core.messages import AIMessage
from streamlit.proto.ChatInput_pb2 import ChatInput as ChatInputProto
from streamlit.testing.v1 import AppTest

APP_FILE = Path(__file__).resolve().parents[2] / "app.py"
OUTPUT_DIR = APP_FILE.parent / "outputs"


def test_streamlit_app_boots_without_calling_agent(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("CHAT_HISTORY_FILE", str(tmp_path / ".chat_sessions.json"))

    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()

    assert not app.exception
    assert any("iColdPlayer" in item.value for item in app.markdown)
    assert any(button.label == "New Session" for button in app.sidebar.button)

    chat_input = app.chat_input[0]
    assert chat_input.proto.accept_file == ChatInputProto.MULTIPLE
    assert {".pdf", ".png", ".docx"}.issubset(set(chat_input.proto.file_type))

    model_choice_keys = {button.key for button in app.button}
    assert {
        "model_choice_gemini",
        "model_choice_claude",
        "model_choice_nvidia",
        "model_choice_deepseek",
        "model_choice_groq",
    }.issubset(model_choice_keys)

    assert any(
        "composer-note" in item.value for item in app.markdown
    ), "Model picker dock note should render at the bottom"


def test_streamlit_app_switches_between_chats_and_opens_new_chat(
    monkeypatch, tmp_path
) -> None:
    chats_file = tmp_path / ".chat_sessions.json"
    chats_file.write_text(
        json.dumps(
            [
                {
                    "id": "first",
                    "title": "First chat",
                    "model": "gemini",
                    "messages": [
                        {"role": "user", "content": "First chat message"},
                        {"role": "assistant", "content": "Reply from first chat"},
                    ],
                },
                {
                    "id": "second",
                    "title": "Second chat",
                    "model": "gemini",
                    "messages": [
                        {"role": "user", "content": "Second chat message"},
                        {"role": "assistant", "content": "Reply from second chat"},
                    ],
                },
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CHAT_HISTORY_FILE", str(chats_file))

    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()
    assert any("Reply from first chat" in item.value for item in app.markdown)

    app.button(key="chat_chat_second").click().run()
    assert not app.exception
    assert any("Reply from second chat" in item.value for item in app.markdown)
    assert not any("Reply from first chat" in item.value for item in app.markdown)

    app.button(key="new_chat").click().run()
    assert not app.exception
    saved = json.loads(chats_file.read_text(encoding="utf-8"))
    assert len(saved) == 2, "Ephemeral new chats persist only after the first message"
    assert any("How can I help you today?" in item.value for item in app.markdown)
    assert not any("Reply from second chat" in item.value for item in app.markdown)


def test_streamlit_app_shows_clear_provider_error_instead_of_openai_class_name(
    monkeypatch, tmp_path
) -> None:
    import agents.graph as graph_module

    class OpenAIModelNotFoundError(Exception):
        status_code = 404
        body = {
            "status": 404,
            "title": "Not Found",
            "detail": "Function 'abc': Not found for account 'xyz'",
        }

    class FailingGraph:
        def invoke(self, payload):
            raise OpenAIModelNotFoundError("Error code: 404")

    monkeypatch.setattr(
        graph_module, "get_agent", lambda model_key=None: FailingGraph()
    )
    chats_file = tmp_path / ".chat_sessions.json"
    monkeypatch.setenv("CHAT_HISTORY_FILE", str(chats_file))

    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()
    app.button(key="model_choice_nvidia").click().run()
    app.chat_input[0].set_value("Hello NVIDIA").run()

    assert not app.exception
    assistant = json.loads(chats_file.read_text(encoding="utf-8"))[0]["messages"][-1]
    assert assistant["error"] is True
    assert "NVIDIA Nemotron could not find" in assistant["content"]
    assert "NVIDIA_MODEL" in assistant["content"]
    assert "OpenAI" not in assistant["content"]


def test_streamlit_app_switches_model_per_chat_and_saves_selection(
    monkeypatch, tmp_path
) -> None:
    import agents.graph as graph_module

    seen: dict = {}

    class FakeGraph:
        def invoke(self, payload):
            seen["messages"] = payload["messages"]
            return {"messages": [*payload["messages"], AIMessage(content="Claude replied.")]}

    def fake_get_agent(model_key=None):
        seen["model_key"] = model_key
        return FakeGraph()

    monkeypatch.setattr(graph_module, "get_agent", fake_get_agent)
    chats_file = tmp_path / ".chat_sessions.json"
    monkeypatch.setenv("CHAT_HISTORY_FILE", str(chats_file))

    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()
    app.button(key="model_choice_claude").click().run()

    assert not app.exception
    assert json.loads(chats_file.read_text(encoding="utf-8"))[0]["model"] == "claude"

    app.chat_input[0].set_value("Hello Claude").run()

    assert not app.exception
    assert seen["model_key"] == "claude"
    assert any("Claude replied." in item.value for item in app.markdown)
    saved = json.loads(chats_file.read_text(encoding="utf-8"))
    assert saved[0]["messages"][-1]["model"] == "claude"


def test_streamlit_app_scrolls_to_latest_message_after_send(
    monkeypatch, tmp_path
) -> None:
    import agents.graph as graph_module

    class FakeGraph:
        def invoke(self, payload):
            return {"messages": [*payload["messages"], AIMessage(content="Reply.")]}

    monkeypatch.setattr(graph_module, "get_agent", lambda model_key=None: FakeGraph())
    monkeypatch.setenv("CHAT_HISTORY_FILE", str(tmp_path / ".chat_sessions.json"))

    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()
    assert not any("stChatMessage" in item.value for item in app.html)

    app.chat_input[0].set_value("Scroll to me").run()

    assert not app.exception
    scroll_scripts = [item for item in app.html if "getBoundingClientRect" in item.value]
    assert scroll_scripts, "Sending a chat message must emit the auto-scroll script"
    assert scroll_scripts[-1].proto.unsafe_allow_javascript is True
    assert "stMain" in scroll_scripts[-1].value
    assert "MutationObserver" not in scroll_scripts[-1].value
    assert "data-token" in scroll_scripts[-1].value
    assert any("Reply." in item.value for item in app.markdown)


def test_streamlit_app_streams_and_saves_agent_activity(
    monkeypatch, tmp_path
) -> None:
    import agents.graph as graph_module
    from langchain_core.messages import ToolMessage

    class StreamingGraph:
        def stream(self, payload, stream_mode=None):
            messages = payload["messages"]
            call = {
                "name": "web_search",
                "args": {"query": "latest AI news"},
                "id": "call_search_1",
                "type": "tool_call",
            }
            ai_call = AIMessage(content="Let me check.", tool_calls=[call])
            tool_msg = ToolMessage(
                content="Search result snippet",
                name="web_search",
                tool_call_id="call_search_1",
            )
            final = AIMessage(content="Here is the latest news.")
            yield ("updates", {"model": {"messages": [ai_call]}})
            yield ("updates", {"tools": {"messages": [tool_msg]}})
            yield ("updates", {"model": {"messages": [final]}})
            yield ("values", {"messages": [*messages, ai_call, tool_msg, final]})

    monkeypatch.setattr(
        graph_module, "get_agent", lambda model_key=None: StreamingGraph()
    )
    chats_file = tmp_path / ".chat_sessions.json"
    monkeypatch.setenv("CHAT_HISTORY_FILE", str(chats_file))

    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()
    app.chat_input[0].set_value("What is new?").run()

    assert not app.exception
    saved = json.loads(chats_file.read_text(encoding="utf-8"))
    assistant = saved[0]["messages"][-1]
    assert assistant["content"] == "Here is the latest news."
    assert assistant["tools"] == ["web_search"]
    assert assistant["trace"][0] == {"type": "thought", "text": "Let me check."}
    assert assistant["trace"][1]["name"] == "web_search"
    assert assistant["trace"][1]["status"] == "done"
    assert assistant["trace"][1]["result"] == "Search result snippet"
    assert any("web_search" in item.value for item in app.markdown)
    assert any("Search result snippet" in item.value for item in app.markdown)


def test_streamlit_app_previews_mermaid_diagram_artifacts(
    monkeypatch, tmp_path
) -> None:
    name = f"pytest_diagram_{uuid.uuid4().hex}"
    source = "flowchart LR\n  Client --> API --> DB"
    mmd_path = OUTPUT_DIR / f"{name}.mmd"
    md_path = OUTPUT_DIR / f"{name}.md"
    meta_path = OUTPUT_DIR / f"{name}.diagram.json"
    mmd_path.write_text(source + "\n", encoding="utf-8")
    md_path.write_text(f"# Test diagram\n\n```mermaid\n{source}\n```\n", encoding="utf-8")
    meta_path.write_text(
        json.dumps(
            {
                "title": "Test architecture diagram",
                "diagram_type": "flowchart",
                "description": "Rendered inline in chat",
            }
        ),
        encoding="utf-8",
    )
    chats_file = tmp_path / ".chat_sessions.json"
    chats_file.write_text(
        json.dumps(
            [
                {
                    "id": "diagram-chat",
                    "title": "Diagram chat",
                    "model": "gemini",
                    "messages": [
                        {"role": "user", "content": "Draw the architecture"},
                        {
                            "role": "assistant",
                            "content": f"Saved diagram to outputs/{name}.mmd",
                            "artifacts": [
                                f"{name}.mmd",
                                f"{name}.md",
                                f"{name}.diagram.json",
                            ],
                        },
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CHAT_HISTORY_FILE", str(chats_file))
    try:
        app = AppTest.from_file(APP_FILE, default_timeout=30)
        app.run()

        assert not app.exception
        iframes = app.get("iframe")
        assert iframes, "Diagram must render inline in chat"
        srcdoc = iframes[0].proto.srcdoc
        assert "flowchart LR" in srcdoc and "Client" in srcdoc
        assert "Test architecture diagram" in srcdoc
        assert "Rendered inline in chat" in srcdoc
        assert "Test architecture diagram" in iframes[0].proto.alt
        assert "Download SVG" in srcdoc and "Download PNG" in srcdoc
        assert not any(
            name in expander.label for expander in app.expander
        ), "Diagram preview must render inline, not inside a collapsed file card"
        assert not any(
            f"{name}.md" in item.value for item in app.main.markdown
        ), "Companion markdown must not be rendered separately"
    finally:
        mmd_path.unlink(missing_ok=True)
        md_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)


def test_streamlit_app_uploads_file_into_outputs_and_shares_path_with_agent(
    monkeypatch, tmp_path
) -> None:
    import agents.graph as graph_module

    seen: dict = {}

    class FakeGraph:
        def invoke(self, payload):
            seen["messages"] = payload["messages"]
            return {"messages": [*payload["messages"], AIMessage(content="Read it.")]}

    monkeypatch.setattr(graph_module, "get_agent", lambda model_key=None: FakeGraph())
    monkeypatch.setenv("CHAT_HISTORY_FILE", str(tmp_path / ".chat_sessions.json"))

    upload_name = f"pytest_upload_{uuid.uuid4().hex}.txt"
    saved_path = OUTPUT_DIR / upload_name
    try:
        app = AppTest.from_file(APP_FILE, default_timeout=30)
        app.run()
        app.chat_input[0].upload(upload_name, b"hello from upload", "text/plain")
        app.chat_input[0].set_value("Summarize this file")
        app.run()

        assert not app.exception
        assert saved_path.exists()
        assert saved_path.read_text(encoding="utf-8") == "hello from upload"

        agent_message = seen["messages"][-1]
        assert f"outputs/{upload_name}" in str(agent_message.content)
        assert any("Read it." in item.value for item in app.markdown)
        assert any(button.label == upload_name for button in app.button)
    finally:
        saved_path.unlink(missing_ok=True)


def test_streamlit_app_deletes_file_without_deleting_chat(
    monkeypatch, tmp_path
) -> None:
    import agents.graph as graph_module

    class FakeGraph:
        def invoke(self, payload):
            return {
                "messages": [
                    *payload["messages"],
                    AIMessage(content="Done."),
                ]
            }

    monkeypatch.setattr(graph_module, "get_agent", lambda model_key=None: FakeGraph())

    file_name = f"pytest_delete_{uuid.uuid4().hex}.txt"
    file_path = OUTPUT_DIR / file_name
    file_path.write_text("temporary file content", encoding="utf-8")

    chats_file = tmp_path / ".chat_sessions.json"
    chats_file.write_text(
        json.dumps(
            [
                {
                    "id": "file-chat",
                    "title": "File chat",
                    "model": "gemini",
                    "messages": [
                        {"role": "user", "content": "Create a file"},
                        {
                            "role": "assistant",
                            "content": "Here is your file.",
                            "artifacts": [file_name],
                        },
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CHAT_HISTORY_FILE", str(chats_file))

    try:
        app = AppTest.from_file(APP_FILE, default_timeout=30)
        app.run()
        assert not app.exception

        # File appears in the sidebar file list
        assert any(
            f'data-file="{file_name}"' in item.value
            and 'data-sidebar-file-action="delete"' in item.value
            for item in app.sidebar.markdown
        ), "File should appear in sidebar"

        # Delete the file the same way the sidebar card action does.
        from agents.utils.artifacts import delete_artifact

        delete_artifact(file_path)
        app.run()
        assert not app.exception

        # File is deleted from disk
        assert not file_path.exists(), "File should be deleted from outputs/"

        # Chat history is preserved: chat still exists with all messages intact
        saved = json.loads(chats_file.read_text(encoding="utf-8"))
        assert len(saved) == 1, "Chat should still exist after file deletion"
        assert saved[0]["id"] == "file-chat"
        assert len(saved[0]["messages"]) == 2
        assert saved[0]["messages"][-1]["artifacts"] == [file_name]

        # File no longer appears in the sidebar
        assert not any(
            f'data-file="{file_name}"' in item.value
            for item in app.sidebar.markdown
        ), "Deleted file should not appear in sidebar"
    finally:
        file_path.unlink(missing_ok=True)


def test_streamlit_app_deletes_png_file_and_chart_sidecar(
    monkeypatch, tmp_path
) -> None:
    import agents.graph as graph_module

    class FakeGraph:
        def invoke(self, payload):
            return {
                "messages": [
                    *payload["messages"],
                    AIMessage(content="Done."),
                ]
            }

    monkeypatch.setattr(graph_module, "get_agent", lambda model_key=None: FakeGraph())

    file_name = f"pytest_chart_{uuid.uuid4().hex}.png"
    file_path = OUTPUT_DIR / file_name
    sidecar_path = OUTPUT_DIR / f"{Path(file_name).stem}.chart.json"
    file_path.write_bytes(b"\x89PNG\r\n\x1a\n")
    sidecar_path.write_text(
        json.dumps({"chart_type": "bar", "title": "Test"}),
        encoding="utf-8",
    )

    chats_file = tmp_path / ".chat_sessions.json"
    chats_file.write_text(
        json.dumps(
            [
                {
                    "id": "chart-chat",
                    "title": "Chart chat",
                    "model": "gemini",
                    "messages": [
                        {"role": "user", "content": "Make a chart"},
                        {
                            "role": "assistant",
                            "content": "Here is your chart.",
                            "artifacts": [file_name],
                        },
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CHAT_HISTORY_FILE", str(chats_file))

    try:
        app = AppTest.from_file(APP_FILE, default_timeout=30)
        app.run()
        assert not app.exception

        assert any(
            f'data-file="{file_name}"' in item.value
            for item in app.sidebar.markdown
        ), "PNG file should appear in sidebar"

        from agents.utils.artifacts import delete_artifact

        delete_artifact(file_path)
        app.run()
        assert not app.exception

        # Both the PNG and its chart sidecar are deleted
        assert not file_path.exists(), "PNG should be deleted from outputs/"
        assert not sidecar_path.exists(), "Chart sidecar should be deleted too"

        # Chat history is preserved
        saved = json.loads(chats_file.read_text(encoding="utf-8"))
        assert len(saved) == 1, "Chat should still exist after file deletion"
        assert saved[0]["id"] == "chart-chat"
    finally:
        file_path.unlink(missing_ok=True)
        sidecar_path.unlink(missing_ok=True)
