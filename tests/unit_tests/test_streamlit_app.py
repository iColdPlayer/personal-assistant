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
    assert any("Personal Assistant" in item.value for item in app.markdown)
    assert any(button.label == "New chat" for button in app.sidebar.button)

    chat_input = app.chat_input[0]
    assert chat_input.proto.accept_file == ChatInputProto.MULTIPLE
    assert {".pdf", ".png", ".docx"}.issubset(set(chat_input.proto.file_type))

    model_select = app.selectbox[0]
    assert model_select.value == "gemini"
    assert any("Claude" in option for option in model_select.options)
    assert any("NVIDIA Nemotron" in option for option in model_select.options)
    assert any("DeepSeek" in option for option in model_select.options)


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
    app.selectbox[0].select("claude").run()

    assert not app.exception
    assert json.loads(chats_file.read_text(encoding="utf-8"))[0]["model"] == "claude"

    app.chat_input[0].set_value("Hello Claude").run()

    assert not app.exception
    assert seen["model_key"] == "claude"
    assert any("Claude replied." in item.value for item in app.markdown)
    saved = json.loads(chats_file.read_text(encoding="utf-8"))
    assert saved[0]["messages"][-1]["model"] == "claude"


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
