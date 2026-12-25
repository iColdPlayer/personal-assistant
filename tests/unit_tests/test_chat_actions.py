"""UI/UX interaction tests: regenerate, feedback, timestamps."""

from pathlib import Path
import json

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

APP_FILE = Path(__file__).resolve().parents[2] / "app.py"


def _seed_chat(monkeypatch, tmp_path, messages, chat_id="ux-chat"):
    chats_file = tmp_path / ".chat_sessions.json"
    chats_file.write_text(
        json.dumps(
            [
                {
                    "id": chat_id,
                    "title": "UX chat",
                    "model": "gemini",
                    "messages": messages,
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("CHAT_HISTORY_FILE", str(chats_file))
    return chats_file


def test_regenerate_button_replaces_last_reply(monkeypatch, tmp_path) -> None:
    import agents.graph as graph_module

    calls: list = []

    class FakeGraph:
        def invoke(self, payload):
            calls.append(payload["messages"])
            return {"messages": [*payload["messages"], AIMessage(content="Fresh reply.")]}

    monkeypatch.setattr(graph_module, "get_agent", lambda model_key=None: FakeGraph())
    chats_file = _seed_chat(
        monkeypatch,
        tmp_path,
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Old reply."},
        ],
    )

    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()
    assert not app.exception
    assert any(button.key == "regen_ux-chat" for button in app.button)

    app.button(key="regen_ux-chat").click().run()

    assert not app.exception
    saved = json.loads(chats_file.read_text(encoding="utf-8"))
    contents = [m["content"] for m in saved[0]["messages"]]
    assert contents == ["Hi", "Fresh reply."], "Regenerate must replace the old reply"
    assert calls, "Agent must be re-invoked after regenerate"


def test_feedback_is_persisted_to_chat_history(monkeypatch, tmp_path) -> None:
    chats_file = _seed_chat(
        monkeypatch,
        tmp_path,
        [
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": "Reply.",
                "ts": "2026-01-01T10:00:00+00:00",
            },
        ],
    )

    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()
    assert not app.exception

    feedback = [f for f in app.get("feedback") if f.key.startswith("fb_ux-chat_")]
    assert feedback, "Assistant replies must expose a feedback widget"
    feedback[0].set_value(1)
    app.run()

    assert not app.exception
    saved = json.loads(chats_file.read_text(encoding="utf-8"))
    assert saved[0]["messages"][1]["feedback"] == 1


def test_quoted_followup_reaches_model_and_history(monkeypatch, tmp_path) -> None:
    """The popup component's quote lands in the banner, the sent message, and the model context."""
    import agents.graph as graph_module

    seen: dict = {}

    class FakeGraph:
        def invoke(self, payload):
            seen["messages"] = payload["messages"]
            return {"messages": [*payload["messages"], AIMessage(content="Got it.")]}

    monkeypatch.setattr(graph_module, "get_agent", lambda model_key=None: FakeGraph())
    chats_file = _seed_chat(
        monkeypatch,
        tmp_path,
        [
            {"role": "user", "content": "Explain photosynthesis"},
            {
                "role": "assistant",
                "content": "Photosynthesis is the light-dependent reaction of plants.",
                "ts": "2026-01-01T10:00:00+00:00",
            },
        ],
    )

    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()
    assert not app.exception

    # Simulate what the selection-popup component stores via its callback.
    app.session_state["quote"] = {
        "text": "light-dependent reaction",
        "chat": "ux-chat",
    }
    app.run()
    assert not app.exception
    assert any(
        "Replying to" in c.value and "light-dependent reaction" in c.value
        for c in app.caption
    ), "Quote banner must show above the composer"

    app.chat_input[0].set_value("What does light-dependent mean?").run()

    assert not app.exception
    assert "quote" not in app.session_state, "Quote is consumed after sending"
    saved = json.loads(chats_file.read_text(encoding="utf-8"))
    user_msg = saved[0]["messages"][-2]
    assert user_msg["role"] == "user"
    assert user_msg["quote"]["text"] == "light-dependent reaction"
    # The model must receive the quoted context with the follow-up question.
    assert "Quoted part" in str(seen["messages"][-1].content)
    assert "light-dependent reaction" in str(seen["messages"][-1].content)
    assert "What does light-dependent mean?" in str(seen["messages"][-1].content)


def test_quote_banner_can_be_cancelled(monkeypatch, tmp_path) -> None:
    _seed_chat(
        monkeypatch,
        tmp_path,
        [
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": "Hello!",
                "ts": "2026-01-01T10:00:00+00:00",
            },
        ],
    )

    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()
    app.session_state["quote"] = {"text": "Hello!", "chat": "ux-chat"}
    app.run()
    assert "quote" in app.session_state

    cancel = next(b for b in app.button if b.key == "quote_cancel")
    cancel.click().run()
    assert "quote" not in app.session_state
    assert not app.exception


def test_quote_popup_component_mounts(monkeypatch, tmp_path) -> None:
    """The selection-popup custom component must mount without errors."""
    _seed_chat(
        monkeypatch,
        tmp_path,
        [
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": "Hello!",
                "ts": "2026-01-01T10:00:00+00:00",
            },
        ],
    )

    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()
    assert not app.exception


def test_copy_button_renders_clipboard_script(monkeypatch, tmp_path) -> None:
    _seed_chat(
        monkeypatch,
        tmp_path,
        [
            {"role": "user", "content": "Hi"},
            {
                "role": "assistant",
                "content": "Copyable answer text.",
                "ts": "2026-01-01T10:00:00+00:00",
            },
        ],
    )

    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()
    assert not app.exception
    copy_buttons = [b for b in app.button if b.key.startswith("copy_ux-chat_")]
    assert copy_buttons, "Assistant replies must expose a Copy button"

    copy_buttons[0].click().run()
    assert not app.exception
    scripts = [h for h in app.html if "navigator.clipboard.writeText" in h.value]
    assert scripts, "Copy must inject a clipboard-write script"
    assert "Copyable answer text." in scripts[-1].value


def test_new_messages_get_timestamps(monkeypatch, tmp_path) -> None:
    import agents.graph as graph_module

    class FakeGraph:
        def invoke(self, payload):
            return {"messages": [*payload["messages"], AIMessage(content="Done.")]}

    monkeypatch.setattr(graph_module, "get_agent", lambda model_key=None: FakeGraph())
    chats_file = _seed_chat(monkeypatch, tmp_path, [])

    app = AppTest.from_file(APP_FILE, default_timeout=30)
    app.run()
    app.chat_input[0].set_value("Hello").run()

    assert not app.exception
    saved = json.loads(chats_file.read_text(encoding="utf-8"))
    messages = saved[0]["messages"]
    assert messages[0]["role"] == "user" and messages[0].get("ts")
    assert messages[1]["role"] == "assistant" and messages[1].get("ts")
