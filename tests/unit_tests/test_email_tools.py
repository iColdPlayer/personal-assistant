from agents.emails import gmail, tools


class _Req:
    def __init__(self, result: dict):
        self._result = result

    def execute(self) -> dict:
        return self._result


class _FakeGmailService:
    def __init__(self, ids: list[str] | None = None):
        self.ids = ids if ids is not None else ["msg12345", "msg67890"]
        self.get_calls: list[dict] = []

    def users(self):
        return self

    def messages(self):
        return self

    def list(self, **_kwargs):
        return _Req({"messages": [{"id": mid} for mid in self.ids]})

    def get(self, **kwargs):
        self.get_calls.append(kwargs)
        return _Req(
            {
                "id": kwargs["id"],
                "threadId": "thread-1",
                "snippet": "preview snippet",
                "payload": {
                    "mimeType": "text/plain",
                    "headers": [
                        {"name": "From", "value": "sender@example.com"},
                        {"name": "To", "value": "me@example.com"},
                        {"name": "Subject", "value": "Hello"},
                        {"name": "Date", "value": "Mon, 1 Jan 2026"},
                    ],
                    "body": {"data": ""},
                },
            }
        )

    def new_batch_http_request(self, callback):
        calls = []

        class _Batch:
            def add(self, request, request_id):
                calls.append((request_id, request))

            def execute(self):
                for request_id, request in calls:
                    callback(request_id, request.execute(), None)

        return _Batch()


def test_check_inbox_is_fast_metadata_batch(monkeypatch) -> None:
    gmail._FULL_CACHE.clear()
    service = _FakeGmailService()
    monkeypatch.setattr(gmail, "_service", lambda: service)

    result = tools.check_inbox.invoke({"query": "in:inbox", "max_emails": 2})

    assert tools.check_inbox.return_direct is True
    assert "2 recent email(s)" in result
    assert "Hello" in result
    assert "preview snippet" in result
    assert len(service.get_calls) == 2
    assert all(call["format"] == "metadata" for call in service.get_calls)
    # Metadata-only previews must not poison the full-body cache.
    assert gmail._FULL_CACHE == {}


def test_get_email_caches_full_body_and_reuses_it(monkeypatch) -> None:
    gmail._FULL_CACHE.clear()
    service = _FakeGmailService()
    monkeypatch.setattr(gmail, "_service", lambda: service)

    first = gmail.get_email("msg12345")
    second = gmail.get_email("msg12345")

    assert first is second
    assert len(service.get_calls) == 1
    assert service.get_calls[0]["format"] == "full"


def test_fetch_messages_reuses_cached_full_email(monkeypatch) -> None:
    gmail._FULL_CACHE.clear()
    service = _FakeGmailService()
    monkeypatch.setattr(gmail, "_service", lambda: service)

    gmail.get_email("msg12345")
    service.get_calls.clear()

    results = gmail.fetch_messages(["msg12345", "msg67890"], metadata_only=False)

    assert [e["id"] for e in results] == ["msg12345", "msg67890"]
    assert len(service.get_calls) == 1
    assert service.get_calls[0]["id"] == "msg67890"


def test_search_emails_auto_syncs_empty_index(monkeypatch) -> None:
    calls = {"index": 0, "search": 0}

    monkeypatch.setattr(tools.rag, "has_documents", lambda: False)
    monkeypatch.setattr(
        tools.rag,
        "index_emails",
        lambda query, n: calls.__setitem__("index", calls["index"] + 1) or n,
    )
    monkeypatch.setattr(
        tools.rag,
        "search",
        lambda question: calls.__setitem__("search", calls["search"] + 1) or [],
    )

    result = tools.search_emails.invoke({"question": "invoice"})

    assert calls == {"index": 1, "search": 1}
    assert "No matching emails" in result


def test_tool_rejects_invalid_input_via_pydantic(monkeypatch) -> None:
    import pytest

    monkeypatch.setattr(gmail, "get_email", lambda _id: {})
    with pytest.raises(Exception):
        tools.read_email.invoke({"email_id": "../etc/passwd"})


def test_service_reauths_in_browser_when_refresh_token_is_revoked(
    monkeypatch, tmp_path
) -> None:
    from google.auth.exceptions import RefreshError

    token_file = tmp_path / "token.json"
    creds_file = tmp_path / "credentials.json"
    token_file.write_text('{"token": "stale"}', encoding="utf-8")
    creds_file.write_text("{}", encoding="utf-8")

    class _StaleCreds:
        expired = True
        valid = False
        refresh_token = "revoked"

        def refresh(self, _request):
            raise RefreshError("invalid_grant: Token has been expired or revoked.")

    class _NewCreds:
        expired = False
        valid = True
        refresh_token = "fresh"

        def to_json(self) -> str:
            return '{"token": "fresh"}'

    calls = {"refresh": 0, "flow": 0, "build": 0}

    class _FakeCredentials:
        @staticmethod
        def from_authorized_user_file(_path, _scopes):
            calls["refresh"] += 1
            return _StaleCreds()

    class _FakeFlow:
        @staticmethod
        def from_client_secrets_file(_path, _scopes):
            return _FakeFlow()

        def run_local_server(self, **kwargs):
            calls["flow"] += 1
            calls["flow_kwargs"] = kwargs
            return _NewCreds()

    def _fake_build(_name, _version, credentials, cache_discovery):
        calls["build"] += 1
        calls["credentials"] = credentials
        return object()

    monkeypatch.setattr(gmail, "TOKEN_FILE", token_file)
    monkeypatch.setattr(gmail, "CREDENTIALS_FILE", creds_file)
    monkeypatch.setattr(gmail, "Credentials", _FakeCredentials)
    monkeypatch.setattr(gmail, "InstalledAppFlow", _FakeFlow)
    monkeypatch.setattr(gmail, "build", _fake_build)

    gmail._service.__wrapped__()

    assert calls["refresh"] == 1
    assert calls["flow"] == 1
    assert calls["build"] == 1
    assert calls["flow_kwargs"]["port"] == 0
    assert calls["flow_kwargs"]["access_type"] == "offline"
    assert calls["flow_kwargs"]["prompt"] == "consent"
    assert calls["flow_kwargs"]["open_browser"] is True
    assert token_file.read_text(encoding="utf-8") == '{"token": "fresh"}'
