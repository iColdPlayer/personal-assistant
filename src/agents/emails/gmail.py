import base64
import re
from email.message import EmailMessage
from functools import lru_cache
from pathlib import Path

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.send",
]
CREDENTIALS_FILE = Path("credentials.json")
TOKEN_FILE = Path("token.json")

# Full emails are immutable, so cache parsed bodies in memory. Emails fetched
# during sync/read are reused instead of paying Gmail API quota twice.
_FULL_CACHE: dict[str, dict] = {}
_CACHE_LIMIT = 256
_METADATA_HEADERS = [
    "From",
    "To",
    "Subject",
    "Date",
    "Reply-To",
    "Message-ID",
    "References",
]
_FULL_FIELDS = "id,threadId,payload(mimeType,filename,headers,body,parts)"
_META_FIELDS = "id,threadId,snippet,payload(mimeType,filename,headers)"


def _remember_email(email: dict) -> dict:
    if len(_FULL_CACHE) >= _CACHE_LIMIT:
        _FULL_CACHE.pop(next(iter(_FULL_CACHE)))
    _FULL_CACHE[email["id"]] = email
    return email


def get_cached_email(msg_id: str) -> dict | None:
    """Return an already-downloaded full email without touching the network."""
    return _FULL_CACHE.get(msg_id)


def _run_oauth_flow():
    if not CREDENTIALS_FILE.exists():
        raise RuntimeError(
            f"Gmail re-authentication required, but {CREDENTIALS_FILE} is missing."
        )
    print(
        "[gmail] Re-authentication required. Opening browser for Google consent...",
        flush=True,
    )
    flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS_FILE), SCOPES)
    creds = flow.run_local_server(
        port=0,
        access_type="offline",
        prompt="consent",
        open_browser=True,
    )
    TOKEN_FILE.write_text(creds.to_json())
    return creds


@lru_cache(maxsize=1)
def _service():
    creds = None
    if TOKEN_FILE.exists():
        try:
            creds = Credentials.from_authorized_user_file(str(TOKEN_FILE), SCOPES)
        except (ValueError, OSError):
            creds = None

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except RefreshError:
            print(
                "[gmail] Refresh token expired or revoked; requesting a new one.",
                flush=True,
            )
            creds = None
            try:
                TOKEN_FILE.unlink(missing_ok=True)
            except OSError:
                pass

    if not creds or not creds.valid:
        creds = _run_oauth_flow()

    return build("gmail", "v1", credentials=creds, cache_discovery=False)


def _decode(data: str) -> str:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4)).decode("utf-8", errors="replace")


def _extract_text(payload: dict) -> str:
    mime, data = payload.get("mimeType", ""), payload.get("body", {}).get("data")
    if mime == "text/plain" and data:
        return _decode(data)
    for part in payload.get("parts") or []:
        text = _extract_text(part)
        if text:
            return text
    if mime == "text/html" and data:
        # Strip style/script blocks first so CSS bloat doesn't pollute LLM tokens
        html = re.sub(r"<(style|script)[^>]*>.*?</\1>", "", _decode(data), flags=re.S | re.I)
        return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))
    return ""


def _extract_attachments(payload: dict) -> list[str]:
    files = []
    for part in payload.get("parts") or []:
        if filename := part.get("filename"):
            files.append(filename)
        files.extend(_extract_attachments(part))
    return files


def _parse_message(msg: dict, *, metadata_only: bool = False) -> dict:
    payload = msg.get("payload", {})
    h = {x["name"].lower(): x["value"] for x in payload.get("headers", [])}
    if metadata_only:
        body = (msg.get("snippet") or "").strip()
    else:
        attachments = _extract_attachments(payload)
        body = _extract_text(payload).strip()
        if attachments:
            body += f"\n\n[Attachments: {', '.join(attachments)}]"
    return {
        "id": msg["id"],
        "from": h.get("from", ""),
        "to": h.get("to", ""),
        "subject": h.get("subject", "(no subject)"),
        "date": h.get("date", ""),
        "reply_to": h.get("reply-to") or h.get("from", ""),
        "message_id": h.get("message-id", ""),
        "references": h.get("references", ""),
        "thread_id": msg["threadId"],
        "body": body,
    }


def fetch_messages(msg_ids: list[str], *, metadata_only: bool = False) -> list[dict]:
    """Download messages in one batch HTTP call, reusing cached full bodies."""
    if not msg_ids:
        return []

    results: dict[str, dict] = {}
    pending: list[str] = []
    for mid in msg_ids:
        if not metadata_only and (cached := _FULL_CACHE.get(mid)) is not None:
            results[mid] = cached
        else:
            pending.append(mid)

    if pending:
        svc = _service()

        def _callback(request_id, response, exception):
            if exception is None and response:
                parsed = _parse_message(response, metadata_only=metadata_only)
                if not metadata_only:
                    _remember_email(parsed)
                results[request_id] = parsed

        batch = svc.new_batch_http_request(callback=_callback)
        for mid in pending:
            if metadata_only:
                req = svc.users().messages().get(
                    userId="me",
                    id=mid,
                    format="metadata",
                    metadataHeaders=_METADATA_HEADERS,
                    fields=_META_FIELDS,
                )
            else:
                req = svc.users().messages().get(
                    userId="me",
                    id=mid,
                    format="full",
                    fields=_FULL_FIELDS,
                )
            batch.add(req, request_id=mid)
        batch.execute()

    # Preserve original Gmail ordering
    return [results[mid] for mid in msg_ids if mid in results]


def get_email(msg_id: str) -> dict:
    if (cached := _FULL_CACHE.get(msg_id)) is not None:
        return cached
    # 'fields' parameter stops Google from sending massive unused metadata/history blobs
    msg = (
        _service()
        .users()
        .messages()
        .get(
            userId="me",
            id=msg_id,
            format="full",
            fields=_FULL_FIELDS,
        )
        .execute()
    )
    return _remember_email(_parse_message(msg))


def list_emails(
    query: str = "in:inbox",
    max_results: int = 8,
    *,
    metadata_only: bool = True,
) -> list[dict]:
    svc = _service()
    res = (
        svc.users()
        .messages()
        .list(userId="me", q=query, maxResults=max_results, fields="messages(id)")
        .execute()
    )
    msg_ids = [m["id"] for m in res.get("messages", [])]
    return fetch_messages(msg_ids, metadata_only=metadata_only)


def send_email(to: str, subject: str, body: str) -> str:
    msg = EmailMessage()
    msg["To"], msg["Subject"] = to, subject
    msg.set_content(body)
    raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()
    return _service().users().messages().send(userId="me", body={"raw": raw}, fields="id").execute()["id"]


def reply_email(msg_id: str, body: str) -> dict:
    """Reply inside the original thread and return metadata for confirmation."""
    o = get_email(msg_id)
    subject = o["subject"] if o["subject"].lower().startswith("re:") else f"Re: {o['subject']}"
    msg = EmailMessage()
    msg["To"], msg["Subject"] = o["reply_to"], subject
    msg["In-Reply-To"] = o["message_id"]
    msg["References"] = f"{o['references']} {o['message_id']}".strip()
    msg.set_content(body)
    raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()
    payload = {"raw": raw, "threadId": o["thread_id"]}
    sent = _service().users().messages().send(userId="me", body=payload, fields="id").execute()
    return {"id": sent["id"], "from": o["from"], "subject": o["subject"]}


if __name__ == "__main__":
    _service()
    print("Logged in. token.json saved.")