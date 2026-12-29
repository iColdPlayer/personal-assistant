from langchain_core.tools import tool
from agents import rag
from agents.emails import gmail
from agents.utils.schemas import (
    CheckInboxInput,
    ReadEmailInput,
    ReplyToEmailInput,
    SearchEmailsInput,
    SendEmailInput,
    SyncInboxInput,
)


@tool(args_schema=CheckInboxInput, return_direct=True)
def check_inbox(query: str = "in:inbox", max_emails: int = 8) -> str:
    """Check recent emails directly from Gmail (fast headers+snippets, no indexing)."""
    limit = max(1, min(max_emails, 15))
    emails = gmail.list_emails(query=query, max_results=limit, metadata_only=True)
    if not emails:
        return "No emails found for that query."
    lines = []
    for i, e in enumerate(emails, start=1):
        snippet = " ".join((e.get("body") or "").split())[:180]
        lines.append(
            f"{i}. **{e['subject']}** — {e['from']} ({e['date']})\n"
            f"   `id={e['id']}`\n   {snippet}"
        )
    return f"📬 **{len(emails)} recent email(s):**\n\n" + "\n\n".join(lines)


@tool(args_schema=SyncInboxInput)
def sync_inbox(query: str = "in:inbox", max_emails: int = 10) -> str:
    """Download and index recent emails matching a Gmail query for semantic search."""
    return f"Indexed {rag.index_emails(query, max_emails)} emails."


@tool(args_schema=SearchEmailsInput)
def search_emails(question: str) -> str:
    """Semantic search over indexed emails. Auto-syncs inbox once if index is empty."""
    if not rag.has_documents():
        rag.index_emails("in:inbox", 10)
    docs = rag.search(question)
    if not docs:
        return "No matching emails found in the indexed inbox."
    # Cap top 4 chunks and 450 chars per chunk so LLM context doesn't blow up
    return "\n\n---\n\n".join(
        f"[id={d.metadata['id']}] {d.metadata['subject']} | "
        f"{d.metadata['from']} | {d.metadata['date']}\n{d.page_content[:450]}"
        for d in docs[:4]
    )


@tool(args_schema=ReadEmailInput)
def read_email(email_id: str) -> str:
    """Read the full text of one email by its id."""
    e = gmail.get_email(email_id)
    # 2,000 chars (~500 tokens) is plenty for any email; avoids 6,000-char newsletter dumps
    return (
        f"From: {e['from']}\nTo: {e['to']}\nSubject:"
        f" {e['subject']}\n\n{e['body'][:2000]}"
    )


@tool(args_schema=SendEmailInput, return_direct=True)
def send_email(to: str, subject: str, body: str) -> str:
    """Send a new email ONLY AFTER user confirms the draft in chat."""
    gmail.send_email(to, subject, body)
    return f"✅ Done! Email sent to **{to}** with subject *\"{subject}\"*."


@tool(args_schema=ReplyToEmailInput, return_direct=True)
def reply_to_email(email_id: str, body: str) -> str:
    """Reply to an existing email ONLY AFTER user confirms the draft in chat."""
    original = gmail.reply_email(email_id, body)
    return f"✅ Done! Replied to **{original['from']}** on *\"{original['subject']}\"*."


EMAIL_TOOLS = [
    check_inbox,
    search_emails,
    read_email,
    sync_inbox,
    send_email,
    reply_to_email,
]