from __future__ import annotations

import re

MAX_TITLE_LENGTH = 36

_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:can you\s+|could you\s+|would you\s+)?"
    r"(?:"
    r"(?:create|make|build|generate|draw|plot|write|draft)\s+(?:a|an|the)?\s*"
    r"|(?:show|give)\s+me\s+(?:a|an|the)?\s*"
    r"|(?:find|search for|check|summarize|summarise|read)\s+(?:my|the|a|an)?\s*"
    r")",
    re.IGNORECASE,
)


def title_from_prompt(prompt: str, *, max_length: int = MAX_TITLE_LENGTH) -> str:
    """Create a short, readable chat title from the first user prompt."""
    cleaned = " ".join(str(prompt or "").split())
    if not cleaned:
        return "New chat"

    # Drop trailing parameter lists such as ": Jan 12, Feb 18, ...".
    if ":" in cleaned:
        head, _, _ = cleaned.partition(":")
        if len(head.strip()) >= 8:
            cleaned = head.strip()

    without_command = _PREFIX_RE.sub("", cleaned, count=1).strip()
    if without_command:
        cleaned = without_command

    cleaned = cleaned[0].upper() + cleaned[1:]

    if len(cleaned) > max_length:
        window = cleaned[: max_length + 1]
        if " " in window:
            window = window.rsplit(" ", 1)[0]
        else:
            window = cleaned[:max_length]
        cleaned = window.rstrip(" ,.;:-") + "…"

    return cleaned
