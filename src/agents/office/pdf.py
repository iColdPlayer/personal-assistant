import re

def _md_to_rl_xml(text: str) -> str:
    """Escape XML chars and convert **bold** to ReportLab <b>bold</b>."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)

def _split_lines(markdown: str) -> list[str]:
    """Normalize inline '•' bullets into separate lines so they never clump together."""
    out = []
    for raw in markdown.splitlines():
        s = raw.strip()
        if not s:
            continue
        # If the LLM put multiple '•' on one line, split them into individual bullets
        if " • " in s:
            parts = [p.strip() for p in s.split("•") if p.strip()]
            out.append(parts[0])
            out.extend(f"- {p}" for p in parts[1:])
        else:
            out.append(s)
    return out
