from __future__ import annotations
import json
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from langchain_core.tools import tool

from agents.utils.artifacts import record_thread_file
from agents.utils.media import (
    IMAGE_SUFFIXES,
    image_content_block,
    pil_image_content_block,
)
from agents.utils.schemas import (
    CreateChartInput,
    CreateDiagramInput,
    CreateDocxInput,
    CreateExcelInput,
    CreatePdfInput,
    CreatePptxInput,
    DiagramEdge,
    DiagramGroup,
    DiagramNode,
    DiagramRelation,
    DiagramTable,
    ReadDocumentInput,
)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)
MAX_READ_CHARS = 16_000  # Keep enough document context while protecting API cost
READABLE_SUFFIXES = {
    ".docx",
    ".pdf",
    ".pptx",
    ".xlsx",
    ".csv",
    ".txt",
    ".md",
    ".mmd",
    *IMAGE_SUFFIXES,
}
FILE_KINDS = {
    ".docx": "Word document",
    ".pdf": "PDF",
    ".pptx": "PowerPoint",
    ".xlsx": "Excel workbook",
    ".csv": "CSV",
    ".txt": "text",
    ".md": "Markdown",
    ".mmd": "Mermaid diagram",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".webp": "image",
    ".gif": "image",
}


# alternative document reading https://github.com/RapidAI/RapidOCR

def _safe_out(filename: str, ext: str) -> Path:
    if not filename.lower().endswith(ext):
        filename += ext
    return OUTPUT_DIR / Path(filename).name


def _code_fence(content: str) -> str:
    longest = max((len(match) for match in re.findall(r"`+", content)), default=0)
    return "`" * max(3, longest + 1)


@lru_cache(maxsize=32)
def _cached_read(file_path: str, mtime: float) -> str:
    """Cache file reads by path + modification timestamp so repeat reads cost 0ms."""
    p = Path(file_path)
    ext = p.suffix.lower()

    if ext == ".docx":
        import docx
        doc = docx.Document(p)
        chunks, total = [], 0
        for para in doc.paragraphs:
            t = para.text.strip()
            if t:
                chunks.append(t)
                total += len(t)
                if total >= MAX_READ_CHARS:
                    break
        if total < MAX_READ_CHARS:
            for table in doc.tables:
                for row in table.rows:
                    line = "\t".join(
                        cell.text.strip().replace("\n", " ") for cell in row.cells
                    )
                    if line.strip():
                        chunks.append(line)
                        total += len(line)
                        if total >= MAX_READ_CHARS:
                            break
                if total >= MAX_READ_CHARS:
                    break
        text = "\n".join(chunks)

    elif ext == ".pdf":
        import pymupdf
        chunks, total = [], 0
        with pymupdf.open(p) as pdf:
            for page in pdf:
                t = page.get_text()
                chunks.append(t)
                total += len(t)
                if total >= MAX_READ_CHARS:
                    break
        text = "\n".join(chunks)

    elif ext == ".pptx":
        from pptx import Presentation

        prs = Presentation(str(p))
        chunks, total = [], 0
        for idx, slide in enumerate(prs.slides, start=1):
            chunks.append(f"--- Slide {idx} ---")
            for shape in slide.shapes:
                if not getattr(shape, "has_text_frame", False):
                    continue
                for line in shape.text.strip().splitlines():
                    cleaned = line.strip()
                    if cleaned:
                        chunks.append(cleaned)
                        total += len(cleaned)
                        if total >= MAX_READ_CHARS:
                            break
                if total >= MAX_READ_CHARS:
                    break
            if total >= MAX_READ_CHARS:
                break
        text = "\n".join(chunks)

    elif ext == ".xlsx":
        import openpyxl
        # read_only=True streams XML without loading cell styles into RAM (5x faster)
        wb = openpyxl.load_workbook(p, data_only=True, read_only=True)
        out_lines, total = [], 0
        try:
            for sheet in wb.sheetnames:
                out_lines.append(f"--- Sheet: {sheet} ---")
                for row in wb[sheet].iter_rows(values_only=True):
                    if any(cell is not None for cell in row):
                        line = "\t".join("" if cell is None else str(cell) for cell in row)
                        out_lines.append(line)
                        total += len(line)
                        if total >= MAX_READ_CHARS:
                            break
                if total >= MAX_READ_CHARS:
                    break
        finally:
            wb.close()
        text = "\n".join(out_lines)

    else:
        with p.open("r", encoding="utf-8", errors="replace") as f:
            text = f.read(MAX_READ_CHARS + 1)

    if len(text) > MAX_READ_CHARS:
        return text[:MAX_READ_CHARS] + "\n\n...[Truncated for token efficiency]"
    return text


def _pdf_page_blocks(path: Path, max_pages: int = 3) -> list[dict[str, str]] | None:
    """Render scanned/image-only PDF pages so the vision model can read them."""
    import pymupdf
    from PIL import Image

    try:
        with pymupdf.open(path) as pdf:
            page_count = min(len(pdf), max_pages)
            if page_count == 0:
                return None
            blocks = [
                {
                    "type": "text",
                    "text": (
                        f"PDF `{path.name}` has no extractable text (likely scanned). "
                        f"Attached rendered pages 1-{page_count}; use them to answer."
                    ),
                }
            ]
            for index in range(page_count):
                pixmap = pdf[index].get_pixmap(dpi=110)
                image = Image.frombytes(
                    "RGB", (pixmap.width, pixmap.height), pixmap.samples
                )
                blocks.append(pil_image_content_block(image))
            return blocks
    except Exception:
        return None


@tool(args_schema=ReadDocumentInput)
def read_document(file_path: str) -> str | list[dict[str, str]]:
    """Read text/tables from .docx, .pdf, .pptx, .xlsx, .csv, .txt, .md, .mmd, or view an image file.

    All user-uploaded and generated files live in the shared `outputs/` folder,
    for example `outputs/report.pdf` or `outputs/photo.png`.
    """
    p = Path(file_path)
    if not p.exists():
        return f"File not found: {file_path}"
    if not p.is_file():
        return f"Not a file: {file_path}"

    ext = p.suffix.lower()
    if ext in IMAGE_SUFFIXES:
        block = image_content_block(p)
        if block is None:
            return f"Could not read image file: {file_path}"
        return [
            {
                "type": "text",
                "text": (
                    f"Attached image `{p.name}` ({block['mime_type']}). "
                    "Use the image directly to answer the user's question."
                ),
            },
            block,
        ]
    text = _cached_read(str(p.resolve()), p.stat().st_mtime)
    if ext == ".pdf" and not text.strip():
        page_blocks = _pdf_page_blocks(p)
        if page_blocks:
            return page_blocks
    return text


@tool
def list_files() -> str:
    """List all uploaded and generated files in the shared `outputs/` folder."""
    if not OUTPUT_DIR.exists():
        return "No files found in outputs/."
    files = [
        p
        for p in OUTPUT_DIR.iterdir()
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in READABLE_SUFFIXES
    ]
    if not files:
        return "No files found in outputs/."

    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    lines = [f"Files in outputs/ ({len(files)}):"]
    for p in files[:50]:
        try:
            stat = p.stat()
        except OSError:
            continue
        modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M UTC"
        )
        kind = FILE_KINDS.get(p.suffix.lower(), "file")
        lines.append(
            f"- outputs/{p.name} — {kind}, {stat.st_size:,} bytes, modified {modified}"
        )
    if len(files) > 50:
        lines.append(f"...and {len(files) - 50} more files.")
    lines.append("Use read_document(file_path='outputs/<filename>') to read a file.")
    return "\n".join(lines)


@tool(args_schema=CreateDocxInput, return_direct=True)
def create_docx(filename: str, title: str, sections: list[dict]) -> str:
    """Create .docx. sections: [{"heading": str, "text": str, "bullets": list[str]}]"""
    import docx

    out = _safe_out(filename, ".docx")
    doc = docx.Document()
    doc.add_heading(title, level=0)

    for sec in sections:
        if h := sec.get("heading"):
            doc.add_heading(h, level=1)
        if t := sec.get("text"):
            doc.add_paragraph(t)
        for b in sec.get("bullets", []):
            doc.add_paragraph(b, style="List Bullet")

    doc.save(out)
    record_thread_file(out)
    return f"✅ Saved Word document to `{out.resolve()}`"


@tool(args_schema=CreateExcelInput, return_direct=True)
def create_excel(filename: str, sheets: list[dict]) -> str:
    """Create .xlsx. sheets: [{"name": str, "headers": list[str], "rows": list[list]}]"""
    import openpyxl
    from openpyxl.styles import Font

    out = _safe_out(filename, ".xlsx")
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    bold_font = Font(bold=True)

    for idx, s in enumerate(sheets):
        ws = wb.create_sheet(title=str(s.get("name", f"Sheet{idx + 1}"))[:31])
        headers = s.get("headers", [])
        col_widths = [len(str(h)) for h in headers]

        if headers:
            ws.append(headers)
            for cell in ws[1]:
                cell.font = bold_font

        # Track max column lengths during row insertion instead of re-scanning ws.columns
        for row in s.get("rows", []):
            ws.append(row)
            for c_idx, val in enumerate(row):
                if val is not None:
                    v_len = len(str(val))
                    if c_idx >= len(col_widths):
                        col_widths.append(v_len)
                    elif v_len > col_widths[c_idx]:
                        col_widths[c_idx] = v_len

        for c_idx, width in enumerate(col_widths, start=1):
            col_letter = openpyxl.utils.get_column_letter(c_idx)
            ws.column_dimensions[col_letter].width = min(max(width, 10) + 4, 40)

    wb.save(out)
    record_thread_file(out)
    return f"✅ Saved Excel file to `{out.resolve()}`"


@tool(args_schema=CreatePdfInput, return_direct=True)
def create_pdf(filename: str, markdown: str) -> str:
    """Save clean ATS-friendly PDF (.pdf) from Markdown (# Name, ## Section, - bullet, **bold**)."""
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer
    from .pdf import _md_to_rl_xml, _split_lines

    out = _safe_out(filename, ".pdf")
    base = getSampleStyleSheet()
    title_style = ParagraphStyle("CVTitle", parent=base["Title"], fontSize=18, spaceAfter=4, alignment=0)
    h2_style = ParagraphStyle("CVH2", parent=base["Heading2"], fontSize=11, spaceBefore=10, spaceAfter=3)
    body_style = ParagraphStyle("CVBody", parent=base["BodyText"], fontSize=9.5, leading=13, spaceAfter=3)
    bullet_style = ParagraphStyle("CVBullet", parent=body_style, leftIndent=14, firstLineIndent=-8, spaceAfter=2)

    story = []
    for s in _split_lines(markdown):
        if s.startswith("# "):
            story.append(Paragraph(_md_to_rl_xml(s[2:]), title_style))
        elif s.startswith(("## ", "### ")):
            story.append(Paragraph(_md_to_rl_xml(s.lstrip("# ").upper()), h2_style))
            story.append(HRFlowable(width="100%", thickness=0.6, spaceAfter=4))
        elif s.startswith(("- ", "* ", "• ")):
            story.append(Paragraph(f"•  {_md_to_rl_xml(s[2:].strip())}", bullet_style))
        else:
            story.append(Paragraph(_md_to_rl_xml(s), body_style))

    SimpleDocTemplate(
        str(out),
        pagesize=LETTER,
        leftMargin=42,
        rightMargin=42,
        topMargin=36,
        bottomMargin=36,
    ).build(story)
    record_thread_file(out)
    return f"✅ Saved PDF to `{out.resolve()}`"


@tool(args_schema=CreatePptxInput, return_direct=True)
def create_pptx(filename: str, deck_title: str, slides: list[dict]) -> str:
    """Create .pptx. slides: [{"title": str, "bullets": list[str]}]"""
    from pptx import Presentation
    from pptx.util import Pt

    out = _safe_out(filename, ".pptx")
    prs = Presentation()
    prs.slides.add_slide(prs.slide_layouts[0]).shapes.title.text = deck_title

    for s in slides:
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = s.get("title", "")
        tf = slide.placeholders[1].text_frame
        tf.clear()
        for i, b in enumerate(s.get("bullets", [])):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = b
            p.font.size = Pt(18)

    prs.save(out)
    record_thread_file(out)
    return f"✅ Saved PowerPoint presentation to `{out.resolve()}`"


@tool(args_schema=CreateChartInput, return_direct=True)
def create_chart_or_diagram(
    filename: str,
    chart_type: str,
    title: str,
    labels: list[str],
    values: list[float],
) -> str:
    """Save chart ('bar', 'line', 'pie') as PNG."""
    import matplotlib
    matplotlib.use("Agg")  # Headless backend: 3x faster, no GUI overhead
    import matplotlib.pyplot as plt

    out = _safe_out(filename, ".png")
    fig, ax = plt.subplots(figsize=(7, 4))
    if chart_type == "pie":
        ax.pie(values, labels=labels, autopct="%1.1f%%")
    elif chart_type == "line":
        ax.plot(labels, values, marker="o")
    else:
        ax.bar(labels, values)

    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)

    # Sidecar lets the Streamlit UI redraw an interactive (zoomable/hover) chart.
    out.with_name(f"{out.stem}.chart.json").write_text(
        json.dumps(
            {
                "chart_type": chart_type,
                "title": title,
                "labels": labels,
                "values": values,
            }
        ),
        encoding="utf-8",
    )
    record_thread_file(out)
    return f"✅ Saved image to `{out.resolve()}`"


@tool(args_schema=CreateDiagramInput, return_direct=True)
def create_diagram(
    filename: str,
    title: str,
    nodes: list[DiagramNode] | None = None,
    description: str = "",
    direction: str = "LR",
    groups: list[DiagramGroup] | None = None,
    edges: list[DiagramEdge] | None = None,
    ascii_preview: str = "",
    diagram_type: str = "flowchart",
    tables: list[DiagramTable] | None = None,
    relations: list[DiagramRelation] | None = None,
) -> str:
    """Create a flowchart, architecture, infrastructure, or ERD diagram.

    Pass structured data (never raw Mermaid). For flow/architecture diagrams:
    optional groups (VPCs, zones, tiers, clusters; nest with `parent`), nodes
    (concise labels, shape rounded/box/database/decision, optional group), and
    labeled edges. For database ERDs set `diagram_type="erd"`, pass `tables`
    (name + columns with name/data_type/key PK/FK/UK) and `relations`
    (from_table, to_table, cardinality like ||--o{, label). The tool generates
    valid Mermaid source and saves:
    - outputs/<name>.mmd (rendered directly in the app with pan/zoom + SVG/PNG)
    - outputs/<name>.md (README-ready Markdown with a fenced mermaid block)
    - outputs/<name>.diagram.json (diagram metadata)
    `description` is an optional intro; `ascii_preview` adds an optional plain-text
    diagram section to the Markdown export.
    """
    diagram = CreateDiagramInput(
        filename=filename,
        title=title,
        diagram_type=diagram_type,
        description=description,
        direction=direction,
        groups=groups or [],
        nodes=nodes or [],
        edges=edges or [],
        tables=tables or [],
        relations=relations or [],
        ascii_preview=ascii_preview,
    )
    base = Path(filename).name
    if base.lower().endswith((".mmd", ".md")):
        base = Path(base).stem
    if not base or base in {".", ".."}:
        raise ValueError("filename must not be empty")

    out_mmd = _safe_out(f"{base}.mmd", ".mmd")
    out_md = _safe_out(f"{base}.md", ".md")
    out_meta = _safe_out(f"{base}.diagram.json", ".json")
    out_mmd.parent.mkdir(parents=True, exist_ok=True)

    source = diagram.to_mermaid()
    diagram_type = diagram.diagram_type
    out_mmd.write_text(source, encoding="utf-8")

    markdown_parts = [f"# {diagram.title}", ""]
    if diagram.description:
        markdown_parts.extend([diagram.description, ""])
    fence = _code_fence(source)
    markdown_parts.extend(
        [f"{fence}mermaid", source.rstrip("\n"), fence, ""]
    )
    if diagram.ascii_preview:
        ascii_fence = _code_fence(diagram.ascii_preview)
        markdown_parts.extend(
            [
                "## ASCII preview",
                "",
                f"{ascii_fence}text",
                diagram.ascii_preview,
                ascii_fence,
                "",
            ]
        )
    out_md.write_text("\n".join(markdown_parts).rstrip() + "\n", encoding="utf-8")

    metadata = {
        "title": diagram.title,
        "diagram_type": diagram_type,
        "direction": diagram.direction,
        "mermaid": source,
        "source_file": out_mmd.name,
        "markdown_file": out_md.name,
    }
    if diagram.description:
        metadata["description"] = diagram.description
    if diagram.ascii_preview:
        metadata["ascii_preview"] = diagram.ascii_preview
    out_meta.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    record_thread_file(out_mmd)
    return (
        f"✅ Saved {diagram_type} diagram to `{out_mmd.resolve()}` "
        f"with README-ready Markdown at `{out_md.resolve()}`. "
        "The diagram is displayed in the chat."
    )


OFFICE_TOOLS = [
    list_files,
    read_document,
    create_docx,
    create_excel,
    create_pdf,
    create_pptx,
    create_chart_or_diagram,
    create_diagram,
]