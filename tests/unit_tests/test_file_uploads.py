import base64
from io import BytesIO

import pytest
from PIL import Image

import agents.graph as graph_module
from agents.office import tools as office_tools
from agents.office.tools import list_files, read_document
from agents.utils.uploads import sanitize_upload_name, save_upload


def _png_bytes(size=(120, 80)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, (79, 70, 229)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_sanitize_upload_name_strips_paths_and_rejects_unknown_types() -> None:
    assert sanitize_upload_name("../../evil.pdf") == "evil.pdf"
    assert sanitize_upload_name("folder\\Photo.JPG") == "Photo.jpg"
    with pytest.raises(ValueError):
        sanitize_upload_name("script.sh")
    with pytest.raises(ValueError):
        sanitize_upload_name(".env")


def test_save_upload_stores_files_in_outputs_and_dedupes_names(tmp_path) -> None:
    first = save_upload("report.txt", b"one", tmp_path)
    second = save_upload("report.txt", b"two", tmp_path)

    assert first.name == "report.txt"
    assert second.name == "report_2.txt"
    assert first.read_bytes() == b"one"
    assert second.read_bytes() == b"two"


def test_list_files_lists_uploaded_and_generated_files(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    monkeypatch.setattr(office_tools, "OUTPUT_DIR", outputs)

    (outputs / "notes.txt").write_text("hello", encoding="utf-8")
    (outputs / "photo.png").write_bytes(_png_bytes())
    (outputs / ".hidden.txt").write_text("secret", encoding="utf-8")
    (outputs / "archive.zip").write_bytes(b"zip")

    result = list_files.invoke({})

    assert "outputs/notes.txt" in result
    assert "outputs/photo.png" in result
    assert "image" in result
    assert "hidden" not in result
    assert "archive.zip" not in result


def test_read_document_reads_text_and_returns_image_blocks(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    monkeypatch.setattr(office_tools, "OUTPUT_DIR", outputs)

    (outputs / "notes.txt").write_text("Hello from the document", encoding="utf-8")
    (outputs / "photo.png").write_bytes(_png_bytes())

    assert (
        read_document.invoke({"file_path": "outputs/notes.txt"})
        == "Hello from the document"
    )

    blocks = read_document.invoke({"file_path": "outputs/photo.png"})
    assert isinstance(blocks, list)
    image_block = next(block for block in blocks if block.get("type") == "image")
    assert image_block["source_type"] == "base64"
    assert image_block["mime_type"] == "image/png"
    decoded = base64.b64decode(image_block["data"])
    with Image.open(BytesIO(decoded)) as image:
        assert image.size == (120, 80)


def test_read_document_pdf_without_text_returns_rendered_pages(
    tmp_path, monkeypatch
) -> None:
    import pymupdf

    monkeypatch.chdir(tmp_path)
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    monkeypatch.setattr(office_tools, "OUTPUT_DIR", outputs)

    doc = pymupdf.open()
    doc.new_page()
    doc.save(outputs / "scan.pdf")
    doc.close()

    blocks = read_document.invoke({"file_path": "outputs/scan.pdf"})
    assert isinstance(blocks, list)
    assert any(
        block.get("type") == "image" and block.get("mime_type") == "image/png"
        for block in blocks
    )


def test_file_keywords_select_office_tools_including_list_files() -> None:
    groups = graph_module._active_groups("what files do I have in outputs?")
    assert "office" in groups
    names = graph_module._tool_names_for(groups)
    assert "list_files" in names
    assert "read_document" in names
