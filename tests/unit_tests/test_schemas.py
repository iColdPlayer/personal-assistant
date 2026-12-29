import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from agents.utils.schemas import (
    CalculatorInput,
    CheckInboxInput,
    CreateChartInput,
    CreateDiagramInput,
    CreateDocxInput,
    ReadDocumentInput,
    ReadEmailInput,
    ReadJobPostInput,
    SendEmailInput,
    WebSearchInput,
)


def test_check_inbox_input_accepts_defaults() -> None:
    model = CheckInboxInput()
    assert model.query == "in:inbox"
    assert model.max_emails == 8


@pytest.mark.parametrize("bad_max", [0, 16, -1])
def test_check_inbox_input_bounds_max_emails(bad_max: int) -> None:
    with pytest.raises(ValidationError):
        CheckInboxInput(max_emails=bad_max)


def test_check_inbox_rejects_control_chars_and_extra_fields() -> None:
    with pytest.raises(ValidationError):
        CheckInboxInput(query="in:inbox\nBcc: x")
    with pytest.raises(ValidationError):
        CheckInboxInput(unknown_field=True)  # type: ignore[call-arg]


def test_read_email_rejects_injection_style_ids() -> None:
    assert ReadEmailInput(email_id="18c2abcd").email_id == "18c2abcd"
    for bad in ("../etc/passwd", "id with spaces", "abc$", ""):
        with pytest.raises(ValidationError):
            ReadEmailInput(email_id=bad)


def test_send_email_validates_address_and_lengths() -> None:
    valid = SendEmailInput(to="budi@example.com", subject="Hi", body="Hello")
    assert valid.to == "budi@example.com"
    for bad_to in ("not-an-email", "a@b", "a@b.com\nBcc: x@y.com"):
        with pytest.raises(ValidationError):
            SendEmailInput(to=bad_to, subject="Hi", body="Hello")
    with pytest.raises(ValidationError):
        SendEmailInput(to="budi@example.com", subject="Hi", body="x" * 20_001)


def test_read_document_blocks_traversal_and_secrets(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")

    assert ReadDocumentInput(file_path="notes.txt").file_path == "notes.txt"

    for bad in ("../outside.txt", "/etc/passwd", ".env", ".git/config"):
        with pytest.raises(ValidationError):
            ReadDocumentInput(file_path=bad)


def test_read_job_post_blocks_local_and_private_urls() -> None:
    assert (
        ReadJobPostInput(url="https://boards.greenhouse.io/acme/jobs/123").url
        == "https://boards.greenhouse.io/acme/jobs/123"
    )
    for bad in (
        "file:///etc/passwd",
        "http://localhost/admin",
        "http://127.0.0.1/",
        "http://10.0.0.1/",
        "http://192.168.1.5/",
        "http://[::1]/",
    ):
        with pytest.raises(ValidationError):
            ReadJobPostInput(url=bad)


def test_create_chart_validates_shape_and_finite_values() -> None:
    valid = CreateChartInput(
        filename="sales",
        chart_type="bar",
        title="Sales",
        labels=["A", "B"],
        values=[1, 2],
    )
    assert valid.chart_type == "bar"

    with pytest.raises(ValidationError):
        CreateChartInput(
            filename="sales",
            chart_type="bar",
            title="Sales",
            labels=["A"],
            values=[1, 2],
        )
    with pytest.raises(ValidationError):
        CreateChartInput(
            filename="sales",
            chart_type="radar",  # type: ignore[arg-type]
            title="Sales",
            labels=["A"],
            values=[1],
        )
    with pytest.raises(ValidationError):
        CreateChartInput(
            filename="sales",
            chart_type="line",
            title="Sales",
            labels=["A"],
            values=[math.nan],
        )


def test_create_diagram_builds_mermaid_from_structured_graph() -> None:
    model = CreateDiagramInput(
        filename="architecture",
        title="Web architecture",
        description="Request flow",
        direction="LR",
        groups=[
            {"id": "cloud", "label": "AWS Cloud"},
            {"id": "vpc", "label": "Production VPC", "parent": "cloud"},
        ],
        nodes=[
            {"id": "client", "label": "Client", "shape": "rounded"},
            {"id": "alb", "label": "ALB", "group": "vpc", "shape": "box"},
            {"id": "api", "label": "Payments API", "group": "vpc"},
            {"id": "db", "label": "Orders DB", "group": "vpc", "shape": "database"},
            {"id": "ok", "label": "Authorized?", "shape": "decision"},
        ],
        edges=[
            {"source": "client", "target": "alb", "label": "HTTPS"},
            {"source": "alb", "target": "api", "style": "thick"},
            {"source": "api", "target": "db", "style": "dotted"},
            {"source": "api", "target": "ok", "style": "line"},
        ],
        ascii_preview="Client -> ALB",
    )
    assert model.description == "Request flow"
    assert model.ascii_preview == "Client -> ALB"
    assert model.to_mermaid() == (
        "%% title: Web architecture\n"
        "flowchart LR\n"
        '    n0("Client")\n'
        '    n4{"Authorized?"}\n'
        '    subgraph g0 ["AWS Cloud"]\n'
        '        subgraph g1 ["Production VPC"]\n'
        '            n1["ALB"]\n'
        '            n2("Payments API")\n'
        '            n3[("Orders DB")]\n'
        "        end\n"
        "    end\n"
        "    n0 -->|HTTPS| n1\n"
        "    n1 ==> n2\n"
        "    n2 -.-> n3\n"
        "    n2 --- n4\n"
    )

    escaped = CreateDiagramInput(
        filename="escaped",
        title="Escaped",
        nodes=[{"id": "api", "label": 'API "quoted" & <edge>\nNext line'}],
        edges=[{"source": "api", "target": "api", "label": "A|B"}],
    )
    rendered = escaped.to_mermaid()
    assert (
        'n0("API &quot;quoted&quot; &amp; &lt;edge&gt;<br/>Next line")'
        in rendered
    )
    assert "n0 -->|A/B| n0" in rendered


def test_create_diagram_rejects_invalid_references_and_unsafe_input() -> None:
    valid_node = {"id": "api", "label": "API"}
    for bad in (
        {"nodes": []},
        {"nodes": [valid_node, valid_node]},
        {"nodes": [{"id": "api", "label": "API", "group": "missing"}]},
        {"nodes": [valid_node], "edges": [{"source": "api", "target": "db"}]},
        {"nodes": [valid_node], "groups": [{"id": "g", "label": "G", "parent": "x"}]},
        {
            "nodes": [valid_node],
            "groups": [
                {"id": "a", "label": "A", "parent": "b"},
                {"id": "b", "label": "B", "parent": "a"},
            ],
        },
        {"nodes": [valid_node], "groups": [{"id": "a", "label": "A", "parent": "a"}]},
        {"nodes": [{"id": "api", "label": "API\x00"}]},
        {"nodes": [valid_node], "direction": "XX"},
        {"nodes": [valid_node], "unexpected": "value"},
    ):
        payload = {
            "filename": "diagram",
            "title": "Diagram",
            **bad,
        }
        with pytest.raises(ValidationError):
            CreateDiagramInput.model_validate(payload)

    with pytest.raises(ValidationError):
        CreateDiagramInput(
            filename="../evil",
            title="Bad",
            nodes=[valid_node],
        )


def test_create_docx_blocks_path_traversal_and_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        CreateDocxInput(
            filename="../evil",
            title="Doc",
            sections=[{"heading": "A", "text": "B"}],
        )
    with pytest.raises(ValidationError):
        CreateDocxInput(
            filename="safe.docx",
            title="Doc",
            sections=[{"heading": "A", "unexpected": "B"}],
        )


def test_calculator_and_web_search_validation() -> None:
    assert CalculatorInput(expression="2 + 3 * 4").expression == "2 + 3 * 4"
    for bad in ("__import__('os')", "2 + x", "a" * 201):
        with pytest.raises(ValidationError):
            CalculatorInput(expression=bad)

    assert WebSearchInput(query="latest python").max_results == 8
    with pytest.raises(ValidationError):
        WebSearchInput(query="x", max_results=11)
