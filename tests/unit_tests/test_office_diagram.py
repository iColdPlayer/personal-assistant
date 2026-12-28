import json

from agents.office import tools as office_tools
from agents.office.tools import list_files, read_document


def test_create_diagram_saves_mermaid_markdown_and_metadata(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.chdir(tmp_path)
    outputs = tmp_path / "outputs"
    monkeypatch.setattr(office_tools, "OUTPUT_DIR", outputs)

    result = office_tools.create_diagram.invoke(
        {
            "filename": "architecture.mmd",
            "title": "Production architecture",
            "description": "Traffic path through AWS.",
            "direction": "LR",
            "groups": [{"id": "vpc", "label": "Production VPC"}],
            "nodes": [
                {"id": "user", "label": "User", "shape": "rounded"},
                {"id": "alb", "label": "ALB", "group": "vpc", "shape": "box"},
                {"id": "app", "label": "ECS Service", "group": "vpc"},
                {"id": "db", "label": "Postgres", "group": "vpc", "shape": "database"},
            ],
            "edges": [
                {"source": "user", "target": "alb", "label": "HTTPS"},
                {"source": "alb", "target": "app"},
                {"source": "app", "target": "db", "style": "dotted"},
            ],
            "ascii_preview": "User -> ALB -> ECS",
        }
    )

    mmd_path = outputs / "architecture.mmd"
    md_path = outputs / "architecture.md"
    meta_path = outputs / "architecture.diagram.json"
    expected_mermaid = (
        "%% title: Production architecture\n"
        "flowchart LR\n"
        '    n0("User")\n'
        '    subgraph g0 ["Production VPC"]\n'
        '        n1["ALB"]\n'
        '        n2("ECS Service")\n'
        '        n3[("Postgres")]\n'
        "    end\n"
        "    n0 -->|HTTPS| n1\n"
        "    n1 --> n2\n"
        "    n2 -.-> n3\n"
    )

    assert office_tools.create_diagram.return_direct is True
    assert mmd_path.exists()
    assert md_path.exists()
    assert meta_path.exists()
    assert mmd_path.read_text(encoding="utf-8") == expected_mermaid
    assert "flowchart diagram" in result
    assert "architecture.mmd" in result
    assert "architecture.md" in result
    assert "displayed in the chat" in result

    markdown = md_path.read_text(encoding="utf-8")
    assert markdown.startswith("# Production architecture\n")
    assert "Traffic path through AWS." in markdown
    assert "```mermaid\n" in markdown
    assert expected_mermaid.rstrip("\n") in markdown
    assert "## ASCII preview" in markdown
    assert "```text\nUser -> ALB -> ECS\n```" in markdown

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    assert metadata["diagram_type"] == "flowchart"
    assert metadata["direction"] == "LR"
    assert metadata["title"] == "Production architecture"
    assert metadata["source_file"] == "architecture.mmd"
    assert metadata["markdown_file"] == "architecture.md"
    assert metadata["ascii_preview"] == "User -> ALB -> ECS"
    assert metadata["mermaid"] == expected_mermaid

    assert "Mermaid diagram" in list_files.invoke({})
    read_back = read_document.invoke({"file_path": "outputs/architecture.mmd"})
    assert "flowchart LR" in read_back
    assert 'n1["ALB"]' in read_back


def test_create_diagram_uses_longer_fence_for_backticks_and_handles_empty_extras(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.chdir(tmp_path)
    outputs = tmp_path / "outputs"
    monkeypatch.setattr(office_tools, "OUTPUT_DIR", outputs)

    office_tools.create_diagram.invoke(
        {
            "filename": "flow",
            "title": "Checkout",
            "nodes": [{"id": "api", "label": "API ```nested```"}],
            "edges": [{"source": "api", "target": "api"}],
        }
    )

    markdown = (outputs / "flow.md").read_text(encoding="utf-8")
    assert "````mermaid\n" in markdown
    assert "\n````\n" in markdown
    assert "ASCII preview" not in markdown
    metadata = json.loads((outputs / "flow.diagram.json").read_text(encoding="utf-8"))
    assert metadata["diagram_type"] == "flowchart"
    assert "description" not in metadata
    assert "ascii_preview" not in metadata


def test_diagram_keywords_and_tool_filter_include_create_diagram() -> None:
    import agents.graph as graph_module

    groups = graph_module._active_groups(
        "draw the production infrastructure architecture on AWS"
    )
    assert "office" in groups
    assert "create_diagram" in graph_module._tool_names_for(groups)

    all_names = {tool.name for tool in graph_module.ALL_TOOLS}
    assert "create_diagram" in all_names
    assert "create_diagram" in graph_module.DIRECT_TOOLS
