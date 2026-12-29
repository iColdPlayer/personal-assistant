import json

from agents.office import tools as office_tools


def test_chart_saves_metadata_for_interactive_ui(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(office_tools, "OUTPUT_DIR", tmp_path)

    office_tools.create_chart_or_diagram.invoke(
        {
            "filename": "sales",
            "chart_type": "bar",
            "title": "Monthly Sales",
            "labels": ["Jan", "Feb", "Mar"],
            "values": [10, 20, 15],
        }
    )

    chart_path = tmp_path / "sales.png"
    meta_path = tmp_path / "sales.chart.json"
    assert chart_path.exists()
    assert meta_path.exists()
    assert json.loads(meta_path.read_text(encoding="utf-8")) == {
        "chart_type": "bar",
        "title": "Monthly Sales",
        "labels": ["Jan", "Feb", "Mar"],
        "values": [10.0, 20.0, 15.0],
    }
