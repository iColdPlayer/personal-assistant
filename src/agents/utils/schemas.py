from __future__ import annotations

import ipaddress
import math
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_BODY_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_EMAIL_RE = re.compile(r"^[^@\s,;<>\"']+@[^@\s,;<>\"']+\.[A-Za-z]{2,}$")
_CALC_ALLOWED_RE = re.compile(r"^[0-9\s+\-*/().%]+$")
_SENSITIVE_PARTS = {
    ".env",
    ".env.local",
    ".env.example",
    "credentials.json",
    "token.json",
    ".git",
    ".langchain_cache.db",
    ".vectors.json",
    ".langgraph_api",
    "__pycache__",
}


class StrictModel(BaseModel):
    """Shared strict base: reject unknown fields instead of silently ignoring them."""

    model_config = ConfigDict(extra="forbid")


def _reject_control_chars(value: str) -> str:
    if _CONTROL_CHARS.search(value):
        raise ValueError("control characters are not allowed")
    return value


def _reject_body_control_chars(value: str) -> str:
    """Allow newlines/tabs in multiline content but reject other control bytes."""
    if _BODY_CONTROL_CHARS.search(value):
        raise ValueError("control characters are not allowed")
    return value


def _validate_text(value: str, *, max_length: int, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty")
    if len(cleaned) > max_length:
        raise ValueError(f"{field_name} must be at most {max_length} characters")
    return _reject_control_chars(cleaned)


def _validate_gmail_id(value: str) -> str:
    cleaned = value.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", cleaned):
        raise ValueError("invalid email_id format")
    return cleaned


def _validate_email(value: str) -> str:
    cleaned = value.strip()
    if len(cleaned) > 254 or not _EMAIL_RE.fullmatch(cleaned):
        raise ValueError("invalid email address")
    return cleaned


def _validate_filename(value: str) -> str:
    cleaned = value.strip()
    _reject_control_chars(cleaned)
    if ".." in cleaned:
        raise ValueError("filename must not contain '..'")

    # Strip safe relative folder prefixes (like 'outputs/file.xlsx' -> 'file.xlsx')
    normalized = cleaned.replace("\\", "/")
    if normalized.startswith("/"):
        raise ValueError("filename must not be an absolute path")

    base = Path(normalized).name
    if not base or len(base) > 128:
        raise ValueError("filename must be 1-128 characters")
    if base.startswith("."):
        raise ValueError("filename must not be hidden")
    return base

# def _validate_filename(value: str) -> str:
#     cleaned = value.strip()
#     if not cleaned or len(cleaned) > 128:
#         raise ValueError("filename must be 1-128 characters")
#     _reject_control_chars(cleaned)
#     if cleaned.startswith(".") or ".." in cleaned:
#         raise ValueError("filename must not be hidden or contain '..'")
#     if any(sep in cleaned for sep in ("/", "\\")):
#         raise ValueError("filename must not contain path separators")
#     return cleaned


def _validate_document_path(value: str) -> str:
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 512:
        raise ValueError("file_path must be 1-512 characters")
    _reject_control_chars(cleaned)

    root = Path.cwd().resolve()
    p = Path(cleaned).expanduser()
    resolved = (p if p.is_absolute() else root / p).resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError("file_path must stay inside the project directory")

    relative_parts = resolved.relative_to(root).parts
    if any(
        part.lower() in _SENSITIVE_PARTS
        or part.startswith(".")
        or part == "__pycache__"
        for part in relative_parts
    ):
        raise ValueError("access to sensitive or hidden files is blocked")
    return cleaned


def _validate_public_url(value: str) -> str:
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 2048:
        raise ValueError("url must be 1-2048 characters")
    _reject_control_chars(cleaned)

    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("url must be http(s) with a hostname")
    host = parsed.hostname.lower().rstrip(".")
    if host in {"localhost", "localhost.localdomain"} or host.endswith(
        (".local", ".internal", ".lan")
    ):
        raise ValueError("local hostnames are not allowed")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if not ip.is_global:
            raise ValueError("private or reserved IP addresses are not allowed")
    return cleaned


class CheckInboxInput(StrictModel):
    query: str = Field(default="in:inbox", min_length=1, max_length=200)
    max_emails: int = Field(default=8, ge=1, le=15)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        return _validate_text(value, max_length=200, field_name="query")


class SyncInboxInput(StrictModel):
    query: str = Field(default="in:inbox", min_length=1, max_length=200)
    max_emails: int = Field(default=10, ge=1, le=25)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        return _validate_text(value, max_length=200, field_name="query")


class SearchEmailsInput(StrictModel):
    question: str = Field(min_length=1, max_length=500)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        return _validate_text(value, max_length=500, field_name="question")


class ReadEmailInput(StrictModel):
    email_id: str = Field(min_length=1, max_length=128)

    @field_validator("email_id")
    @classmethod
    def validate_email_id(cls, value: str) -> str:
        return _validate_gmail_id(value)


class SendEmailInput(StrictModel):
    to: str = Field(min_length=3, max_length=254)
    subject: str = Field(min_length=1, max_length=500)
    body: str = Field(min_length=1, max_length=20_000)

    @field_validator("to")
    @classmethod
    def validate_to(cls, value: str) -> str:
        return _validate_email(value)

    @field_validator("subject")
    @classmethod
    def validate_subject(cls, value: str) -> str:
        return _validate_text(value, max_length=500, field_name="subject")

    @field_validator("body")
    @classmethod
    def validate_body(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("body must not be empty")
        if len(value) > 20_000:
            raise ValueError("body must be at most 20000 characters")
        return _reject_body_control_chars(value)


class ReplyToEmailInput(StrictModel):
    email_id: str = Field(min_length=1, max_length=128)
    body: str = Field(min_length=1, max_length=20_000)

    @field_validator("email_id")
    @classmethod
    def validate_email_id(cls, value: str) -> str:
        return _validate_gmail_id(value)

    @field_validator("body")
    @classmethod
    def validate_body(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("body must not be empty")
        if len(value) > 20_000:
            raise ValueError("body must be at most 20000 characters")
        return _reject_body_control_chars(value)


class ReadDocumentInput(StrictModel):
    file_path: str = Field(min_length=1, max_length=512)

    @field_validator("file_path")
    @classmethod
    def validate_file_path(cls, value: str) -> str:
        return _validate_document_path(value)


class CreateDocxInput(StrictModel):
    filename: str = Field(min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=300)
    sections: list[dict[str, Any]] = Field(min_length=1, max_length=100)

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        return _validate_filename(value)

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        return _validate_text(value, max_length=300, field_name="title")

    @field_validator("sections")
    @classmethod
    def validate_sections(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        allowed = {"heading", "text", "bullets"}
        for section in value:
            if not set(section).issubset(allowed):
                raise ValueError("sections may only contain heading, text, bullets")
            if "bullets" in section and (
                not isinstance(section["bullets"], list)
                or len(section["bullets"]) > 100
                or not all(isinstance(b, str) for b in section["bullets"])
            ):
                raise ValueError("bullets must be a list of strings")
        return value


class CreateExcelInput(StrictModel):
    filename: str = Field(min_length=1, max_length=128)
    sheets: list[dict[str, Any]] = Field(min_length=1, max_length=50)

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        return _validate_filename(value)

    @field_validator("sheets")
    @classmethod
    def validate_sheets(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        allowed = {"name", "headers", "rows"}
        for sheet in value:
            if not set(sheet).issubset(allowed):
                raise ValueError("sheets may only contain name, headers, rows")
            if "rows" in sheet:
                if not isinstance(sheet["rows"], list) or len(sheet["rows"]) > 10_000:
                    raise ValueError("rows must be a list (max 10000)")
        return value


class CreatePdfInput(StrictModel):
    filename: str = Field(min_length=1, max_length=128)
    markdown: str = Field(min_length=1, max_length=50_000)

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        return _validate_filename(value)

    @field_validator("markdown")
    @classmethod
    def validate_markdown(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("markdown must not be empty")
        return _reject_body_control_chars(value)


class CreatePptxInput(StrictModel):
    filename: str = Field(min_length=1, max_length=128)
    deck_title: str = Field(min_length=1, max_length=300)
    slides: list[dict[str, Any]] = Field(min_length=1, max_length=100)

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        return _validate_filename(value)

    @field_validator("deck_title")
    @classmethod
    def validate_deck_title(cls, value: str) -> str:
        return _validate_text(value, max_length=300, field_name="deck_title")

    @field_validator("slides")
    @classmethod
    def validate_slides(cls, value: list[dict[str, Any]]) -> list[dict[str, Any]]:
        allowed = {"title", "bullets"}
        for slide in value:
            if not set(slide).issubset(allowed):
                raise ValueError("slides may only contain title, bullets")
            if "bullets" in slide and (
                not isinstance(slide["bullets"], list)
                or len(slide["bullets"]) > 100
                or not all(isinstance(b, str) for b in slide["bullets"])
            ):
                raise ValueError("bullets must be a list of strings")
        return value


class DiagramNode(StrictModel):
    id: str = Field(
        min_length=1,
        max_length=64,
        description="Unique node key referenced by edges/groups, e.g. 'api'.",
    )
    label: str = Field(
        min_length=1,
        max_length=160,
        description="Short visible label, e.g. 'Payments API'.",
    )
    group: str | None = Field(
        default=None,
        max_length=64,
        description="Optional group id that contains this node.",
    )
    shape: Literal["rounded", "box", "database", "decision"] = Field(
        default="rounded",
        description="Node shape: rounded (service), box (component), database, or decision.",
    )

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("id must not be empty")
        return _reject_control_chars(cleaned)

    @field_validator("label")
    @classmethod
    def validate_label(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("label must not be empty")
        if len(cleaned) > 160:
            raise ValueError("label must be at most 160 characters")
        return _reject_body_control_chars(cleaned)

    @field_validator("group")
    @classmethod
    def validate_group(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        return _reject_control_chars(cleaned)


class DiagramEdge(StrictModel):
    source: str = Field(
        min_length=1, max_length=64, description="Source node id."
    )
    target: str = Field(
        min_length=1, max_length=64, description="Target node id."
    )
    label: str = Field(
        default="",
        max_length=120,
        description="Optional edge label such as protocol or action.",
    )
    style: Literal["arrow", "line", "dotted", "thick"] = Field(
        default="arrow",
        description="Edge style: arrow, line, dotted, or thick.",
    )

    @field_validator("source", "target")
    @classmethod
    def validate_endpoint(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("edge endpoint must not be empty")
        return _reject_control_chars(cleaned)

    @field_validator("label")
    @classmethod
    def validate_label(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            return ""
        if len(cleaned) > 120:
            raise ValueError("label must be at most 120 characters")
        return _reject_body_control_chars(cleaned)


class DiagramGroup(StrictModel):
    id: str = Field(
        min_length=1,
        max_length=64,
        description="Unique group key referenced by nodes or child groups.",
    )
    label: str = Field(
        min_length=1,
        max_length=120,
        description="Visible group title, e.g. 'AWS VPC' or 'Private subnet'.",
    )
    parent: str | None = Field(
        default=None,
        max_length=64,
        description="Optional parent group id for nested groups.",
    )

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("id must not be empty")
        return _reject_control_chars(cleaned)

    @field_validator("label")
    @classmethod
    def validate_label(cls, value: str) -> str:
        return _validate_text(value, max_length=120, field_name="label")

    @field_validator("parent")
    @classmethod
    def validate_parent(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        return _reject_control_chars(cleaned)


class CreateChartInput(StrictModel):
    filename: str = Field(min_length=1, max_length=128)
    chart_type: Literal["bar", "line", "pie"]
    title: str = Field(min_length=1, max_length=300)
    labels: list[str] = Field(min_length=1, max_length=50)
    values: list[float] = Field(min_length=1, max_length=50)

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        return _validate_filename(value)

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        return _validate_text(value, max_length=300, field_name="title")

    @field_validator("labels")
    @classmethod
    def validate_labels(cls, value: list[str]) -> list[str]:
        cleaned = []
        for label in value:
            item = _validate_text(label, max_length=100, field_name="label")
            cleaned.append(item)
        return cleaned

    @field_validator("values")
    @classmethod
    def validate_values(cls, value: list[float]) -> list[float]:
        if any(not math.isfinite(v) for v in value):
            raise ValueError("values must be finite numbers")
        return value

    @model_validator(mode="after")
    def validate_lengths_match(self):
        if len(self.labels) != len(self.values):
            raise ValueError("labels and values must have the same length")
        return self


class DiagramColumn(StrictModel):
    name: str = Field(
        min_length=1,
        max_length=128,
        description="Column name, e.g. 'id' or 'customer_id'.",
    )
    data_type: str = Field(
        min_length=1,
        max_length=64,
        description="Column data type, e.g. 'int', 'varchar(255)', 'uuid'.",
    )
    key: Literal["PK", "FK", "UK"] | None = Field(
        default=None,
        description="Optional key marker: PK (primary key), FK (foreign key), or UK (unique key).",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _validate_text(value, max_length=128, field_name="column name")

    @field_validator("data_type")
    @classmethod
    def validate_data_type(cls, value: str) -> str:
        return _validate_text(value, max_length=64, field_name="data_type")


class DiagramTable(StrictModel):
    name: str = Field(
        min_length=1,
        max_length=128,
        description="Table/entity name, e.g. 'customers' or 'orders'.",
    )
    columns: list[DiagramColumn] = Field(
        min_length=1,
        max_length=100,
        description="Columns/attributes with name, data_type, and optional key (PK/FK/UK).",
    )

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        return _validate_text(value, max_length=128, field_name="table name")

    @field_validator("columns")
    @classmethod
    def validate_columns(cls, value: list[DiagramColumn]) -> list[DiagramColumn]:
        names = [column.name for column in value]
        if len(set(names)) != len(names):
            raise ValueError("column names must be unique within a table")
        return value


class DiagramRelation(StrictModel):
    from_table: str = Field(
        min_length=1,
        max_length=128,
        description="Table on the left/source side of the relationship.",
    )
    to_table: str = Field(
        min_length=1,
        max_length=128,
        description="Table on the right/target side of the relationship.",
    )
    cardinality: Literal[
        "||--||",
        "||--o{",
        "||--o|",
        "||--|{",
        "}o--||",
        "}o--o{",
        "}o--o|",
        "}o--|{",
        "}|--||",
        "}|--o{",
        "}|--o|",
        "}|--|{",
    ] = Field(
        default="||--o{",
        description="Mermaid ER cardinality, e.g. '||--o{' (one-to-many) or '||--||' (one-to-one).",
    )
    label: str = Field(
        default="",
        max_length=120,
        description="Optional relationship label, e.g. 'places' or 'belongs to'.",
    )

    @field_validator("from_table", "to_table")
    @classmethod
    def validate_table_ref(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("relation table reference must not be empty")
        if len(cleaned) > 128:
            raise ValueError("relation table reference must be at most 128 characters")
        return _reject_control_chars(cleaned)

    @field_validator("label")
    @classmethod
    def validate_label(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            return ""
        if len(cleaned) > 120:
            raise ValueError("label must be at most 120 characters")
        return _reject_body_control_chars(cleaned)


class CreateDiagramInput(StrictModel):
    filename: str = Field(
        min_length=1,
        max_length=128,
        description="Output base filename without extension, e.g. 'merchant-payment-architecture'.",
    )
    title: str = Field(
        min_length=1,
        max_length=300,
        description="Human-readable diagram title.",
    )
    diagram_type: Literal["flowchart", "flow", "architecture", "infrastructure", "erd"] = Field(
        default="flowchart",
        description="Diagram kind: flowchart/flow, architecture, infrastructure, or erd (database entity relationship diagram).",
    )
    description: str = Field(
        default="",
        max_length=5_000,
        description="Optional short explanation shown above the diagram and in Markdown.",
    )
    direction: Literal["LR", "RL", "TB", "BT"] = Field(
        default="LR",
        description="Layout direction: LR (left-to-right) or TB (top-to-bottom).",
    )
    groups: list[DiagramGroup] = Field(
        default_factory=list,
        max_length=30,
        description="Optional visual groups (VPCs, clusters, zones, tiers). Groups can be nested via parent.",
    )
    nodes: list[DiagramNode] = Field(
        default_factory=list,
        max_length=80,
        description="Diagram components/services/datastores. Required for non-ERD diagrams.",
    )
    edges: list[DiagramEdge] = Field(
        default_factory=list,
        max_length=160,
        description="Connections/arrows between node ids, with optional short labels.",
    )
    tables: list[DiagramTable] = Field(
        default_factory=list,
        max_length=50,
        description="ERD database tables/entities. Required when diagram_type='erd'.",
    )
    relations: list[DiagramRelation] = Field(
        default_factory=list,
        max_length=160,
        description="ERD relationships between tables (from_table, to_table, cardinality, label).",
    )
    ascii_preview: str = Field(
        default="",
        max_length=20_000,
        description="Optional plain-text ASCII diagram for the Markdown export.",
    )

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, value: str) -> str:
        return _validate_filename(value)

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        return _validate_text(value, max_length=300, field_name="title")

    @field_validator("description")
    @classmethod
    def validate_description(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) > 5_000:
            raise ValueError("description must be at most 5000 characters")
        return _reject_body_control_chars(cleaned) if cleaned else ""

    @field_validator("ascii_preview")
    @classmethod
    def validate_ascii_preview(cls, value: str) -> str:
        cleaned = value.strip("\n")
        if len(cleaned) > 20_000:
            raise ValueError("ascii_preview must be at most 20000 characters")
        return _reject_body_control_chars(cleaned) if cleaned.strip() else ""

    @model_validator(mode="after")
    def validate_references(self):
        if self.diagram_type == "erd":
            if not self.tables:
                raise ValueError("tables must not be empty for an ERD diagram")
        elif not self.nodes:
            raise ValueError("nodes must not be empty")
        node_ids = [node.id for node in self.nodes]
        if len(set(node_ids)) != len(node_ids):
            raise ValueError("node ids must be unique")
        group_ids = [group.id for group in self.groups]
        if len(set(group_ids)) != len(group_ids):
            raise ValueError("group ids must be unique")
        group_set = set(group_ids)
        node_set = set(node_ids)
        for node in self.nodes:
            if node.group is not None and node.group not in group_set:
                raise ValueError(f"node '{node.id}' references unknown group '{node.group}'")
        for group in self.groups:
            if group.parent is not None and group.parent not in group_set:
                raise ValueError(f"group '{group.id}' references unknown parent '{group.parent}'")
            if group.parent == group.id:
                raise ValueError(f"group '{group.id}' cannot be its own parent")
        parent_map = {group.id: group.parent for group in self.groups}
        for group_id in group_ids:
            seen = {group_id}
            current = parent_map.get(group_id)
            while current is not None:
                if current in seen:
                    raise ValueError("group parents must not form a cycle")
                seen.add(current)
                current = parent_map.get(current)
        for edge in self.edges:
            if edge.source not in node_set:
                raise ValueError(f"edge source '{edge.source}' is not a node id")
            if edge.target not in node_set:
                raise ValueError(f"edge target '{edge.target}' is not a node id")
        table_names = [table.name for table in self.tables]
        if len(set(table_names)) != len(table_names):
            raise ValueError("table names must be unique")
        table_set = set(table_names)
        for relation in self.relations:
            if relation.from_table not in table_set:
                raise ValueError(
                    f"relation from_table '{relation.from_table}' is not a table name"
                )
            if relation.to_table not in table_set:
                raise ValueError(
                    f"relation to_table '{relation.to_table}' is not a table name"
                )
        return self

    def to_mermaid(self) -> str:
        """Render Mermaid source from the structured diagram data."""
        title = " ".join(self.title.strip().splitlines()).strip()
        prefix = f"%% title: {title}\n" if title else ""
        if self.diagram_type == "erd":
            return prefix + self._to_mermaid_erd()
        node_refs = {node.id: f"n{idx}" for idx, node in enumerate(self.nodes)}
        group_refs = {group.id: f"g{idx}" for idx, group in enumerate(self.groups)}

        groups_by_parent: dict[str | None, list[DiagramGroup]] = {}
        for group in self.groups:
            groups_by_parent.setdefault(group.parent, []).append(group)
        nodes_by_group: dict[str | None, list[DiagramNode]] = {}
        for node in self.nodes:
            nodes_by_group.setdefault(node.group, []).append(node)

        lines = [f"flowchart {self.direction}"]

        def add_nodes(group_id: str | None, depth: int) -> None:
            indent = "    " * depth
            for node in nodes_by_group.get(group_id, []):
                label = _mermaid_label(node.label)
                ref = node_refs[node.id]
                if node.shape == "database":
                    lines.append(f'{indent}{ref}[("{label}")]')
                elif node.shape == "decision":
                    lines.append(f'{indent}{ref}{{"{label}"}}')
                elif node.shape == "box":
                    lines.append(f'{indent}{ref}["{label}"]')
                else:
                    lines.append(f'{indent}{ref}("{label}")')

        def add_group(group: DiagramGroup, depth: int) -> None:
            indent = "    " * depth
            lines.append(
                f'{indent}subgraph {group_refs[group.id]} '
                f'["{_mermaid_label(group.label)}"]'
            )
            add_nodes(group.id, depth + 1)
            for child in groups_by_parent.get(group.id, []):
                add_group(child, depth + 1)
            lines.append(f"{indent}end")

        add_nodes(None, 1)
        for root_group in groups_by_parent.get(None, []):
            add_group(root_group, 1)

        edge_operators = {
            "arrow": "-->",
            "line": "---",
            "dotted": "-.->",
            "thick": "==>",
        }
        for edge in self.edges:
            operator = edge_operators[edge.style]
            source_ref = node_refs[edge.source]
            target_ref = node_refs[edge.target]
            if edge.label:
                label = _mermaid_edge_label(edge.label)
                lines.append(f"    {source_ref} {operator}|{label}| {target_ref}")
            else:
                lines.append(f"    {source_ref} {operator} {target_ref}")
        return prefix + "\n".join(lines) + "\n"

    def _to_mermaid_erd(self) -> str:
        refs = {
            table.name: _mermaid_identifier(table.name)
            for table in self.tables
        }
        lines = ["erDiagram"]
        for table in self.tables:
            lines.append(f"    {refs[table.name]} {{")
            for column in table.columns:
                parts = [
                    _mermaid_identifier(column.data_type),
                    _mermaid_identifier(column.name),
                ]
                if column.key:
                    parts.append(column.key)
                lines.append(f"        {' '.join(parts)}")
            lines.append("    }")
        for relation in self.relations:
            label = _mermaid_erd_label(relation.label) or "relates to"
            lines.append(
                f"    {refs[relation.from_table]} {relation.cardinality} "
                f"{refs[relation.to_table]} : {label}"
            )
        return "\n".join(lines) + "\n"


def _mermaid_identifier(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_()\[\]-]+", "_", value.strip())
    cleaned = cleaned.strip("_") or "item"
    if not re.match(r"[A-Za-z_]", cleaned[0]):
        cleaned = f"_{cleaned}"
    return cleaned


def _mermaid_erd_label(value: str) -> str:
    if not value:
        return ""
    cleaned = " ".join(value.replace('"', "'").split())
    return cleaned[:120]


def _mermaid_label(value: str) -> str:
    escaped = (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
    lines = [line.strip() for line in escaped.splitlines() if line.strip()]
    return "<br/>".join(lines)


def _mermaid_edge_label(value: str) -> str:
    return _mermaid_label(value).replace("|", "/")


class WebSearchInput(StrictModel):
    query: str = Field(min_length=1, max_length=300)
    max_results: int = Field(default=8, ge=1, le=10)

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        return _validate_text(value, max_length=300, field_name="query")


class CalculatorInput(StrictModel):
    expression: str = Field(min_length=1, max_length=200)

    @field_validator("expression")
    @classmethod
    def validate_expression(cls, value: str) -> str:
        cleaned = _validate_text(value, max_length=200, field_name="expression")
        if not _CALC_ALLOWED_RE.fullmatch(cleaned):
            raise ValueError("expression contains unsupported characters")
        return cleaned


class SearchJobsInput(StrictModel):
    role: str = Field(min_length=1, max_length=200)
    limit: int = Field(default=8, ge=1, le=20)

    @field_validator("role")
    @classmethod
    def validate_role(cls, value: str) -> str:
        return _validate_text(value, max_length=200, field_name="role")


class ReadJobPostInput(StrictModel):
    url: str = Field(min_length=1, max_length=2048)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        return _validate_public_url(value)
