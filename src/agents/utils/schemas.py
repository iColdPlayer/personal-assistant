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
    if not cleaned or len(cleaned) > 128:
        raise ValueError("filename must be 1-128 characters")
    _reject_control_chars(cleaned)
    if cleaned.startswith(".") or ".." in cleaned:
        raise ValueError("filename must not be hidden or contain '..'")
    if any(sep in cleaned for sep in ("/", "\\")):
        raise ValueError("filename must not contain path separators")
    return cleaned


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
