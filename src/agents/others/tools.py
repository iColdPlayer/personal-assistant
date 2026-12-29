from __future__ import annotations
import ast
import json
import os
import platform
import urllib.request
from datetime import datetime
from functools import lru_cache
from typing import Any
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

from ddgs import DDGS
from langchain_core.tools import tool

from agents.utils.schemas import CalculatorInput, WebSearchInput

DEFAULT_TZ = os.getenv("USER_TIMEZONE", "Asia/Jakarta")
DEFAULT_COUNTRY = os.getenv("USER_COUNTRY", "Indonesia")


@lru_cache(maxsize=1024)
def _get_geo_from_ip(ip_address: str) -> tuple[str, str]:
    """Resolve IP to (timezone, country) with fast 1.5s timeout and local fallback."""
    if not ip_address or ip_address in ("127.0.0.1", "::1", "localhost"):
        return DEFAULT_TZ, DEFAULT_COUNTRY

    url = f"{urljoin('http://ip-api.com', f'/json/{ip_address}')}?fields=status,country,timezone"
    try:
        with urllib.request.urlopen(url, timeout=1.5) as response:
            data = json.loads(response.read().decode())
            if data.get("status") == "success":
                return data.get("timezone", DEFAULT_TZ), data.get("country", DEFAULT_COUNTRY)
    except Exception:
        pass

    return DEFAULT_TZ, DEFAULT_COUNTRY


def get_user_time_context(user_ip: str = "") -> str:
    """Inject current local date/time into system prompt."""
    user_timezone, user_country = _get_geo_from_ip(user_ip)
    try:
        tz = ZoneInfo(user_timezone)
    except Exception:
        tz = ZoneInfo("UTC")

    now = datetime.now(tz=tz)
    fmt = "%#I:%M %p %Z on %A, %B %#d, %Y" if platform.system() == "Windows" else "%-I:%M %p %Z on %A, %B %-d, %Y"
    time_str = now.strftime(fmt)

    return f"Current local time: {time_str} ({user_country})." if user_country else f"Current local time: {time_str}."


@tool(args_schema=CalculatorInput, return_direct=True)
def calculator(expression: str) -> str:
    """Evaluate arithmetic (+, -, *, /, %, **, parentheses)."""
    parsed = ast.parse(expression, mode="eval")
    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Mod,
        ast.Pow,
        ast.USub,
        ast.UAdd,
        ast.Load,
    )
    for node in ast.walk(parsed):
        if not isinstance(node, allowed_nodes):
            raise ValueError("Unsupported syntax")
        if isinstance(node, ast.Constant) and not isinstance(
            node.value, (int, float)
        ):
            raise ValueError("Only numeric constants are allowed")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exponent = node.right
            if not (
                isinstance(exponent, ast.Constant)
                and isinstance(exponent.value, (int, float))
                and abs(exponent.value) <= 100
            ):
                raise ValueError("Exponent must be a constant <= 100")

    result: Any = eval(compile(parsed, "<calculator>", "eval"), {"__builtins__": {}}, {})
    return str(result)


@lru_cache(maxsize=128)
def _cached_ddgs(query: str, max_results: int) -> str:
    """Persistent multi-backend DDGS search with automatic fallback when results are thin."""
    seen_urls: set[str] = set()
    collected: list[dict] = []

    # Try primary backend first, then fallback backends if DDGS returns < 5 results
    for backend in ("auto", "html", "lite"):
        if len(collected) >= max_results:
            break
        try:
            hits = DDGS(timeout=6).text(
                query,
                max_results=max_results,
                backend=backend,
                safesearch="off",
            )
            for r in hits or []:
                href = r.get("href", "")
                if href and href not in seen_urls:
                    seen_urls.add(href)
                    collected.append(r)
                    if len(collected) >= max_results:
                        break
        except Exception:
            continue

    if not collected:
        return "No results found. Try simpler keywords."

    # Compact format: packs 8 sources into ~650 tokens instead of 3 bloated ones
    return "\n\n".join(
        f"[{i}] {r.get('title', '').strip()} ({r.get('href', '')})\n{r.get('body', '').strip()[:280]}"
        for i, r in enumerate(collected, start=1)
    )


@tool(args_schema=WebSearchInput)
def web_search(query: str, max_results: int = 8) -> str:
    """Search the web for news, prices, versions, or current facts. Include current year if time-sensitive."""
    clean_q = " ".join(query.strip().split())
    if not clean_q:
        return "Empty query."
    # Always fetch at least 7 results so the LLM never gets stuck with 1-3 thin hits
    target = max(7, min(max_results, 10))
    return _cached_ddgs(clean_q, target)


OTHER_TOOLS = [calculator, web_search]