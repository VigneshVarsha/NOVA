from __future__ import annotations

import os
import subprocess
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from runtime.db import NovaDB
from runtime.db.nova_db import ROOT_DIR

NOTES_DIR = ROOT_DIR / "notes"

SAFE_TOOLS = frozenset(
    {"web_search", "get_current_datetime", "get_memories", "save_memory"}
)
SYSTEM_ACTION_TOOLS = frozenset(
    {"create_local_note", "open_url", "open_app"}
)

ALLOWED_APPS: dict[str, str] = {
    "notepad": "notepad.exe",
    "calc": "calc.exe",
    "explorer": "explorer.exe",
}

ALLOWED_NOTE_EXTENSIONS = frozenset({".txt", ".md"})


# ---------------------------------------------------------------------------
# Safe Read-Only Tools (auto-execute immediately)
# ---------------------------------------------------------------------------


def web_search(query: str, max_results: int = 5) -> dict[str, Any]:
    """Search the web using Tavily (requires TAVILY_API_KEY in .env)."""
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return {
            "ok": False,
            "message": "TAVILY_API_KEY is not configured in .env. Web search is unavailable.",
            "results": [],
        }
    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=query,
            max_results=max(1, min(int(max_results), 5)),
        )
        raw_results = response.get("results", []) if isinstance(response, dict) else []
        cleaned = [
            {
                "title": r.get("title", ""),
                "url": r.get("url", ""),
                "content": (r.get("content", "") or "")[:400],
            }
            for r in raw_results
        ]
        return {"ok": True, "query": query, "results": cleaned}
    except Exception as exc:
        return {"ok": False, "message": f"Web search error: {exc}", "results": []}


def get_current_datetime() -> dict[str, str]:
    """Return the local date, time, and day of week."""
    now = datetime.now()
    return {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "day_of_week": now.strftime("%A"),
        "iso": now.isoformat(timespec="seconds"),
    }


def get_memories(db: NovaDB) -> list[dict[str, Any]]:
    """Read saved facts from NovaDB."""
    return db.get_memories()


def save_memory(db: NovaDB, key: str, value: str) -> dict[str, Any]:
    """Save a personal preference or fact into NovaDB."""
    clean_key = key.strip()
    if not clean_key:
        return {"ok": False, "error": "Memory key cannot be empty"}
    saved = db.set_memory(clean_key, value.strip(), source="agent_tool")
    return {"ok": True, "memory": saved}


# ---------------------------------------------------------------------------
# System Action Tools (MUST require user approval — NEVER execute automatically)
# ---------------------------------------------------------------------------


def _resolve_note_path(filename: str, notes_dir: Path | None = None) -> Path:
    """Resolve note path strictly inside NOTES_DIR, blocking path traversal."""
    base_dir = (notes_dir or NOTES_DIR).resolve()
    raw = filename.strip()
    if not raw:
        raise ValueError("Filename cannot be empty.")
    if Path(raw).is_absolute():
        raise ValueError("Absolute paths are not allowed for local notes.")
    candidate = (base_dir / raw).resolve()
    try:
        candidate.relative_to(base_dir)
    except ValueError as exc:
        raise ValueError("Path traversal outside notes directory is blocked.") from exc
    if candidate.suffix.lower() not in ALLOWED_NOTE_EXTENSIONS:
        candidate = candidate.with_suffix(".txt")
    return candidate


def create_local_note(
    filename: str,
    content: str,
    notes_dir: Path | None = None,
) -> dict[str, Any]:
    """Write a .txt or .md note strictly inside PROJECT_NOVA/notes/."""
    target = _resolve_note_path(filename, notes_dir=notes_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {
        "ok": True,
        "path": str(target),
        "bytes": len(content.encode("utf-8")),
    }


def open_url(url: str) -> dict[str, Any]:
    """Open an http/https URL in the user's default browser."""
    clean = url.strip()
    parsed = urlparse(clean)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Only valid http/https URLs are allowed, got: {clean!r}")
    opened = bool(webbrowser.open(clean))
    return {"ok": opened, "url": clean}


def open_app(app_name: str) -> dict[str, Any]:
    """Launch an allowlisted Windows application only."""
    key = app_name.strip().lower()
    if key.endswith(".exe"):
        key = key[:-4]
    exe = ALLOWED_APPS.get(key)
    if exe is None:
        allowed = ", ".join(sorted(ALLOWED_APPS))
        raise ValueError(f"App {app_name!r} is not allowlisted. Allowed: {allowed}")
    subprocess.Popen([exe], shell=False)
    return {"ok": True, "app": key, "executable": exe}


def execute_system_action(
    action_type: str,
    payload: dict[str, Any],
    db: NovaDB,
    notes_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute an approved system action strictly through allowlisted handlers."""
    if action_type == "create_local_note":
        return create_local_note(
            filename=str(payload.get("filename", "")),
            content=str(payload.get("content", "")),
            notes_dir=notes_dir,
        )
    if action_type == "open_url":
        return open_url(url=str(payload.get("url", "")))
    if action_type == "open_app":
        return open_app(app_name=str(payload.get("app_name", "")))
    if action_type == "save_note":
        key = payload.get("key")
        value = payload.get("value")
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError("Invalid note action payload")
        saved = db.set_memory(key, value, source="approved_action")
        return {"ok": True, "memory": saved}
    raise ValueError(f"Unsupported local action: {action_type}")


def execute_safe_tool(
    name: str,
    args: dict[str, Any],
    db: NovaDB,
) -> dict[str, Any]:
    """Execute a safe read-only / memory tool."""
    if name == "web_search":
        return web_search(query=str(args.get("query", "")))
    if name == "get_current_datetime":
        return get_current_datetime()
    if name == "get_memories":
        return {"memories": get_memories(db)}
    if name == "save_memory":
        return save_memory(
            db,
            key=str(args.get("key", "")),
            value=str(args.get("value", "")),
        )
    raise ValueError(f"Unknown safe tool: {name}")


def tool_display_label(name: str) -> str:
    """Short UI badge label for a tool used during a response."""
    return {
        "web_search": "Web Search",
        "get_current_datetime": "Checked Date/Time",
        "get_memories": "Read Memory",
        "save_memory": "Saved Memory",
        "create_local_note": "Note Request",
        "open_url": "Open URL Request",
        "open_app": "Open App Request",
    }.get(name, name)
