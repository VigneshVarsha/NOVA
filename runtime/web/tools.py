from __future__ import annotations

import os
import shutil
import subprocess
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from runtime.db import NovaDB
from runtime.db.nova_db import ROOT_DIR

NOTES_DIR = ROOT_DIR / "notes"
WORKSPACE_DIR = ROOT_DIR / "workspace"
RAG_BASE_URL = "http://127.0.0.1:8001"

SAFE_TOOLS = frozenset(
    {
        "web_search",
        "get_current_datetime",
        "get_memories",
        "save_memory",
        "search_chat_history",
        "search_my_documents",
        "list_my_documents",
        "summarize_document",
    }
)
SYSTEM_ACTION_TOOLS = frozenset(
    {
        "create_local_note",
        "open_url",
        "open_app",
        "generate_document",
        "move_workspace_file",
    }
)

ALLOWED_APPS: dict[str, str] = {
    "notepad": "notepad.exe",
    "calc": "calc.exe",
    "explorer": "explorer.exe",
    "mspaint": "mspaint.exe",
    "code": "code.cmd",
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


def search_chat_history(
    db: NovaDB,
    query: str,
    limit: int = 5,
    current_conversation_id: str | None = None,
) -> dict[str, Any]:
    """Search older turns and previous conversations outside the current context window."""
    matches = db.search_chat_history(
        query.strip()[:300],
        limit=limit,
        active_conversation_id=current_conversation_id,
    )
    for match in matches:
        if len(match["content"]) > 1200:
            match["content"] = match["content"][:1197].rstrip() + "..."
    return {"ok": True, "query": query, "matches": matches}


def search_my_documents(
    query: str,
    top_k: int = 5,
    rag_base_url: str = RAG_BASE_URL,
) -> dict[str, Any]:
    """Query the local RAG Agent microservice for grounded passages & citations."""
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{rag_base_url.rstrip('/')}/api/rag/query",
                json={"query": query, "top_k": max(1, min(int(top_k), 10)), "use_llm": False},
            )
            resp.raise_for_status()
            data = resp.json()
            return {
                "ok": True,
                "query": query,
                "mode": data.get("mode", "offline-retrieval"),
                "answer": data.get("answer", ""),
                "citations": data.get("citations", []),
            }
    except Exception as exc:
        return {
            "ok": False,
            "message": f"RAG Agent is not reachable at {rag_base_url} ({exc}). Start it with start_nova.ps1.",
            "citations": [],
        }


def list_my_documents(rag_base_url: str = RAG_BASE_URL) -> dict[str, Any]:
    """List documents currently indexed in the local RAG Agent."""
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{rag_base_url.rstrip('/')}/api/rag/documents")
            resp.raise_for_status()
            docs = resp.json()
            return {"ok": True, "documents": docs, "count": len(docs)}
    except Exception as exc:
        return {
            "ok": False,
            "message": f"RAG Agent is not reachable at {rag_base_url} ({exc}).",
            "documents": [],
        }


def summarize_document(doc_id: str, rag_base_url: str = RAG_BASE_URL) -> dict[str, Any]:
    """Request a full-document summary from the local RAG Agent."""
    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{rag_base_url.rstrip('/')}/api/rag/summarize/{doc_id.strip()}",
            )
            resp.raise_for_status()
            data = resp.json()
            return {"ok": True, **data}
    except Exception as exc:
        return {
            "ok": False,
            "message": f"Could not summarize document '{doc_id}': {exc}",
        }


# ---------------------------------------------------------------------------
# System Action Tools (MUST require user approval — NEVER execute automatically)
# ---------------------------------------------------------------------------


def _resolve_note_path(filename: str, notes_dir: Path | None = None) -> Path:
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
    if key.endswith(".exe") or key.endswith(".cmd"):
        key = key.rsplit(".", 1)[0]
    exe = ALLOWED_APPS.get(key)
    if exe is None:
        allowed = ", ".join(sorted(ALLOWED_APPS))
        raise ValueError(f"App {app_name!r} is not allowlisted. Allowed: {allowed}")
    subprocess.Popen([exe], shell=False)
    return {"ok": True, "app": key, "executable": exe}


def generate_document(
    fmt: str,
    topic: str,
    doc_id: str = "",
    rag_base_url: str = RAG_BASE_URL,
) -> dict[str, Any]:
    """Call RAG Agent to generate a downloadable .pdf, .docx, or .pptx file."""
    clean_fmt = fmt.strip().lower().lstrip(".")
    if clean_fmt not in {"pdf", "docx", "pptx"}:
        raise ValueError(f"Unsupported format {fmt!r}. Use pdf, docx, or pptx.")
    payload: dict[str, Any] = {
        "format": clean_fmt,
        "topic": topic.strip(),
        "use_llm": True,
    }
    if doc_id and doc_id.strip():
        payload["doc_id"] = doc_id.strip()

    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{rag_base_url.rstrip('/')}/api/rag/generate", json=payload)
        resp.raise_for_status()
        data = resp.json()
    filename = data.get("filename", "")
    return {
        "ok": True,
        "filename": filename,
        "format": clean_fmt,
        "download_url": f"/api/rag/files/{filename}",
        "preview": data.get("preview", ""),
        "mode": data.get("mode", ""),
    }


def _resolve_workspace_path(rel_path: str, workspace_dir: Path | None = None) -> Path:
    base = (workspace_dir or WORKSPACE_DIR).resolve()
    raw = rel_path.strip()
    if not raw:
        raise ValueError("Path cannot be empty.")
    if Path(raw).is_absolute():
        raise ValueError("Absolute paths are not allowed inside workspace.")
    if ".." in Path(raw).parts:
        raise ValueError("Path traversal ('..') outside workspace is blocked.")
    candidate = (base / raw).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ValueError("Path traversal outside workspace directory is blocked.") from exc
    return candidate


def move_workspace_file(
    source_name: str,
    dest_folder: str,
    workspace_dir: Path | None = None,
) -> dict[str, Any]:
    """Move a file strictly inside PROJECT_NOVA/workspace/ after approval."""
    base = (workspace_dir or WORKSPACE_DIR).resolve()
    base.mkdir(parents=True, exist_ok=True)
    src = _resolve_workspace_path(source_name, workspace_dir=base)
    dst_dir = _resolve_workspace_path(dest_folder, workspace_dir=base)
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"Source file not found in workspace: {source_name}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = (dst_dir / src.name).resolve()
    dst.relative_to(base)
    shutil.move(str(src), str(dst))
    return {
        "ok": True,
        "source": str(src),
        "destination": str(dst),
    }


def execute_system_action(
    action_type: str,
    payload: dict[str, Any],
    db: NovaDB,
    notes_dir: Path | None = None,
    workspace_dir: Path | None = None,
    rag_base_url: str = RAG_BASE_URL,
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
    if action_type == "generate_document":
        return generate_document(
            fmt=str(payload.get("format", "")),
            topic=str(payload.get("topic", "")),
            doc_id=str(payload.get("doc_id", "")),
            rag_base_url=rag_base_url,
        )
    if action_type == "move_workspace_file":
        return move_workspace_file(
            source_name=str(payload.get("source_name", "")),
            dest_folder=str(payload.get("dest_folder", "")),
            workspace_dir=workspace_dir,
        )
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
    rag_base_url: str = RAG_BASE_URL,
    current_conversation_id: str | None = None,
) -> dict[str, Any]:
    """Execute a safe read-only / memory / RAG lookup tool."""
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
    if name == "search_chat_history":
        return search_chat_history(
            db,
            query=str(args.get("query", "")),
            limit=int(args.get("limit", 5)),
            current_conversation_id=current_conversation_id,
        )
    if name == "search_my_documents":
        return search_my_documents(
            query=str(args.get("query", "")),
            top_k=int(args.get("top_k", 5)),
            rag_base_url=rag_base_url,
        )
    if name == "list_my_documents":
        return list_my_documents(rag_base_url=rag_base_url)
    if name == "summarize_document":
        return summarize_document(
            doc_id=str(args.get("doc_id", "")),
            rag_base_url=rag_base_url,
        )
    raise ValueError(f"Unknown safe tool: {name}")


def tool_display_label(name: str) -> str:
    """Short UI badge label for a tool used during a response."""
    return {
        "web_search": "Web Search",
        "get_current_datetime": "Checked Date/Time",
        "get_memories": "Read Memory",
        "save_memory": "Saved Memory",
        "search_chat_history": "Searched Chat History",
        "search_my_documents": "Searched Local Docs",
        "list_my_documents": "Listed Local Docs",
        "summarize_document": "Summarized Document",
        "create_local_note": "Note Request",
        "open_url": "Open URL Request",
        "open_app": "Open App Request",
        "generate_document": "Generate File Request",
        "move_workspace_file": "Move File Request",
    }.get(name, name)
