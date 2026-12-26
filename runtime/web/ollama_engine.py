from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import httpx

from runtime.db import NovaDB
from runtime.web.tools import (
    RAG_BASE_URL,
    SAFE_TOOLS,
    SYSTEM_ACTION_TOOLS,
    execute_safe_tool,
    tool_display_label,
)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
PREFERRED_MODELS = ("qwen3.5:4b", "qwen3.5:2b", "qwen2.5:latest", "qwen2.5", "llama3.2:3b")


def build_ollama_tool_schemas() -> list[dict[str, Any]]:
    """OpenAI/Ollama JSON tool schemas covering read-only + approval-gated tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": "get_current_datetime",
                "description": "Get the user's current local date, time, and day of the week.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_memories",
                "description": "Read saved facts and user preferences from local NOVA memory.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "save_memory",
                "description": (
                    "Save a personal fact or preference about the USER into local NOVA memory, for recall in "
                    "future chats. Only call this when the user explicitly asks you to remember something about "
                    "them (e.g. 'remember that I prefer dark roast coffee'). Never call this for storing a value "
                    "in a programming variable, a calculation result, or anything related to writing code."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "key": {"type": "string", "description": "Short unique memory key"},
                        "value": {"type": "string", "description": "Fact or preference to remember"},
                    },
                    "required": ["key", "value"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_chat_history",
                "description": (
                    "Search older messages from this chat and messages saved in previous chats. "
                    "Use when the user asks what was discussed, decided, or mentioned earlier."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Distinctive terms from the earlier topic"},
                        "limit": {"type": "integer", "description": "Maximum results to return (default 5)"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the live web using Tavily (if configured).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Web search query"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_my_documents",
                "description": "Search the user's indexed local PDF/DOCX/PPTX/TXT documents via the RAG Agent.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "top_k": {"type": "integer", "description": "Number of passages to retrieve (default 5)"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_my_documents",
                "description": "List all documents indexed in the user's local RAG Agent.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "summarize_document",
                "description": "Generate a full-document summary of an indexed document by doc_id.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "doc_id": {"type": "string", "description": "Document ID from list_my_documents"},
                    },
                    "required": ["doc_id"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "create_local_note",
                "description": (
                    "Propose creating a .txt or .md NOTE FILE on disk in PROJECT_NOVA/notes/. Requires user "
                    "approval. Only call this when the user explicitly asks to save, create, or write a NOTE or "
                    "FILE (e.g. 'create a note called todo.md', 'save this as a file'). Never call this for "
                    "storing a value in a programming variable, writing/explaining code, doing math, or any "
                    "request that does not ask you to touch the filesystem."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filename": {"type": "string", "description": "Note filename like todo.md"},
                        "content": {"type": "string", "description": "Note text content"},
                    },
                    "required": ["filename", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "open_url",
                "description": "Propose opening an http/https URL in the browser. Requires user approval.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "Full http/https URL"},
                    },
                    "required": ["url"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "open_app",
                "description": "Propose opening an allowlisted Windows app (notepad, calc, explorer, mspaint, code). Requires user approval.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "app_name": {"type": "string", "description": "notepad, calc, explorer, mspaint, or code"},
                    },
                    "required": ["app_name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "generate_document",
                "description": (
                    "Propose generating a downloadable .pdf, .docx, or .pptx FILE via the RAG Agent. Requires "
                    "user approval. Only call this when the user explicitly asks for a document/report/slides "
                    "to download. Never call this for writing or explaining code, or answering a question in chat."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "format": {"type": "string", "description": "pdf, docx, or pptx"},
                        "topic": {"type": "string", "description": "Document title or topic"},
                        "doc_id": {"type": "string", "description": "Optional source doc_id"},
                    },
                    "required": ["format", "topic"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "move_workspace_file",
                "description": "Propose moving a file strictly inside PROJECT_NOVA/workspace/. Requires user approval.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "source_name": {"type": "string", "description": "Relative filename inside workspace/"},
                        "dest_folder": {"type": "string", "description": "Relative destination folder inside workspace/"},
                    },
                    "required": ["source_name", "dest_folder"],
                },
            },
        },
    ]


def _describe_action_request(name: str, args: dict[str, Any]) -> str:
    if name == "create_local_note":
        return f"I'd like to create a local note **`{args.get('filename', '')}`**. Please click **Approve** or **Deny** below."
    if name == "open_url":
        return f"I'd like to open **{args.get('url', '')}** in your browser. Please click **Approve** or **Deny** below."
    if name == "open_app":
        return f"I'd like to launch **`{args.get('app_name', '')}`**. Please click **Approve** or **Deny** below."
    if name == "generate_document":
        return (
            f"I'd like to generate a **.{str(args.get('format', '')).lstrip('.')}** file about "
            f"**{args.get('topic', '')}**. Please click **Approve** or **Deny** below."
        )
    if name == "move_workspace_file":
        return (
            f"I'd like to move **`{args.get('source_name', '')}`** into "
            f"**`workspace/{args.get('dest_folder', '')}`**. Please click **Approve** or **Deny** below."
        )
    return "I need your permission to run this local action. Please click **Approve** or **Deny** below."


class NovaOllamaEngine:
    """100% local Ollama agent engine with multi-turn native tool-calling loop."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        rag_base_url: str = RAG_BASE_URL,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.rag_base_url = rag_base_url.rstrip("/")
        self.timeout = timeout

    def list_models(self) -> list[str]:
        try:
            with httpx.Client(timeout=3.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                raw = resp.json().get("models", [])
                names = [str(m.get("name", "")).strip() for m in raw if m.get("name")]
        except Exception:
            return []

        ordered: list[str] = []
        for pref in PREFERRED_MODELS:
            for n in names:
                if (n == pref or n.startswith(pref)) and n not in ordered:
                    ordered.append(n)
        for n in names:
            if n not in ordered:
                ordered.append(n)
        return ordered

    def pick_model(self, requested: str | None = None) -> str | None:
        if requested and requested.strip():
            return requested.strip()
        models = self.list_models()
        return models[0] if models else None

    def _build_system_prompt(self, db: NovaDB) -> str:
        memories = db.get_memories()
        mem_lines = (
            "\n".join(f"- {m['key']}: {m['value']}" for m in memories[:30])
            if memories
            else "- (no saved memories yet)"
        )
        now_str = datetime.now().strftime("%A, %Y-%m-%d %H:%M")
        return (
            "You are NOVA, a personal local-first AI assistant created and built by Devarakonda Vignesh Varsha. "
            "If anyone asks who built or created you, always credit Devarakonda Vignesh Varsha—never say you were created by Google, xAI, or Alibaba.\n"
            f"Current local date/time: {now_str}\n"
            "Rules:\n"
            "- Be helpful, direct, and honest. Never write fictional stories unless the user explicitly asks.\n"
            "- Use clean Markdown when helpful (bold, bullets, code blocks, links).\n"
            "- The most recent 20 turns in this chat are already included. When asked about older turns "
            "or other conversations, use search_chat_history before answering; never invent remembered details.\n"
            "- Use read-only tools automatically when needed (search_my_documents, list_my_documents, "
            "summarize_document, search_chat_history, get_current_datetime, get_memories, save_memory, web_search).\n"
            "- For system/write actions (create_local_note, open_url, open_app, generate_document, "
            "move_workspace_file), call the tool to request approval and NEVER claim it already ran.\n"
            "- System-action tools touch the real filesystem, browser, or an app, so only call one when the "
            "user explicitly asks for that — e.g. 'save this as a note', 'create a file called X', 'open "
            "github.com'. A request about ordinary coding, math, or explanation — even one that uses the word "
            "'save' or 'store' (e.g. 'save the sum in a third variable', 'store this in a list') — is NOT a "
            "system action. In that case just answer in chat with no tool call at all.\n\n"
            f"Saved local memories:\n{mem_lines}"
        )

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            return resp.json()

    def run(
        self,
        db: NovaDB,
        conversation_id: str,
        model: str | None = None,
        max_tool_rounds: int = 4,
    ) -> dict[str, Any]:
        chosen = self.pick_model(model)
        if not chosen:
            raise RuntimeError(
                f"Ollama is not reachable at {self.base_url} or has no local models installed."
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt(db)}
        ]
        for msg in db.get_messages(conversation_id)[-20:]:
            role = "assistant" if msg["role"] == "assistant" else "user"
            messages.append({"role": role, "content": msg["content"]})

        tools = build_ollama_tool_schemas()
        tools_used: list[str] = []
        reply_text = ""

        for _ in range(max_tool_rounds):
            payload = {
                "model": chosen,
                "messages": messages,
                "tools": tools,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.4, "num_ctx": 3072},
            }
            data = self._post_chat(payload)
            assistant_msg = data.get("message", {}) if isinstance(data, dict) else {}
            tool_calls = assistant_msg.get("tool_calls") or []

            if not tool_calls:
                reply_text = str(assistant_msg.get("content", "")).strip()
                break

            messages.append(assistant_msg)
            for tc in tool_calls:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                name = str(fn.get("name", ""))
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args)
                    except Exception:
                        args = {}
                elif isinstance(raw_args, dict):
                    args = raw_args
                else:
                    args = {}

                if name in SYSTEM_ACTION_TOOLS:
                    pending = db.log_action(name, args, conversation_id=conversation_id)
                    label = tool_display_label(name)
                    if label not in tools_used:
                        tools_used.append(label)
                    return {
                        "reply": _describe_action_request(name, args),
                        "tools_used": tools_used,
                        "pending_action": pending,
                        "model": chosen,
                    }

                if name in SAFE_TOOLS:
                    result = execute_safe_tool(
                        name,
                        args,
                        db,
                        rag_base_url=self.rag_base_url,
                        current_conversation_id=conversation_id,
                    )
                    label = tool_display_label(name)
                    if label not in tools_used:
                        tools_used.append(label)
                else:
                    result = {"ok": False, "error": f"Unknown tool: {name}"}

                messages.append(
                    {
                        "role": "tool",
                        "tool_name": name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        if not reply_text:
            reply_text = "I completed the tool checks, but didn't produce a final answer. Please try again."

        return {
            "reply": reply_text,
            "tools_used": tools_used,
            "pending_action": None,
            "model": chosen,
        }

    def run_stream(
        self,
        db: NovaDB,
        conversation_id: str,
        model: str | None = None,
        max_tool_rounds: int = 4,
    ):
        """Same tool-calling behavior as run(), but yields incremental events so the
        caller can forward tokens to the client as they're generated (SSE).

        Yields dicts of one of these shapes:
          {"type": "token",  "content": str}
          {"type": "tool",   "label": str}
          {"type": "done",   "reply": str, "tools_used": [...], "pending_action": dict | None, "model": str}
          {"type": "error",  "message": str}

        Tool-call resolution still happens one full round at a time (Ollama only
        emits a complete tool_calls object, never partial JSON for it), so only the
        model's visible answer text streams token-by-token; tool rounds resolve as
        a single step each, same as run().
        """
        try:
            chosen = self.pick_model(model)
        except Exception as exc:
            yield {"type": "error", "message": str(exc)}
            return
        if not chosen:
            yield {
                "type": "error",
                "message": f"Ollama is not reachable at {self.base_url} or has no local models installed.",
            }
            return

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt(db)}
        ]
        for msg in db.get_messages(conversation_id)[-20:]:
            role = "assistant" if msg["role"] == "assistant" else "user"
            messages.append({"role": role, "content": msg["content"]})

        tools = build_ollama_tool_schemas()
        tools_used: list[str] = []

        for round_index in range(max_tool_rounds):
            is_last_round = round_index == max_tool_rounds - 1
            payload = {
                "model": chosen,
                "messages": messages,
                # Force a plain-text answer on the final allotted round so the model
                # can't keep requesting tools forever and leave nothing to show.
                "tools": [] if is_last_round else tools,
                "stream": True,
                "think": False,
                "options": {"temperature": 0.4, "num_ctx": 3072},
            }

            assistant_content = ""
            tool_calls: list[dict[str, Any]] = []
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                        resp.raise_for_status()
                        for line in resp.iter_lines():
                            if not line:
                                continue
                            chunk = json.loads(line)
                            msg_piece = chunk.get("message", {}) or {}
                            piece_text = str(msg_piece.get("content", "") or "")
                            if piece_text:
                                assistant_content += piece_text
                                yield {"type": "token", "content": piece_text}
                            if msg_piece.get("tool_calls"):
                                tool_calls = msg_piece["tool_calls"]
                            if chunk.get("done"):
                                break
            except Exception as exc:
                yield {"type": "error", "message": f"Ollama request failed: {exc}"}
                return

            if not tool_calls:
                reply_text = assistant_content.strip() or (
                    "I completed the tool checks, but didn't produce a final answer. Please try again."
                )
                yield {
                    "type": "done",
                    "reply": reply_text,
                    "tools_used": tools_used,
                    "pending_action": None,
                    "model": chosen,
                }
                return

            messages.append({"role": "assistant", "content": assistant_content, "tool_calls": tool_calls})
            for tc in tool_calls:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                name = str(fn.get("name", ""))
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args)
                    except Exception:
                        args = {}
                elif isinstance(raw_args, dict):
                    args = raw_args
                else:
                    args = {}

                if name in SYSTEM_ACTION_TOOLS:
                    pending = db.log_action(name, args, conversation_id=conversation_id)
                    label = tool_display_label(name)
                    if label not in tools_used:
                        tools_used.append(label)
                    yield {"type": "tool", "label": label}
                    yield {
                        "type": "done",
                        "reply": _describe_action_request(name, args),
                        "tools_used": tools_used,
                        "pending_action": pending,
                        "model": chosen,
                    }
                    return

                if name in SAFE_TOOLS:
                    result = execute_safe_tool(
                        name,
                        args,
                        db,
                        rag_base_url=self.rag_base_url,
                        current_conversation_id=conversation_id,
                    )
                    label = tool_display_label(name)
                    if label not in tools_used:
                        tools_used.append(label)
                    yield {"type": "tool", "label": label}
                else:
                    result = {"ok": False, "error": f"Unknown tool: {name}"}

                messages.append(
                    {
                        "role": "tool",
                        "tool_name": name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        yield {
            "type": "done",
            "reply": "I completed the tool checks, but didn't produce a final answer. Please try again.",
            "tools_used": tools_used,
            "pending_action": None,
            "model": chosen,
        }
