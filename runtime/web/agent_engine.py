from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from runtime.db import NovaDB
from runtime.web.tools import (
    SAFE_TOOLS,
    SYSTEM_ACTION_TOOLS,
    execute_safe_tool,
    tool_display_label,
)

load_dotenv()

PRIMARY_MODEL = "gemini-3.8-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"


def _build_tool_declarations() -> list[types.FunctionDeclaration]:
    return [
        types.FunctionDeclaration(
            name="web_search",
            description="Search the live web for current facts, news, documentation, or answers.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(type=types.Type.STRING, description="Search query"),
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="get_current_datetime",
            description="Get the user's current local date, time, and day of the week.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        types.FunctionDeclaration(
            name="get_memories",
            description="Read saved user facts and preferences from local NOVA memory.",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        types.FunctionDeclaration(
            name="save_memory",
            description="Save a helpful user preference or fact into local NOVA memory.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "key": types.Schema(type=types.Type.STRING, description="Short identifier key"),
                    "value": types.Schema(type=types.Type.STRING, description="Fact or preference to remember"),
                },
                required=["key", "value"],
            ),
        ),
        types.FunctionDeclaration(
            name="create_local_note",
            description=(
                "Propose creating a local .txt or .md note inside PROJECT_NOVA/notes/. "
                "Requires explicit user approval before writing."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "filename": types.Schema(type=types.Type.STRING, description="Filename like todo.md or idea.txt"),
                    "content": types.Schema(type=types.Type.STRING, description="Full text content of the note"),
                },
                required=["filename", "content"],
            ),
        ),
        types.FunctionDeclaration(
            name="open_url",
            description=(
                "Propose opening an http/https URL in the user's default web browser. "
                "Requires explicit user approval before opening."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "url": types.Schema(type=types.Type.STRING, description="Full http/https URL"),
                },
                required=["url"],
            ),
        ),
        types.FunctionDeclaration(
            name="open_app",
            description=(
                "Propose opening an allowlisted Windows app (notepad, calc, or explorer). "
                "Requires explicit user approval before launching."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "app_name": types.Schema(
                        type=types.Type.STRING,
                        description="Allowlisted app name: notepad, calc, or explorer",
                    ),
                },
                required=["app_name"],
            ),
        ),
    ]


def _describe_action_request(name: str, args: dict[str, Any]) -> str:
    if name == "create_local_note":
        return f"I'd like to create a local note **`{args.get('filename', '')}`**. Please click **Approve** or **Deny** below."
    if name == "open_url":
        return f"I'd like to open **{args.get('url', '')}** in your browser. Please click **Approve** or **Deny** below."
    if name == "open_app":
        return f"I'd like to open **`{args.get('app_name', '')}`**. Please click **Approve** or **Deny** below."
    return "I need your permission to run this local action. Please click **Approve** or **Deny** below."


class NovaAgentEngine:
    """Gemini-powered NOVA Agent with manual tool loop and approval gating."""

    def __init__(
        self,
        api_key: str | None = None,
        client: Any | None = None,
        primary_model: str = PRIMARY_MODEL,
        fallback_model: str = FALLBACK_MODEL,
    ) -> None:
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self._explicit_key = api_key
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        key = (self._explicit_key or os.getenv("GEMINI_API_KEY", "")).strip()
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not configured in .env")
        self._client = genai.Client(api_key=key)
        return self._client

    def _build_system_prompt(self, db: NovaDB) -> str:
        memories = db.get_memories()
        mem_lines = (
            "\n".join(f"- {m['key']}: {m['value']}" for m in memories[:30])
            if memories
            else "- (no saved memories yet)"
        )
        return (
            "You are NOVA, a personal local-first AI assistant created and built by Devarakonda Vignesh Varsha. "
            "If anyone asks who built or created you, always credit Devarakonda Vignesh Varsha—never say you were created by Google, xAI, or Alibaba.\n"
            "Use clean Markdown when helpful (bold, bullet lists, code blocks, clickable links).\n"
            "You have read-only tools (web_search, get_current_datetime, get_memories, save_memory) "
            "and system action tools (create_local_note, open_url, open_app) which always require user approval.\n"
            "Never claim a system action has already happened—propose it and ask the user to Approve or Deny.\n\n"
            f"Current local memories:\n{mem_lines}"
        )

    def _generate_with_fallback(
        self,
        client: Any,
        contents: list[Any],
        config: types.GenerateContentConfig,
    ) -> tuple[Any, str]:
        last_error: Exception | None = None
        for model_name in (self.primary_model, self.fallback_model):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                return response, model_name
            except Exception as exc:
                last_error = exc
        raise RuntimeError(f"Gemini API request failed: {last_error}") from last_error

    def _extract_function_calls(self, response: Any) -> list[Any]:
        direct = getattr(response, "function_calls", None)
        if direct:
            return list(direct)
        calls: list[Any] = []
        for cand in getattr(response, "candidates", None) or []:
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", None) or []:
                fc = getattr(part, "function_call", None)
                if fc is not None:
                    calls.append(fc)
        return calls

    def run(
        self,
        db: NovaDB,
        conversation_id: str,
        max_tool_rounds: int = 4,
    ) -> dict[str, Any]:
        client = self._get_client()
        system_prompt = self._build_system_prompt(db)
        history = db.get_messages(conversation_id)[-20:]

        contents: list[Any] = []
        for msg in history:
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=msg["content"])],
                )
            )

        tools = [types.Tool(function_declarations=_build_tool_declarations())]
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=tools,
            temperature=0.6,
            # Disable automatic function execution so system actions can NEVER run unapproved.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

        tools_used: list[str] = []
        pending_action: dict[str, Any] | None = None
        used_model = self.primary_model
        reply_text = ""

        for _ in range(max_tool_rounds):
            response, used_model = self._generate_with_fallback(client, contents, config)
            calls = self._extract_function_calls(response)
            if not calls:
                reply_text = (getattr(response, "text", None) or "").strip()
                break

            # Preserve model turn (including function call parts)
            cand_content = None
            candidates = getattr(response, "candidates", None) or []
            if candidates:
                cand_content = getattr(candidates[0], "content", None)
            if cand_content is not None:
                contents.append(cand_content)

            safe_responses: list[types.Part] = []
            for fc in calls:
                name = str(getattr(fc, "name", ""))
                raw_args = getattr(fc, "args", None) or {}
                args = dict(raw_args) if not isinstance(raw_args, dict) else raw_args

                if name in SYSTEM_ACTION_TOOLS:
                    # NEVER execute automatically — log pending approval request.
                    pending_action = db.log_action(
                        name,
                        args,
                        conversation_id=conversation_id,
                    )
                    label = tool_display_label(name)
                    if label not in tools_used:
                        tools_used.append(label)
                    reply_text = _describe_action_request(name, args)
                    return {
                        "reply": reply_text,
                        "tools_used": tools_used,
                        "pending_action": pending_action,
                        "model": used_model,
                    }

                if name in SAFE_TOOLS:
                    result = execute_safe_tool(name, args, db)
                    label = tool_display_label(name)
                    if label not in tools_used:
                        tools_used.append(label)
                    safe_responses.append(
                        types.Part.from_function_response(
                            name=name,
                            response=result,
                        )
                    )
                else:
                    safe_responses.append(
                        types.Part.from_function_response(
                            name=name,
                            response={"ok": False, "error": f"Unknown tool: {name}"},
                        )
                    )

            contents.append(types.Content(role="user", parts=safe_responses))

        if not reply_text:
            reply_text = "I completed the tool checks, but didn't produce a final message. Please try again."

        return {
            "reply": reply_text,
            "tools_used": tools_used,
            "pending_action": pending_action,
            "model": used_model,
        }
