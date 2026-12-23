from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from runtime.db import NovaDB
from runtime.db.nova_db import ROOT_DIR
from runtime.web.agent_engine import FALLBACK_MODEL, PRIMARY_MODEL, NovaAgentEngine
from runtime.web.inference import NovaInference
from runtime.web.tools import execute_system_action

load_dotenv()

MODEL_LABEL = "NOVA-Micro INT8 • Local ONNX"
AGENT_LABEL = "NOVA Agent • Gemini API"
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class ConversationRequest(BaseModel):
    title: str = "New Chat"


class ChatRequest(BaseModel):
    content: str = Field(min_length=1)
    mode: Literal["nova-agent", "nova-micro"] = "nova-micro"
    max_new_tokens: int = Field(default=80, ge=0, le=512)
    temperature: float = Field(default=0.8, ge=0, le=5)
    top_k: int = Field(default=40, ge=0, le=4096)


class ActionDecisionRequest(BaseModel):
    decision: str


class MemoryRequest(BaseModel):
    key: str = Field(min_length=1)
    value: str


def create_app(
    db_path: str | Path | None = None,
    inference: Any | None = None,
    agent_engine: Any | None = None,
    notes_dir: str | Path | None = None,
) -> FastAPI:
    database = NovaDB(db_path or ROOT_DIR / "runtime" / "db" / "nova.db")
    resolved_notes_dir = Path(notes_dir) if notes_dir is not None else None

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if application.state.inference is None:
            application.state.inference = NovaInference()
        if application.state.agent_engine is None:
            application.state.agent_engine = NovaAgentEngine()
        yield

    application = FastAPI(title="NOVA Local Agent", lifespan=lifespan)
    application.state.db = database
    application.state.inference = inference
    application.state.agent_engine = agent_engine
    application.state.notes_dir = resolved_notes_dir

    @application.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_INDEX)

    @application.get("/api/health")
    def health() -> dict:
        engine = application.state.inference
        vocab_size = engine.vocab_size if engine is not None else 4096
        gemini_ok = bool(os.getenv("GEMINI_API_KEY", "").strip())
        tavily_ok = bool(os.getenv("TAVILY_API_KEY", "").strip())
        return {
            "model_name": (
                f"{engine.model_name} • Local ONNX"
                if engine is not None and hasattr(engine, "model_name")
                else MODEL_LABEL
            ),
            "agent_name": AGENT_LABEL,
            "agent_primary_model": PRIMARY_MODEL,
            "agent_fallback_model": FALLBACK_MODEL,
            "gemini_configured": gemini_ok,
            "tavily_configured": tavily_ok,
            "vocab_size": vocab_size,
            "db_path": str(database.db_path.resolve()),
            "status": "ok",
        }

    @application.get("/api/conversations")
    def list_conversations() -> list[dict]:
        return database.list_conversations()

    @application.post("/api/conversations", status_code=201)
    def create_conversation(request: ConversationRequest) -> dict:
        return database.create_conversation(
            str(uuid.uuid4()), request.title.strip() or "New Chat", MODEL_LABEL
        )

    @application.delete("/api/conversations/{conv_id}")
    def delete_conversation(conv_id: str) -> dict:
        if not database.delete_conversation(conv_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
        return {"deleted": True}

    @application.get("/api/conversations/{conv_id}/messages")
    def get_messages(conv_id: str) -> list[dict]:
        if not _conversation_exists(database, conv_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
        return database.get_messages(conv_id)

    @application.get("/api/conversations/{conv_id}/actions")
    def get_conversation_actions(conv_id: str) -> list[dict]:
        if not _conversation_exists(database, conv_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
        return database.get_action_logs(conv_id)

    @application.post("/api/conversations/{conv_id}/chat")
    def chat(conv_id: str, request: ChatRequest) -> dict:
        if not _conversation_exists(database, conv_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
        content = request.content.strip()
        if not content:
            raise HTTPException(status_code=422, detail="Message cannot be empty")
        user_message = database.add_message(conv_id, "user", content)
        action = None
        tools_used: list[str] = []
        used_model = request.mode

        if content == "/note" or content.startswith("/note "):
            note = content[len("/note") :].strip()
            if not note:
                raise HTTPException(status_code=422, detail="Use /note <text>")
            action = database.log_action(
                "save_note",
                {"key": f"note_{uuid.uuid4().hex[:12]}", "value": note},
                conversation_id=conv_id,
            )
            reply = "I can save that note to local memory. Please approve or deny below."
        elif request.mode == "nova-agent":
            agent = application.state.agent_engine
            if agent is None:
                raise HTTPException(status_code=503, detail="NOVA Agent is not available")
            try:
                agent_result = agent.run(database, conv_id)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            reply = agent_result["reply"]
            tools_used = list(agent_result.get("tools_used") or [])
            action = agent_result.get("pending_action")
            used_model = agent_result.get("model", PRIMARY_MODEL)
        else:
            history = database.get_messages(conv_id)
            prompt = "\n".join(
                f"{message['role'].capitalize()}: {message['content']}"
                for message in history
            )
            engine = application.state.inference
            if engine is None:
                raise HTTPException(status_code=503, detail="Local inference is not available")
            reply = engine.generate(
                prompt,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
            ).strip()
            if not reply:
                reply = "I couldn't generate a response. Please try again."

        assistant_message = database.add_message(conv_id, "assistant", reply)
        return {
            "user_message": user_message,
            "message": assistant_message,
            "pending_action": action,
            "tools_used": tools_used,
            "mode": request.mode,
            "model": used_model,
        }

    @application.post("/api/actions/{action_id}/decision")
    def decide_action(action_id: int, request: ActionDecisionRequest) -> dict:
        if request.decision not in {"approved", "denied"}:
            raise HTTPException(status_code=422, detail="Decision must be approved or denied")
        action = next(
            (
                item
                for item in database.get_action_logs()
                if item["id"] == action_id
            ),
            None,
        )
        if action is None:
            raise HTTPException(status_code=404, detail="Action not found")
        if action["status"] != "pending":
            raise HTTPException(status_code=409, detail="Action has already been decided")

        if request.decision == "denied":
            database.update_action_status(action_id, "denied")
            return {"action_id": action_id, "status": "denied", "result": None}

        try:
            result = execute_system_action(
                action_type=action["action_type"],
                payload=action["payload"],
                db=database,
                notes_dir=application.state.notes_dir,
            )
        except Exception as exc:
            database.update_action_status(action_id, "failed")
            return {
                "action_id": action_id,
                "status": "failed",
                "error": str(exc),
                "result": None,
            }

        database.update_action_status(action_id, "executed")
        return {"action_id": action_id, "status": "executed", "result": result}

    @application.get("/api/memories")
    def get_memories() -> list[dict]:
        return database.get_memories()

    @application.post("/api/memories", status_code=201)
    def set_memory(request: MemoryRequest) -> dict:
        return database.set_memory(request.key.strip(), request.value)

    return application


def _conversation_exists(database: NovaDB, conversation_id: str) -> bool:
    return database.get_conversation(conversation_id) is not None


app = create_app()
