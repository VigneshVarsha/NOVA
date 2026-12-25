from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from runtime.db import NovaDB
from runtime.db.nova_db import ROOT_DIR
from runtime.web.agent_engine import FALLBACK_MODEL, PRIMARY_MODEL, NovaAgentEngine
from runtime.web.custom_nova_engine import NovaCustomChatEngine
from runtime.web.gguf_engine import NovaGGUFEngine
from runtime.web.inference import NovaInference
from runtime.web.ollama_engine import NovaOllamaEngine
from runtime.web.tools import RAG_BASE_URL, execute_system_action
from runtime.web.voice_stt import transcribe_wav_bytes

load_dotenv()

MODEL_LABEL = "NOVA-Micro INT8 • Experimental ONNX"
AGENT_LABEL = "NOVA Cloud • Gemini"
OLLAMA_LABEL = "NOVA Local • Ollama"
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


class ConversationRequest(BaseModel):
    title: str = "New Chat"


class ChatRequest(BaseModel):
    content: str = Field(min_length=1)
    mode: Literal["nova-standalone", "nova-custom", "nova-ollama", "nova-agent", "nova-micro"] = "nova-standalone"
    ollama_model: str | None = None
    max_new_tokens: int = Field(default=80, ge=0, le=512)
    temperature: float = Field(default=0.8, ge=0, le=5)
    top_k: int = Field(default=40, ge=0, le=4096)


class ActionDecisionRequest(BaseModel):
    decision: str


class MemoryRequest(BaseModel):
    key: str = Field(min_length=1)
    value: str


def _check_rag_health(rag_base_url: str) -> tuple[bool, int]:
    try:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(f"{rag_base_url.rstrip('/')}/api/rag/health")
            resp.raise_for_status()
            data = resp.json()
            return True, int(data.get("doc_count", 0))
    except Exception:
        return False, 0


def create_app(
    db_path: str | Path | None = None,
    inference: Any | None = None,
    agent_engine: Any | None = None,
    ollama_engine: Any | None = None,
    gguf_engine: Any | None = None,
    notes_dir: str | Path | None = None,
    workspace_dir: str | Path | None = None,
    rag_base_url: str = RAG_BASE_URL,
) -> FastAPI:
    database = NovaDB(db_path or ROOT_DIR / "runtime" / "db" / "nova.db")
    resolved_notes_dir = Path(notes_dir) if notes_dir is not None else None
    resolved_workspace_dir = Path(workspace_dir) if workspace_dir is not None else None

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if application.state.inference is None:
            application.state.inference = NovaInference()
        if application.state.agent_engine is None:
            application.state.agent_engine = NovaAgentEngine()
        if application.state.ollama_engine is None:
            application.state.ollama_engine = NovaOllamaEngine(rag_base_url=rag_base_url)
        if application.state.gguf_engine is None:
            application.state.gguf_engine = NovaGGUFEngine(rag_base_url=rag_base_url)
        yield

    application = FastAPI(title="NOVA PC 2.0", lifespan=lifespan)
    application.state.db = database
    application.state.inference = inference
    application.state.agent_engine = agent_engine
    application.state.ollama_engine = ollama_engine or NovaOllamaEngine(rag_base_url=rag_base_url)
    application.state.gguf_engine = gguf_engine or NovaGGUFEngine(rag_base_url=rag_base_url)
    application.state.custom_engine = NovaCustomChatEngine()
    application.state.notes_dir = resolved_notes_dir
    application.state.workspace_dir = resolved_workspace_dir
    application.state.rag_base_url = rag_base_url.rstrip("/")

    @application.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_INDEX)

    @application.get("/api/health")
    def health() -> dict:
        engine = application.state.inference
        oll = application.state.ollama_engine
        gguf = application.state.gguf_engine
        custom = application.state.custom_engine
        vocab_size = engine.vocab_size if engine is not None else 4096
        ollama_models = oll.list_models() if oll is not None else []
        rag_connected, rag_doc_count = _check_rag_health(application.state.rag_base_url)
        return {
            "model_name": (
                f"{engine.model_name} • Local ONNX"
                if engine is not None and hasattr(engine, "model_name")
                else MODEL_LABEL
            ),
            "standalone_available": bool(gguf is not None and gguf.is_available()),
            "standalone_model": gguf.model_label() if gguf is not None else None,
            "custom_available": bool(custom is not None and custom.is_available()),
            "custom_model": custom.model_label() if custom is not None else None,
            "ollama_label": OLLAMA_LABEL,
            "ollama_connected": bool(ollama_models),
            "ollama_models": ollama_models,
            "rag_connected": rag_connected,
            "rag_doc_count": rag_doc_count,
            "agent_name": AGENT_LABEL,
            "agent_primary_model": PRIMARY_MODEL,
            "agent_fallback_model": FALLBACK_MODEL,
            "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
            "tavily_configured": bool(os.getenv("TAVILY_API_KEY", "").strip()),
            "vocab_size": vocab_size,
            "db_path": str(database.db_path.resolve()),
            "status": "ok",
        }

    @application.get("/api/ollama/models")
    def ollama_models() -> dict:
        oll = application.state.ollama_engine
        models = oll.list_models() if oll is not None else []
        return {
            "connected": bool(models),
            "models": models,
            "default_model": models[0] if models else None,
        }

    @application.get("/api/voice/status")
    def voice_status() -> dict:
        return {"wispr_configured": bool(os.getenv("WISPR_FLOW_API_KEY", "").strip())}

    @application.post("/api/voice/transcribe")
    async def voice_transcribe(file: UploadFile = File(...)) -> dict:
        wav_bytes = await file.read()
        result = transcribe_wav_bytes(wav_bytes)
        if not result["ok"]:
            raise HTTPException(status_code=503, detail=result["error"])
        return result

    @application.get("/api/rag/documents")
    def rag_documents() -> list[dict]:
        try:
            with httpx.Client(timeout=4.0) as client:
                resp = client.get(f"{application.state.rag_base_url}/api/rag/documents")
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"RAG Agent unavailable: {exc}") from exc

    @application.delete("/api/rag/documents/{doc_id}")
    def rag_delete_document(doc_id: str) -> dict:
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.delete(
                    f"{application.state.rag_base_url}/api/rag/documents/{doc_id}"
                )
                if resp.status_code == 404:
                    raise HTTPException(status_code=404, detail="Document not found")
                resp.raise_for_status()
                return resp.json()
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"RAG delete failed: {exc}") from exc

    @application.post("/api/rag/upload", status_code=201)
    async def rag_upload(file: UploadFile = File(...)) -> dict:
        raw = await file.read()
        filename = file.filename or "upload.txt"
        content_type = file.content_type or "application/octet-stream"
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(
                    f"{application.state.rag_base_url}/api/rag/ingest",
                    files={"file": (filename, raw, content_type)},
                )
                if resp.status_code >= 400:
                    detail = resp.text
                    try:
                        detail = resp.json().get("detail", detail)
                    except Exception:
                        pass
                    raise HTTPException(status_code=resp.status_code, detail=detail)
                return resp.json()
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"RAG upload failed: {exc}") from exc

    @application.get("/api/rag/files/{filename}")
    def rag_download(filename: str) -> Response:
        safe = Path(filename).name
        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.get(f"{application.state.rag_base_url}/api/rag/files/{safe}")
                if resp.status_code == 404:
                    raise HTTPException(status_code=404, detail="File not found")
                resp.raise_for_status()
                return Response(
                    content=resp.content,
                    media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="{safe}"'},
                )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"RAG download failed: {exc}") from exc

    @application.post("/api/rag/summarize/{doc_id}")
    def rag_summarize(doc_id: str) -> dict:
        try:
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(
                    f"{application.state.rag_base_url}/api/rag/summarize/{doc_id}"
                )
                resp.raise_for_status()
                return resp.json()
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"RAG summarize failed: {exc}") from exc

    @application.get("/api/conversations")
    def list_conversations() -> list[dict]:
        return database.list_conversations()

    @application.post("/api/conversations", status_code=201)
    def create_conversation(request: ConversationRequest) -> dict:
        return database.create_conversation(
            str(uuid.uuid4()), request.title.strip() or "New Chat", OLLAMA_LABEL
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
        elif request.mode == "nova-custom":
            custom = application.state.custom_engine
            if custom is None or not custom.is_available():
                raise HTTPException(status_code=503, detail="Custom NOVA-Mini SFT checkpoint not available")
            c_res = custom.generate_reply(
                content,
                max_new_tokens=max(request.max_new_tokens, 160),
                temperature=0.55,
                top_k=32,
            )
            reply = c_res["reply"]
            used_model = c_res["model"]
        elif request.mode == "nova-standalone":
            gguf = application.state.gguf_engine
            if gguf is None:
                raise HTTPException(status_code=503, detail="Standalone GGUF engine is not available")
            try:
                gguf_result = gguf.run(database, conv_id)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            reply = gguf_result["reply"]
            tools_used = list(gguf_result.get("tools_used") or [])
            action = gguf_result.get("pending_action")
            used_model = gguf_result.get("model", "gguf-standalone")
        elif request.mode == "nova-ollama":
            oll = application.state.ollama_engine
            if oll is None:
                raise HTTPException(status_code=503, detail="Ollama engine is not available")
            try:
                oll_result = oll.run(database, conv_id, model=request.ollama_model)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            reply = oll_result["reply"]
            tools_used = list(oll_result.get("tools_used") or [])
            action = oll_result.get("pending_action")
            used_model = oll_result.get("model", "ollama")
        elif request.mode == "nova-agent":
            agent = application.state.agent_engine
            if agent is None:
                raise HTTPException(status_code=503, detail="NOVA Cloud Agent is not available")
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
                raise HTTPException(status_code=503, detail="Local ONNX inference is not available")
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
            (item for item in database.get_action_logs() if item["id"] == action_id),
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
                workspace_dir=application.state.workspace_dir,
                rag_base_url=application.state.rag_base_url,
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
