from __future__ import annotations

import json
import os
import re
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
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

load_dotenv(ROOT_DIR / ".env")
load_dotenv()

MODEL_LABEL = "NOVA-Micro INT8 • Experimental ONNX"
AGENT_LABEL = "NOVA Cloud • Gemini"
GROK_LABEL = "NOVA Cloud • Grok"
OLLAMA_LABEL = "NOVA Local • Ollama"
FUSION_LABEL = "NOVA Fusion • 4B + Gemini + Grok"
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_INDEX = STATIC_DIR / "index.html"

GROK_API_URL = "https://api.x.ai/v1/chat/completions"
NOVA_CREATOR_IDENTITY = (
    "You are NOVA, a personal local-first AI agent created and built by "
    "Devarakonda Vignesh Varsha. Whenever asked who built, made, or created you, "
    "always answer that you were created by Devarakonda Vignesh Varsha. "
    "Never claim to be created by Google, xAI, OpenAI, or Alibaba."
)
GROK_CANDIDATE_MODELS = [
    os.getenv("GROK_MODEL", "").strip() or "grok-3-mini",
    "grok-3",
    "grok-2-latest",
]


def _get_grok_key() -> str:
    return (os.getenv("GROK_API_KEY") or os.getenv("XAI_API_KEY") or "").strip()


class NovaGrokEngine:
    """Lightweight xAI Grok engine using httpx (OpenAI-compatible API, no extra SDK needed)."""

    def __init__(self, api_url: str = GROK_API_URL) -> None:
        self.api_url = api_url

    def is_available(self) -> bool:
        return bool(_get_grok_key())

    def model_label(self) -> str:
        return GROK_CANDIDATE_MODELS[0]

    def _build_messages(self, database: NovaDB, conv_id: str) -> list[dict[str, str]]:
        memories = database.get_memories()
        mem_lines = (
            "\n".join(f"- {m['key']}: {m['value']}" for m in memories[:15])
            if memories
            else "None yet."
        )
        system_prompt = (
            f"{NOVA_CREATOR_IDENTITY}\n"
            "Answer directly and clearly. Format code cleanly in fenced Markdown blocks. "
            "Never write fictional stories unless explicitly asked.\n"
            f"Saved user memories:\n{mem_lines}"
        )
        history = database.get_messages(conv_id)[-16:]
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for m in history:
            role = "user" if m["role"] == "user" else "assistant"
            messages.append({"role": role, "content": m["content"]})
        return messages

    def chat_raw(self, messages: list[dict[str, str]], temperature: float = 0.5) -> tuple[str, str]:
        api_key = _get_grok_key()
        if not api_key:
            raise RuntimeError("GROK_API_KEY / XAI_API_KEY is not configured in .env")

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        last_error: Exception | None = None
        seen: set[str] = set()
        for model_name in GROK_CANDIDATE_MODELS:
            if not model_name or model_name in seen:
                continue
            seen.add(model_name)
            payload = {
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "stream": False,
            }
            try:
                with httpx.Client(timeout=60.0) as client:
                    resp = client.post(self.api_url, headers=headers, json=payload)
                    if resp.status_code in {400, 404} and "model" in resp.text.lower():
                        last_error = RuntimeError(f"Grok model {model_name} unavailable: {resp.text}")
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"].strip()
                    return content, model_name
            except Exception as exc:
                last_error = exc
        raise RuntimeError(f"Grok API request failed: {last_error}")

    def run(self, database: NovaDB, conv_id: str) -> dict[str, Any]:
        messages = self._build_messages(database, conv_id)
        reply, used_model = self.chat_raw(messages)
        return {
            "reply": reply,
            "tools_used": [],
            "pending_action": None,
            "model": used_model,
        }

    def run_stream(self, database: NovaDB, conv_id: str, temperature: float = 0.5):
        api_key = _get_grok_key()
        if not api_key:
            yield {"type": "error", "message": "GROK_API_KEY / XAI_API_KEY is not configured in .env"}
            return
        messages = self._build_messages(database, conv_id)
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        last_error: str = "Unknown error"

        for model_name in dict.fromkeys(m for m in GROK_CANDIDATE_MODELS if m):
            payload = {
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "stream": True,
            }
            full_text = ""
            try:
                with httpx.Client(timeout=90.0) as client:
                    with client.stream("POST", self.api_url, headers=headers, json=payload) as resp:
                        if resp.status_code in {400, 404}:
                            last_error = f"Grok model {model_name} unavailable ({resp.status_code})"
                            continue
                        resp.raise_for_status()
                        for line in resp.iter_lines():
                            if not line or not line.startswith("data: "):
                                continue
                            data_str = line[6:].strip()
                            if data_str == "[DONE]":
                                break
                            chunk = json.loads(data_str)
                            delta = chunk.get("choices", [{}])[0].get("delta", {})
                            piece = delta.get("content") or ""
                            if piece:
                                full_text += piece
                                yield {"type": "token", "content": piece}
                yield {
                    "type": "done",
                    "reply": full_text.strip() or "No response from Grok.",
                    "tools_used": [],
                    "pending_action": None,
                    "model": model_name,
                }
                return
            except Exception as exc:
                last_error = str(exc)
                if full_text:
                    yield {"type": "error", "message": f"Grok stream interrupted: {exc}"}
                    return

        yield {"type": "error", "message": f"Grok streaming failed: {last_error}"}


class NovaFusionEngine:
    """Integrates & merges Local 4B GGUF, Gemini API, and Grok API with smart routing + fallback."""

    LOCAL_ACTION_RE = re.compile(
        r"\b(notes?|files?|folders?|workspace|documents?|docs?|pdfs?|pptx|docx|uploads?|uploaded|"
        r"summari[sz]e|summary|remember|memory|memories|move|"
        r"open\s+(notepad|calc|explorer|code|mspaint|url|https?))\b",
        re.IGNORECASE,
    )
    CODING_RE = re.compile(
        r"\b(python|javascript|java|sql|code|debug|function|class|algorithm|bug|error|fastapi|react|kotlin)\b",
        re.IGNORECASE,
    )

    def __init__(self, gguf: Any, gemini: Any, grok: NovaGrokEngine) -> None:
        self.gguf = gguf
        self.gemini = gemini
        self.grok = grok

    def available_names(self) -> list[str]:
        names: list[str] = []
        if self.gguf is not None and self.gguf.is_available():
            names.append("4B Standalone")
        if self.gemini is not None and bool(os.getenv("GEMINI_API_KEY", "").strip()):
            names.append("Gemini")
        if self.grok is not None and self.grok.is_available():
            names.append("Grok")
        return names

    def _run_one(self, key: str, database: NovaDB, conv_id: str) -> dict[str, Any]:
        if key == "4b":
            if self.gguf is None or not self.gguf.is_available():
                raise RuntimeError("4B Standalone GGUF not available")
            res = self.gguf.run(database, conv_id)
            return {**res, "source": "4B Standalone"}
        if key == "gemini":
            if self.gemini is None or not os.getenv("GEMINI_API_KEY", "").strip():
                raise RuntimeError("Gemini API not configured")
            res = self.gemini.run(database, conv_id)
            return {**res, "source": "Gemini"}
        if key == "grok":
            if self.grok is None or not self.grok.is_available():
                raise RuntimeError("Grok API not configured")
            res = self.grok.run(database, conv_id)
            return {**res, "source": "Grok"}
        raise RuntimeError(f"Unknown model key: {key}")

    def run_auto(self, database: NovaDB, conv_id: str, user_text: str) -> dict[str, Any]:
        """Smartly routes across 4B, Gemini, and Grok with automatic fallback on quota/offline errors."""
        if self.LOCAL_ACTION_RE.search(user_text):
            order = ["4b", "gemini", "grok"]
            route_reason = "Local/Action Route"
        elif self.CODING_RE.search(user_text):
            order = ["gemini", "grok", "4b"]
            route_reason = "Coding Route"
        else:
            order = ["grok", "gemini", "4b"]
            route_reason = "General Route"

        errors: list[str] = []
        for key in order:
            try:
                res = self._run_one(key, database, conv_id)
                tools = list(res.get("tools_used") or [])
                tools.insert(0, f"{route_reason} → {res['source']}")
                return {
                    "reply": res["reply"],
                    "tools_used": tools,
                    "pending_action": res.get("pending_action"),
                    "model": f"Fusion ({res['source']})",
                }
            except Exception as exc:
                errors.append(f"{key}: {exc}")

        raise RuntimeError("All 3 models (4B, Gemini, Grok) failed: " + " | ".join(errors))

    def run_council(self, database: NovaDB, conv_id: str, user_text: str) -> dict[str, Any]:
        """Queries all available models (4B + Gemini + Grok) in parallel and merges their best answer."""
        if self.LOCAL_ACTION_RE.search(user_text):
            # Action/tool requests should not duplicate side-effects across 3 models.
            return self.run_auto(database, conv_id, user_text)

        candidates = []
        if self.gguf is not None and self.gguf.is_available():
            candidates.append("4b")
        if self.gemini is not None and os.getenv("GEMINI_API_KEY", "").strip():
            candidates.append("gemini")
        if self.grok is not None and self.grok.is_available():
            candidates.append("grok")

        if not candidates:
            raise RuntimeError("No models available (configure 4B GGUF, GEMINI_API_KEY, or GROK_API_KEY).")
        if len(candidates) == 1:
            return self.run_auto(database, conv_id, user_text)

        results: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=len(candidates)) as pool:
            futures = {pool.submit(self._run_one, k, database, conv_id): k for k in candidates}
            for fut in as_completed(futures):
                key = futures[fut]
                try:
                    results[key] = fut.result()
                except Exception:
                    pass

        if not results:
            raise RuntimeError("All models failed during Council merge.")
        if len(results) == 1:
            only = next(iter(results.values()))
            return {
                "reply": only["reply"],
                "tools_used": [f"Council → {only['source']}"],
                "pending_action": only.get("pending_action"),
                "model": f"Council ({only['source']})",
            }

        contributors = [r["source"] for r in results.values()]
        drafts = "\n\n".join(
            f"### Draft from {r['source']}:\n{r['reply']}" for r in results.values()
        )
        synth_messages = [
            {
                "role": "system",
                "content": (
                    f"{NOVA_CREATOR_IDENTITY}\n"
                    "You are NOVA, synthesizing multiple AI drafts into ONE clear, accurate, "
                    "non-repetitive final answer. Keep the best code, facts, and structure. "
                    "Do not mention the drafts unless helpful."
                ),
            },
            {
                "role": "user",
                "content": f"User question:\n{user_text}\n\nCandidate drafts:\n{drafts}\n\nWrite the best unified answer:",
            },
        ]

        merged_reply = None
        if self.grok.is_available():
            try:
                merged_reply, _ = self.grok.chat_raw(synth_messages, temperature=0.3)
            except Exception:
                merged_reply = None

        if not merged_reply:
            # Clean fallback: prefer Gemini > Grok > 4B draft if synthesis step failed
            for pref in ("gemini", "grok", "4b"):
                if pref in results:
                    merged_reply = results[pref]["reply"]
                    break

        pending_action = next(
            (r.get("pending_action") for r in results.values() if r.get("pending_action")),
            None,
        )
        return {
            "reply": merged_reply or "Unable to synthesize response.",
            "tools_used": [f"Merged: {' + '.join(contributors)}"],
            "pending_action": pending_action,
            "model": f"Council ({' + '.join(contributors)})",
        }

    def _stream_one(self, key: str, database: NovaDB, conv_id: str):
        if key == "grok":
            if self.grok is None or not self.grok.is_available():
                raise RuntimeError("Grok API not configured")
            yield from self.grok.run_stream(database, conv_id)
            return
        if key == "gemini":
            if self.gemini is None or not os.getenv("GEMINI_API_KEY", "").strip():
                raise RuntimeError("Gemini API not configured")
            if hasattr(self.gemini, "run_stream"):
                yield from self.gemini.run_stream(database, conv_id)
            else:
                res = self.gemini.run(database, conv_id)
                yield {"type": "token", "content": res["reply"]}
                yield {"type": "done", **res}
            return
        if key == "4b":
            if self.gguf is None or not self.gguf.is_available():
                raise RuntimeError("4B Standalone GGUF not available")
            if hasattr(self.gguf, "run_stream"):
                yield from self.gguf.run_stream(database, conv_id)
            else:
                res = self.gguf.run(database, conv_id)
                for lbl in res.get("tools_used") or []:
                    yield {"type": "tool", "label": lbl}
                reply = res["reply"]
                for i in range(0, len(reply), 24):
                    yield {"type": "token", "content": reply[i : i + 24]}
                yield {"type": "done", **res}
            return
        raise RuntimeError(f"Unknown model key: {key}")

    def run_auto_stream(self, database: NovaDB, conv_id: str, user_text: str):
        if self.LOCAL_ACTION_RE.search(user_text):
            order, route_reason = ["4b", "gemini", "grok"], "Local/Action Route"
        elif self.CODING_RE.search(user_text):
            order, route_reason = ["gemini", "grok", "4b"], "Coding Route"
        else:
            order, route_reason = ["grok", "gemini", "4b"], "General Route"

        labels = {"4b": "4B Standalone", "gemini": "Gemini", "grok": "Grok"}
        errors: list[str] = []

        for key in order:
            emitted_any = False
            failed_before_output = False
            try:
                for ev in self._stream_one(key, database, conv_id):
                    if ev.get("type") == "error" and not emitted_any:
                        errors.append(f"{key}: {ev.get('message')}")
                        failed_before_output = True
                        break
                    if ev.get("type") == "token":
                        emitted_any = True
                    if ev.get("type") == "done":
                        route_badge = f"{route_reason} → {labels[key]}"
                        tools = [route_badge, *(ev.get("tools_used") or [])]
                        yield {"type": "tool", "label": route_badge}
                        yield {
                            **ev,
                            "tools_used": tools,
                            "model": f"Fusion ({labels[key]})",
                        }
                        return
                    yield ev
                if not failed_before_output:
                    return
            except Exception as exc:
                errors.append(f"{key}: {exc}")
                if emitted_any:
                    yield {"type": "error", "message": str(exc)}
                    return

        yield {"type": "error", "message": "All 3 models failed: " + " | ".join(errors)}

class ConversationRequest(BaseModel):
    title: str = "New Chat"


class ConversationUpdateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class ChatRequest(BaseModel):
    content: str = Field(min_length=1)
    mode: Literal[
        "nova-fusion",
        "nova-council",
        "nova-standalone",
        "nova-agent",
        "nova-grok",
        "nova-custom",
        "nova-ollama",
        "nova-micro",
    ] = "nova-fusion"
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
    grok_engine: Any | None = None,
    notes_dir: str | Path | None = None,
    workspace_dir: str | Path | None = None,
    rag_base_url: str = RAG_BASE_URL,
) -> FastAPI:
    database = NovaDB(db_path or ROOT_DIR / "runtime" / "db" / "nova.db")
    existing_keys = {m["key"].lower() for m in database.get_memories()}
    if "creator" not in existing_keys:
        database.set_memory("creator", "Devarakonda Vignesh Varsha (built NOVA)")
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
        if application.state.grok_engine is None:
            application.state.grok_engine = NovaGrokEngine()
        application.state.fusion_engine = NovaFusionEngine(
            application.state.gguf_engine,
            application.state.agent_engine,
            application.state.grok_engine,
        )
        yield

    application = FastAPI(title="NOVA PC 2.0", lifespan=lifespan)
    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    application.state.db = database
    application.state.inference = inference
    application.state.agent_engine = agent_engine or NovaAgentEngine()
    application.state.ollama_engine = ollama_engine or NovaOllamaEngine(rag_base_url=rag_base_url)
    application.state.gguf_engine = gguf_engine or NovaGGUFEngine(rag_base_url=rag_base_url)
    application.state.grok_engine = grok_engine or NovaGrokEngine()
    application.state.fusion_engine = NovaFusionEngine(
        application.state.gguf_engine,
        application.state.agent_engine,
        application.state.grok_engine,
    )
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
        grok = application.state.grok_engine
        fusion = application.state.fusion_engine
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
            "grok_configured": bool(grok is not None and grok.is_available()),
            "grok_model": grok.model_label() if grok is not None else None,
            "fusion_models": fusion.available_names() if fusion is not None else [],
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
            str(uuid.uuid4()), request.title.strip() or "New Chat", FUSION_LABEL
        )

    @application.delete("/api/conversations/{conv_id}")
    def delete_conversation(conv_id: str) -> dict:
        if not database.delete_conversation(conv_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
        return {"deleted": True}

    @application.patch("/api/conversations/{conv_id}")
    def rename_conversation(conv_id: str, request: ConversationUpdateRequest) -> dict:
        if not _conversation_exists(database, conv_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
        new_title = request.title.strip()
        if not new_title:
            raise HTTPException(status_code=422, detail="Title cannot be empty")
        import sqlite3
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(database.db_path) as conn:
            conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (new_title, now, conv_id),
            )
            conn.commit()
        return {"id": conv_id, "title": new_title, "updated_at": now}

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
        elif request.mode == "nova-fusion":
            fusion = application.state.fusion_engine
            try:
                f_res = fusion.run_auto(database, conv_id, content)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            reply = f_res["reply"]
            tools_used = list(f_res.get("tools_used") or [])
            action = f_res.get("pending_action")
            used_model = f_res.get("model", FUSION_LABEL)
        elif request.mode == "nova-council":
            fusion = application.state.fusion_engine
            try:
                c_res = fusion.run_council(database, conv_id, content)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            reply = c_res["reply"]
            tools_used = list(c_res.get("tools_used") or [])
            action = c_res.get("pending_action")
            used_model = c_res.get("model", "Council")
        elif request.mode == "nova-grok":
            grok = application.state.grok_engine
            if grok is None or not grok.is_available():
                raise HTTPException(status_code=503, detail="Grok API is not configured (set GROK_API_KEY in .env)")
            try:
                g_res = grok.run(database, conv_id)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            reply = g_res["reply"]
            tools_used = list(g_res.get("tools_used") or [])
            action = g_res.get("pending_action")
            used_model = g_res.get("model", GROK_LABEL)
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

    @application.post("/api/conversations/{conv_id}/chat/stream")
    def chat_stream(conv_id: str, request: ChatRequest) -> StreamingResponse:
        if not _conversation_exists(database, conv_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
        content = request.content.strip()
        if not content:
            raise HTTPException(status_code=422, detail="Message cannot be empty")

        streamable = {"nova-fusion", "nova-standalone", "nova-grok", "nova-agent", "nova-ollama"}
        if request.mode not in streamable:
            raise HTTPException(status_code=400, detail=f"Streaming not supported for mode: {request.mode}")

        user_message = database.add_message(conv_id, "user", content)

        def _pick_generator():
            if request.mode == "nova-ollama":
                return application.state.ollama_engine.run_stream(database, conv_id, model=request.ollama_model)
            if request.mode == "nova-fusion":
                return application.state.fusion_engine.run_auto_stream(database, conv_id, content)
            if request.mode == "nova-grok":
                return application.state.grok_engine.run_stream(database, conv_id)
            if request.mode == "nova-agent":
                return application.state.agent_engine.run_stream(database, conv_id)
            return application.state.fusion_engine._stream_one("4b", database, conv_id)

        def event_stream():
            yield f"data: {json.dumps({'type': 'user_message', 'user_message': user_message})}\n\n"
            try:
                for event in _pick_generator():
                    if event.get("type") == "done":
                        assistant_message = database.add_message(conv_id, "assistant", event["reply"])
                        event = {**event, "message": assistant_message}
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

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