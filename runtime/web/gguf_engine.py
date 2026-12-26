from __future__ import annotations

import atexit
import json
import logging
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from runtime.db import NovaDB
from runtime.web.ollama_engine import _describe_action_request, build_ollama_tool_schemas
from runtime.web.tools import (
    RAG_BASE_URL,
    SAFE_TOOLS,
    SYSTEM_ACTION_TOOLS,
    execute_safe_tool,
    tool_display_label,
)

logger = logging.getLogger(__name__)

PROJECT_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_LLAMA_PORT = 11435


def find_llama_server() -> Path | None:
    env_bin = os.getenv("NOVA_LLAMA_SERVER", "").strip()
    if env_bin:
        p = Path(env_bin)
        if p.exists() and p.is_file():
            return p

    candidates = [
        PROJECT_MODELS_DIR / "llama-server.exe",
        Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "lib" / "ollama" / "llama-server.exe",
    ]
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def find_local_gguf() -> Path | None:
    env_path = os.getenv("NOVA_GGUF_PATH", "").strip()
    if env_path:
        p = Path(env_path)
        if p.exists() and p.is_file():
            return p

    if PROJECT_MODELS_DIR.exists():
        found = sorted(PROJECT_MODELS_DIR.glob("*.gguf"))
        if found:
            return found[0]

    # Auto-discover local GGUF model blob on disk (NO Ollama daemon needed).
    ollama_root = Path.home() / ".ollama" / "models"
    manifests_dir = ollama_root / "manifests" / "registry.ollama.ai" / "library"
    blobs_dir = ollama_root / "blobs"
    if manifests_dir.exists() and blobs_dir.exists():
        preferred = [
            manifests_dir / "qwen3.5" / "4b",
            manifests_dir / "qwen3.5" / "2b",
            manifests_dir / "qwen2.5" / "latest",
        ]
        all_manifests = preferred + sorted(
            p for p in manifests_dir.rglob("*") if p.is_file() and p not in preferred
        )
        for manifest_path in all_manifests:
            if not manifest_path.exists():
                continue
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
                for layer in data.get("layers", []):
                    if layer.get("mediaType") == "application/vnd.ollama.image.model":
                        digest = str(layer.get("digest", "")).replace(":", "-")
                        blob_path = blobs_dir / digest
                        if blob_path.exists():
                            return blob_path
            except Exception:
                continue
    return None


class NovaGGUFEngine:
    """Standalone 4B GGUF engine running native llama-server.exe as a managed child process (NO Ollama daemon)."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        server_bin: str | Path | None = None,
        port: int = DEFAULT_LLAMA_PORT,
        n_ctx: int = 3072,
        n_gpu_layers: int = 99,
        rag_base_url: str = RAG_BASE_URL,
        timeout: float = 120.0,
    ) -> None:
        self._explicit_model = Path(model_path) if model_path is not None else None
        self._explicit_server = Path(server_bin) if server_bin is not None else None
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.rag_base_url = rag_base_url.rstrip("/")
        self.timeout = timeout
        self._proc: subprocess.Popen[Any] | None = None
        self._lock = threading.Lock()
        atexit.register(self.stop)

    def get_model_path(self) -> Path | None:
        if self._explicit_model is not None:
            return self._explicit_model if self._explicit_model.exists() else None
        return find_local_gguf()

    def get_server_bin(self) -> Path | None:
        if self._explicit_server is not None:
            return self._explicit_server if self._explicit_server.exists() else None
        return find_llama_server()

    def is_available(self) -> bool:
        return self.get_server_bin() is not None and self.get_model_path() is not None

    def model_label(self) -> str:
        p = self.get_model_path()
        if p is None:
            return "No GGUF found"
        if "blobs" in p.parts:
            return "Qwen3.5-4B (Standalone)"
        return p.name

    def _is_healthy(self) -> bool:
        try:
            with httpx.Client(timeout=1.5) as client:
                r = client.get(f"{self.base_url}/health")
                return r.status_code == 200 and r.json().get("status") == "ok"
        except Exception:
            return False

    def ensure_started(self, wait_seconds: float = 45.0) -> None:
        with self._lock:
            if self._is_healthy():
                return
            if self._proc is not None and self._proc.poll() is not None:
                self._proc = None

            if self._proc is None:
                srv = self.get_server_bin()
                gguf = self.get_model_path()
                if srv is None:
                    raise RuntimeError(
                        "llama-server.exe not found. Set NOVA_LLAMA_SERVER in .env."
                    )
                if gguf is None:
                    raise RuntimeError(
                        "No local .gguf model found. Set NOVA_GGUF_PATH in .env."
                    )
                creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                cmd = [
                    str(srv),
                    "-m",
                    str(gguf),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self.port),
                    "-c",
                    str(self.n_ctx),
                    "-ngl",
                    str(self.n_gpu_layers),
                ]
                logger.info("Starting standalone llama-server: %s", " ".join(cmd))
                self._proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=creation_flags,
                )

        deadline = time.perf_counter() + wait_seconds
        while time.perf_counter() < deadline:
            if self._is_healthy():
                return
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError("llama-server.exe exited unexpectedly during startup.")
            time.sleep(0.4)
        raise RuntimeError(f"llama-server.exe did not become ready on port {self.port} in {wait_seconds:.0f}s.")

    def stop(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=5)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
            self._proc = None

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
            "- Be helpful, direct, and honest. Never write fictional stories unless asked.\n"
            "- Use clean Markdown when helpful (bold, bullet lists, code blocks).\n"
            "- Use read-only tools automatically when needed (search_my_documents, list_my_documents, "
            "summarize_document, get_current_datetime, get_memories, save_memory, web_search).\n"
            "- For system/write actions (create_local_note, open_url, open_app, generate_document, "
            "move_workspace_file), call the tool to request approval and NEVER claim it already ran.\n\n"
            f"Saved local memories:\n{mem_lines}"
        )

    def _chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/v1/chat/completions", json=payload)
            resp.raise_for_status()
            return resp.json()

    def run(
        self,
        db: NovaDB,
        conversation_id: str,
        max_tool_rounds: int = 4,
    ) -> dict[str, Any]:
        self.ensure_started()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt(db)}
        ]
        for msg in db.get_messages(conversation_id)[-16:]:
            role = "assistant" if msg["role"] == "assistant" else "user"
            messages.append({"role": role, "content": msg["content"]})

        tools = build_ollama_tool_schemas()
        tools_used: list[str] = []
        reply_text = ""

        for _ in range(max_tool_rounds):
            base_payload: dict[str, Any] = {
                "model": "nova-standalone",
                "messages": messages,
                "temperature": 0.4,
                "max_tokens": 640,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            try:
                data = self._chat_completion({**base_payload, "tools": tools, "tool_choice": "auto"})
            except Exception:
                data = self._chat_completion(base_payload)

            choice_msg = data["choices"][0]["message"]
            tool_calls = choice_msg.get("tool_calls") or []
            if not tool_calls:
                reply_text = str(choice_msg.get("content") or "").strip()
                break

            messages.append(choice_msg)
            for tc in tool_calls:
                fn = tc.get("function", {})
                name = str(fn.get("name", ""))
                raw_args = fn.get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
                except Exception:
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
                        "model": self.model_label(),
                    }

                if name in SAFE_TOOLS:
                    result = execute_safe_tool(name, args, db, rag_base_url=self.rag_base_url)
                    label = tool_display_label(name)
                    if label not in tools_used:
                        tools_used.append(label)
                else:
                    result = {"ok": False, "error": f"Unknown tool: {name}"}

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", name),
                        "name": name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        if not reply_text:
            reply_text = "I completed the tool checks, but didn't produce a final answer. Please try again."

        return {
            "reply": reply_text,
            "tools_used": tools_used,
            "pending_action": None,
            "model": self.model_label(),
        }
