from __future__ import annotations

import base64
import os
from typing import Any

import httpx

WISPR_FLOW_URL = "https://platform-api.wisprflow.ai/api/v1/dash/api"


def transcribe_wav_bytes(wav_bytes: bytes, language: str = "en") -> dict[str, Any]:
    """Transcribe 16kHz 16-bit mono PCM WAV bytes via Wispr Flow REST API."""
    api_key = os.getenv("WISPR_FLOW_API_KEY", "").strip()
    if not api_key:
        return {
            "ok": False,
            "provider": "none",
            "text": "",
            "error": "WISPR_FLOW_API_KEY is not set in .env (using browser speech recognition fallback).",
        }

    payload = {
        "audio": base64.b64encode(wav_bytes).decode("ascii"),
        "language": [language],
        "context": {"app": {"type": "other"}},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(WISPR_FLOW_URL, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            text = (
                data.get("text")
                or data.get("transcription")
                or data.get("transcript")
                or ""
            ).strip()
            return {"ok": True, "provider": "wispr-flow", "text": text, "error": None}
    except Exception as exc:
        return {"ok": False, "provider": "wispr-flow", "text": "", "error": str(exc)}
