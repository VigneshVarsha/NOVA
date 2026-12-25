from __future__ import annotations

import json
from pathlib import Path

import httpx

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen3.5:4b"
OUT_PATH = Path("data/distill/nova_sft.jsonl")

SYSTEM_PROMPT = (
    "You are NOVA, a concise, accurate, helpful personal AI assistant."
)

SEED_PROMPTS = [
    "Who are you and what can you help me with?",
    "Explain the difference between RAM and VRAM in simple terms.",
    "What is Reciprocal Rank Fusion (RRF) in RAG?",
    "Write a short Python function to reverse a linked list.",
    "Explain how RoPE (Rotary Positional Embedding) works in a Transformer.",
    "What causes water to boil at 100 degrees Celsius at sea level?",
    "Compare SQLite WAL mode vs default rollback journal mode.",
    "Give me a 3-step study plan to learn PyTorch from scratch.",
    "How does INT8 dynamic quantization reduce model size?",
    "Explain the difference between pretraining and supervised fine-tuning.",
    "Write a polite email asking a professor for a project deadline extension.",
    "Summarize the core idea of RMSNorm vs LayerNorm.",
]


def ask_teacher(prompt: str) -> str:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.4, "num_ctx": 3072, "num_predict": 512},
    }
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(OLLAMA_URL, json=payload)
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    saved = 0
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for i, user_prompt in enumerate(SEED_PROMPTS, start=1):
            print(f"[{i}/{len(SEED_PROMPTS)}] Distilling: {user_prompt[:55]}...")
            answer = ask_teacher(user_prompt)
            row = {
                "system": SYSTEM_PROMPT,
                "user": user_prompt,
                "assistant": answer,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            saved += 1
    print(f"\nSaved {saved} distilled SFT examples to {OUT_PATH}")


if __name__ == "__main__":
    main()
