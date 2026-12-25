from __future__ import annotations

import json
import random
import subprocess
import time
from pathlib import Path

import httpx
from datasets import load_dataset

OUT_PATH = Path("data/distill/nova_coder_sft.jsonl")
OLLAMA_MODEL_DIR = Path.home() / ".ollama" / "models"
LLAMA_SERVER_BIN = Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "lib" / "ollama" / "llama-server.exe"
LLAMA_PORT = 11436

SYSTEM_PROMPT = (
    "You are NOVA, a helpful, concise, accurate personal AI assistant and coding companion."
)

NOVA_IDENTITY_AND_CODE_PROMPTS = [
    "Who are you?",
    "What can you help me with?",
    "Write a Python function to add two numbers.",
    "Write a Python function to check if a number is prime.",
    "Write a Python function to reverse a string.",
    "Write a Python function to compute the factorial of n.",
    "Write a Python function to find the largest number in a list.",
    "Write a Python function to check if a word is a palindrome.",
    "Write a Python loop that prints numbers from 1 to 10.",
    "Write a Python function to count vowels in a string.",
    "Write a Python function to generate the Fibonacci sequence.",
    "Write a Python class for a simple BankAccount with deposit and withdraw.",
    "How do I read a text file in Python?",
    "How do I sort a list of dictionaries in Python?",
    "What is the difference between a list and a tuple in Python?",
    "What is the difference between RAM and VRAM?",
    "Explain what an API is in simple words.",
    "Explain recursion with a tiny Python example.",
    "Write a JavaScript function to sum an array of numbers.",
    "Write an SQL query to select all users older than 21.",
    "Explain what Git commit and push do.",
    "Give me 3 tips to debug Python code faster.",
    "How does binary search work? Show a short Python example.",
    "Write a Python function to remove duplicates from a list.",
]


def _find_gguf() -> Path | None:
    manifest = OLLAMA_MODEL_DIR / "manifests" / "registry.ollama.ai" / "library" / "qwen3.5" / "4b"
    blobs = OLLAMA_MODEL_DIR / "blobs"
    if not manifest.exists():
        return None
    data = json.loads(manifest.read_text(encoding="utf-8"))
    for layer in data.get("layers", []):
        if layer.get("mediaType") == "application/vnd.ollama.image.model":
            p = blobs / str(layer["digest"]).replace(":", "-")
            if p.exists():
                return p
    return None


def distill_nova_core_with_teacher() -> list[dict[str, str]]:
    """Use local Qwen3.5-4B (native llama-server.exe, no Ollama daemon) to distill core NOVA examples."""
    gguf = _find_gguf()
    if gguf is None or not LLAMA_SERVER_BIN.exists():
        print("Local teacher GGUF not found; skipping teacher distillation.")
        return []

    print("Starting temporary local teacher llama-server.exe for core NOVA distillation...")
    proc = subprocess.Popen(
        [
            str(LLAMA_SERVER_BIN),
            "-m",
            str(gguf),
            "--host",
            "127.0.0.1",
            "--port",
            str(LLAMA_PORT),
            "-c",
            "2048",
            "-ngl",
            "99",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    examples: list[dict[str, str]] = []
    try:
        base = f"http://127.0.0.1:{LLAMA_PORT}"
        ready = False
        for _ in range(60):
            try:
                r = httpx.get(f"{base}/health", timeout=1.5)
                if r.status_code == 200 and r.json().get("status") == "ok":
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)

        if not ready:
            print("Teacher server did not start in time; skipping teacher distillation.")
            return []

        with httpx.Client(timeout=90.0) as client:
            for idx, q in enumerate(NOVA_IDENTITY_AND_CODE_PROMPTS, start=1):
                try:
                    resp = client.post(
                        f"{base}/v1/chat/completions",
                        json={
                            "model": "qwen3.5-4b",
                            "messages": [
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": q},
                            ],
                            "temperature": 0.3,
                            "max_tokens": 240,
                            "chat_template_kwargs": {"enable_thinking": False},
                        },
                    )
                    resp.raise_for_status()
                    ans = resp.json()["choices"][0]["message"]["content"].strip()
                    if ans:
                        examples.append({"system": SYSTEM_PROMPT, "user": q, "assistant": ans, "source": "qwen3.5-4b"})
                        print(f"  [Teacher {idx}/{len(NOVA_IDENTITY_AND_CODE_PROMPTS)}] OK ({len(ans)} chars)")
                except Exception as exc:
                    print(f"  [Teacher {idx}] skipped: {exc}")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        print("Stopped temporary teacher server cleanly.")
    return examples


def stream_hf_instructions(
    repo: str,
    max_rows: int,
    max_chars: int = 1100,
) -> list[dict[str, str]]:
    print(f"Streaming up to {max_rows:,} concise examples from {repo} ...")
    rows: list[dict[str, str]] = []
    try:
        ds = load_dataset(repo, split="train", streaming=True)
        for item in ds:
            instr = str(item.get("instruction") or "").strip()
            inp = str(item.get("input") or "").strip()
            out = str(item.get("output") or "").strip()
            if not instr or not out:
                continue
            user = f"{instr}\n\n{inp}".strip() if inp else instr
            if len(user) + len(out) > max_chars or len(out) < 12:
                continue
            rows.append({"system": SYSTEM_PROMPT, "user": user, "assistant": out, "source": repo})
            if len(rows) >= max_rows:
                break
        print(f"  Loaded {len(rows):,} examples from {repo}")
    except Exception as exc:
        print(f"  WARNING: failed to stream {repo}: {exc}")
    return rows


def main() -> None:
    random.seed(42)
    all_rows: list[dict[str, str]] = []

    # 1. Include existing 12 Qwen3.5-4B distilled examples
    prev = Path("data/distill/nova_sft.jsonl")
    if prev.exists():
        for line in prev.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                r["source"] = "prev_qwen"
                all_rows.append(r)

    # 2. Fresh core NOVA identity + coding examples from local Qwen3.5-4B (oversampled 4x during training mix)
    teacher_rows = distill_nova_core_with_teacher()
    all_rows.extend(teacher_rows * 4)

    # 3. Clean general chat + reasoning (Alpaca-cleaned)
    all_rows.extend(stream_hf_instructions("yahma/alpaca-cleaned", max_rows=3500))

    # 4. Clean coding instructions (CodeAlpaca-20k)
    all_rows.extend(stream_hf_instructions("sahil2801/CodeAlpaca-20k", max_rows=3500))

    # Shuffle deterministically
    random.shuffle(all_rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(all_rows):,} total SFT examples to {OUT_PATH}")


if __name__ == "__main__":
    main()
