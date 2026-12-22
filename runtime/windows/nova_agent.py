from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort

# Allow running directly from repo root or runtime/windows/
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tokenizer.bpe import NovaBPETokenizer


class NovaMemoryDB:
    """Lightweight SQLite store for local conversation logs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def log(self, role: str, content: str) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            "INSERT INTO messages (ts, role, content) VALUES (?, ?, ?)",
            (ts, role, content),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


class NovaOnnxRunner:
    """ONNX Runtime inference engine (zero PyTorch dependency at runtime)."""

    def __init__(
        self,
        model_path: str | Path,
        tokenizer_path: str | Path,
        config_path: str | Path,
    ) -> None:
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.context_length: int = int(cfg["context_length"])
        self.tokenizer = NovaBPETokenizer.load(tokenizer_path)
        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int = 40,
    ) -> str:
        ids = self.tokenizer.encode(prompt, allow_special=True)
        if not ids:
            ids = [self.tokenizer.eos_token_id or 0]

        for _ in range(max_new_tokens):
            ctx = np.asarray([ids[-self.context_length :]], dtype=np.int64)
            logits = self.session.run(["logits"], {"input_ids": ctx})[0][0, -1, :]

            if temperature <= 0.0:
                next_id = int(np.argmax(logits))
            else:
                scaled = logits / temperature
                if top_k > 0 and top_k < scaled.shape[0]:
                    top_idx = np.argpartition(scaled, -top_k)[-top_k:]
                    mask = np.full_like(scaled, -np.inf)
                    mask[top_idx] = scaled[top_idx]
                    scaled = mask
                scaled = scaled - np.max(scaled)
                probs = np.exp(scaled)
                probs /= np.sum(probs)
                next_id = int(np.random.choice(len(probs), p=probs))

            ids.append(next_id)
            if next_id == self.tokenizer.eos_token_id:
                break

        return self.tokenizer.decode(ids)


def execute_with_approval(action_desc: str) -> bool:
    """Strict human-in-the-loop approval gate before any simulated local action."""
    print(f"\n[ACTION REQUEST] {action_desc}")
    answer = input("Approve this action? [y/N]: ").strip().lower()
    if answer in {"y", "yes"}:
        print(f"[SIMULATED EXECUTED] {action_desc}\n")
        return True
    print("[CANCELLED] Action denied by user.\n")
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="NOVA local Windows agent (ONNX INT8).")
    parser.add_argument("--model", default=str(ROOT_DIR / "export" / "nova_micro_int8.onnx"))
    parser.add_argument("--tokenizer", default=str(ROOT_DIR / "export" / "nova_bpe_4k.json"))
    parser.add_argument("--config", default=str(ROOT_DIR / "export" / "nova_config.json"))
    parser.add_argument("--db", default=str(Path(__file__).resolve().parent / "nova_memory.db"))
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    runner = NovaOnnxRunner(args.model, args.tokenizer, args.config)
    memory = NovaMemoryDB(args.db)
    print(f"NOVA Windows Agent ready (ONNX INT8). Memory DB: {args.db}")
    print("Commands: '/note <text>' (simulated note), '/open <app>' (simulated launch), 'exit' to quit.\n")

    try:
        while True:
            try:
                user_input = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_input:
                continue
            if user_input.lower() in {"exit", "quit"}:
                break

            memory.log("user", user_input)

            if user_input.startswith("/note "):
                note_text = user_input[len("/note ") :].strip()
                approved = execute_with_approval(f"Create local note: {note_text!r}")
                status = f"Action {'approved (simulated)' if approved else 'cancelled'}: /note"
                memory.log("system", status)
                continue

            if user_input.startswith("/open "):
                app_name = user_input[len("/open ") :].strip()
                approved = execute_with_approval(f"Open application: {app_name!r}")
                status = f"Action {'approved (simulated)' if approved else 'cancelled'}: /open"
                memory.log("system", status)
                continue

            reply = runner.generate(
                prompt=user_input,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
            )
            memory.log("assistant", reply)
            print(f"\nNOVA> {reply}\n")
    finally:
        memory.close()


if __name__ == "__main__":
    main()
