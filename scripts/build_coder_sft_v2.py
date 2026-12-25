from __future__ import annotations

import json
import random
from pathlib import Path

from datasets import load_dataset

OUT_PATH = Path("data/distill/nova_coder_sft_v2.jsonl")
SYSTEM_PROMPT = (
    "You are NOVA, a helpful, concise, accurate personal AI assistant and coding companion."
)


def stream_hf(repo: str, max_rows: int, max_chars: int = 1200) -> list[dict[str, str]]:
    print(f"Streaming up to {max_rows:,} from {repo} ...")
    rows: list[dict[str, str]] = []
    ds = load_dataset(repo, split="train", streaming=True)
    for item in ds:
        instr = str(item.get("instruction") or "").strip()
        inp = str(item.get("input") or "").strip()
        out = str(item.get("output") or "").strip()
        if not instr or not out or len(out) < 12:
            continue
        user = f"{instr}\n\n{inp}".strip() if inp else instr
        if len(user) + len(out) > max_chars:
            continue
        rows.append({"system": SYSTEM_PROMPT, "user": user, "assistant": out, "source": repo})
        if len(rows) >= max_rows:
            break
    print(f"  Loaded {len(rows):,} from {repo}")
    return rows


def main() -> None:
    random.seed(42)
    rows: list[dict[str, str]] = []

    # Preserve all Qwen3.5-4B teacher examples already distilled (no slow re-generation)
    prev = Path("data/distill/nova_coder_sft.jsonl")
    teacher_rows = []
    if prev.exists():
        for line in prev.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("source") in {"qwen3.5-4b", "prev_qwen"}:
                teacher_rows.append(r)
    # Deduplicate teacher rows then oversample cleanly so NOVA identity + core Python shine
    seen = set()
    unique_teacher = []
    for r in teacher_rows:
        key = (r["user"], r["assistant"])
        if key not in seen:
            seen.add(key)
            unique_teacher.append(r)
    print(f"Kept {len(unique_teacher)} unique Qwen3.5-4B teacher examples (oversampling 12x)")
    rows.extend(unique_teacher * 12)

    rows.extend(stream_hf("yahma/alpaca-cleaned", max_rows=18000))
    rows.extend(stream_hf("sahil2801/CodeAlpaca-20k", max_rows=14000))

    random.shuffle(rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows):,} total examples -> {OUT_PATH}")


if __name__ == "__main__":
    main()
