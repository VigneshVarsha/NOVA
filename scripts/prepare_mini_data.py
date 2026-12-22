from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from tokenizer.bpe import NovaBPETokenizer


def load_stories(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [s.strip() for s in text.split("<|endoftext|>") if s.strip()]


def main() -> None:
    tok_path = Path("tokenizer/nova_bpe_8k.json")
    edu_path = Path("data/raw/mini_edu.txt")
    ts_path = Path("data/raw/TinyStoriesV2-GPT4-valid.txt")
    out_dir = Path("data/processed_mini")
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"

    if not tok_path.exists():
        raise FileNotFoundError(f"Tokenizer not found: {tok_path}")
    if not edu_path.exists():
        raise FileNotFoundError(f"Educational corpus not found: {edu_path}")
    if not ts_path.exists():
        raise FileNotFoundError(f"TinyStories corpus not found: {ts_path}")

    tok = NovaBPETokenizer.load(tok_path)
    eos_id = tok.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer missing <|endoftext|> eos_token_id")
    if tok.vocab_size > np.iinfo(np.uint16).max + 1:
        raise ValueError(f"vocab_size ({tok.vocab_size}) exceeds uint16 range")

    edu_docs = load_stories(edu_path)
    ts_docs = load_stories(ts_path)

    # Interleave educational docs and TinyStories gently by keeping deterministic 95/5 split per source
    # so both train and val contain the exact same edu + TinyStories mix.
    edu_split = int(len(edu_docs) * 0.95)
    ts_split = int(len(ts_docs) * 0.95)

    train_docs = edu_docs[:edu_split] + ts_docs[:ts_split]
    val_docs = edu_docs[edu_split:] + ts_docs[ts_split:]

    print(f"Loaded tokenizer: vocab_size={tok.vocab_size}, eos_token_id={eos_id}")
    print(
        f"Docs -> edu: {len(edu_docs):,} | TinyStories: {len(ts_docs):,} | "
        f"train: {len(train_docs):,} | val: {len(val_docs):,}"
    )

    t0 = time.perf_counter()

    def encode_split(docs: list[str], desc: str) -> np.ndarray:
        ids: list[int] = []
        for doc in tqdm(docs, desc=desc, unit="doc"):
            ids.extend(tok.encode(doc, allow_special=True))
            ids.append(eos_id)
        return np.array(ids, dtype=np.uint16)

    train_arr = encode_split(train_docs, "Encoding mini train")
    val_arr = encode_split(val_docs, "Encoding mini val")
    elapsed = time.perf_counter() - t0

    out_dir.mkdir(parents=True, exist_ok=True)
    train_arr.tofile(train_bin)
    val_arr.tofile(val_bin)

    train_mb = train_bin.stat().st_size / (1024 * 1024)
    val_mb = val_bin.stat().st_size / (1024 * 1024)
    print(f"\nDone in {elapsed:.1f}s")
    print(f"Train: {len(train_docs):,} docs | {len(train_arr):,} tokens | {train_mb:.2f} MiB -> {train_bin}")
    print(f"Val:   {len(val_docs):,} docs | {len(val_arr):,} tokens | {val_mb:.2f} MiB -> {val_bin}")

    print("\n--- Sanity check: first 150 tokens of train.bin decoded ---")
    sample = np.fromfile(train_bin, dtype=np.uint16, count=150)
    print(tok.decode(int(t) for t in sample))
    print("--- End sanity check ---")


if __name__ == "__main__":
    main()
