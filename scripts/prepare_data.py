from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from tokenizer.bpe import NovaBPETokenizer


def main() -> None:
    tokenizer_path = Path("tokenizer/nova_bpe_4k.json")
    input_path = Path("data/raw/TinyStoriesV2-GPT4-valid.txt")
    out_dir = Path("data/processed")
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"

    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    tok = NovaBPETokenizer.load(tokenizer_path)
    eos_id = tok.eos_token_id
    if eos_id is None:
        raise ValueError("Tokenizer does not define an <|endoftext|> eos_token_id.")
    if tok.vocab_size > np.iinfo(np.uint16).max + 1:
        raise ValueError(f"vocab_size ({tok.vocab_size}) exceeds uint16 range.")

    print(f"Loaded tokenizer: vocab_size={tok.vocab_size}, eos_token_id={eos_id}")

    text = input_path.read_text(encoding="utf-8")
    stories = [s.strip() for s in text.split("<|endoftext|>") if s.strip()]
    total_stories = len(stories)
    split_idx = int(total_stories * 0.9)
    train_stories = stories[:split_idx]
    val_stories = stories[split_idx:]

    print(
        f"Total stories: {total_stories:,} "
        f"(train: {len(train_stories):,}, val: {len(val_stories):,})"
    )

    t0 = time.perf_counter()

    def encode_split(split_stories: list[str], desc: str) -> np.ndarray:
        ids: list[int] = []
        for story in tqdm(split_stories, desc=desc, unit="story"):
            ids.extend(tok.encode(story, allow_special=True))
            ids.append(eos_id)
        return np.array(ids, dtype=np.uint16)

    train_arr = encode_split(train_stories, "Encoding train")
    val_arr = encode_split(val_stories, "Encoding val")
    elapsed = time.perf_counter() - t0

    out_dir.mkdir(parents=True, exist_ok=True)
    train_arr.tofile(train_bin)
    val_arr.tofile(val_bin)

    train_mb = train_bin.stat().st_size / (1024 * 1024)
    val_mb = val_bin.stat().st_size / (1024 * 1024)

    print(f"\nDone in {elapsed:.1f}s")
    print(f"Train: {len(train_stories):,} stories | {len(train_arr):,} tokens | {train_mb:.2f} MiB -> {train_bin}")
    print(f"Val:   {len(val_stories):,} stories | {len(val_arr):,} tokens | {val_mb:.2f} MiB -> {val_bin}")

    print("\n--- Sanity check: first 200 tokens of train.bin decoded ---")
    loaded_sample = np.fromfile(train_bin, dtype=np.uint16, count=200)
    print(tok.decode(int(t) for t in loaded_sample))
    print("--- End sanity check ---")


if __name__ == "__main__":
    main()
