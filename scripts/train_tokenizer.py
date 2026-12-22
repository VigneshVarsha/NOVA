from __future__ import annotations

import argparse
import time
from pathlib import Path

from tokenizer.bpe import NovaBPETokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NOVA custom byte-level BPE tokenizer.")
    parser.add_argument("--input", default="data/raw/TinyStoriesV2-GPT4-valid.txt")
    parser.add_argument("--output", default="tokenizer/nova_bpe_4k.json")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--max-mb", type=float, default=5.0, help="Slice size in MB for fast training.")
    args = parser.parse_args()

    src = Path(args.input)
    if not src.exists():
        raise FileNotFoundError(f"Dataset not found: {src}")

    max_bytes = int(args.max_mb * 1024 * 1024)
    raw = src.read_bytes()[:max_bytes]
    # Trim any split multi-byte UTF-8 sequence at the slice edge.
    text = raw.decode("utf-8", errors="ignore")

    print(f"Loaded {len(raw) / (1024 * 1024):.2f} MB from {src}")
    t0 = time.perf_counter()

    tok = NovaBPETokenizer()
    tok.train(text=text, vocab_size=args.vocab_size, min_pair_freq=2, verbose=True)
    elapsed = time.perf_counter() - t0

    tok.save(args.output)
    print(f"\nSaved vocab_size={tok.vocab_size} to {args.output} in {elapsed:.1f}s")

    # Quick diagnostic on a sample story snippet + special token.
    sample = (
        "Once upon a time, a tiny robot named NOVA woke up on a desk.\n"
        "\"Hello, world!\" it whispered. <|endoftext|>"
    )
    ids = tok.encode(sample)
    roundtrip = tok.decode(ids)
    raw_bytes = len(sample.encode("utf-8"))
    print(f"Sample round-trip OK: {roundtrip == sample}")
    print(f"Sample bytes: {raw_bytes} -> tokens: {len(ids)} ({raw_bytes / len(ids):.2f} bytes/token)")
    print(f"First 15 token IDs: {ids[:15]}")


if __name__ == "__main__":
    main()