from __future__ import annotations

import time
from pathlib import Path

from tokenizer.bpe import NovaBPETokenizer

MINI_SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|action|>",
]


def main() -> None:
    edu_path = Path("data/raw/mini_edu.txt")
    ts_path = Path("data/raw/TinyStoriesV2-GPT4-valid.txt")
    out_path = Path("tokenizer/nova_bpe_8k.json")

    if not edu_path.exists():
        raise FileNotFoundError(f"Missing educational corpus: {edu_path}")
    if not ts_path.exists():
        raise FileNotFoundError(f"Missing TinyStories corpus: {ts_path}")

    # Balanced ~10 MB slice: 6 MB educational prose + 4 MB TinyStories dialogue/grammar
    edu_slice = edu_path.read_bytes()[: 6 * 1024 * 1024].decode("utf-8", errors="ignore")
    ts_slice = ts_path.read_bytes()[: 4 * 1024 * 1024].decode("utf-8", errors="ignore")
    text = edu_slice + "\n<|endoftext|>\n" + ts_slice

    print(
        f"Training slice: {len(edu_slice.encode('utf-8')) / (1024 * 1024):.2f} MiB edu + "
        f"{len(ts_slice.encode('utf-8')) / (1024 * 1024):.2f} MiB TinyStories"
    )
    t0 = time.perf_counter()

    tok = NovaBPETokenizer(special_tokens=MINI_SPECIAL_TOKENS)
    tok.train(text=text, vocab_size=8192, min_pair_freq=2, verbose=True)
    elapsed = time.perf_counter() - t0

    tok.save(out_path)
    print(f"\nSaved vocab_size={tok.vocab_size} to {out_path} in {elapsed:.1f}s")

    # Verify round-trip encoding/decoding and single-ID special tokens
    sample = (
        "<|system|>You are NOVA, a helpful local assistant.<|endoftext|>\n"
        "<|user|>Why does water boil at 100°C?<|endoftext|>\n"
        "<|assistant|>At sea level, water boils when its vapor pressure equals atmospheric pressure.<|eos|>"
    )
    ids = tok.encode(sample, allow_special=True)
    roundtrip = tok.decode(ids)
    assert roundtrip == sample, "Round-trip mismatch!"
    print(f"Round-trip OK: True | bytes={len(sample.encode('utf-8'))} -> tokens={len(ids)} "
          f"({len(sample.encode('utf-8')) / len(ids):.2f} bytes/token)")

    print("Special token ID check:")
    for st in MINI_SPECIAL_TOKENS:
        st_ids = tok.encode(st, allow_special=True)
        assert len(st_ids) == 1 and st_ids[0] == tok.special_to_id[st], f"Failed for {st}: {st_ids}"
        print(f"  {st:<16} -> id={st_ids[0]} (single token OK)")


if __name__ == "__main__":
    main()
