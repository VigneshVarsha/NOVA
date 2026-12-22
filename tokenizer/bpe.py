from __future__ import annotations

import heapq
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

from tqdm import tqdm

# Pure-stdlib regex (avoids third-party 'regex' dependency for Phase 1).
# Union of branches matches every Unicode character losslessly.
DEFAULT_PATTERN = (
    r"'(?:[sStTdDmM]|[rR][eE]|[vV][eE]|[lL][lL])"
    r"| ?[A-Za-z]+"
    r"| ?[0-9]+"
    r"| ?[^\sA-Za-z0-9]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

DEFAULT_SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
]


def _merge_seq(seq: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace all non-overlapping left-to-right occurrences of pair with new_id."""
    out: list[int] = []
    i = 0
    n = len(seq)
    a, b = pair
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


class NovaBPETokenizer:
    """Byte-level BPE tokenizer built from scratch for Project NOVA."""

    def __init__(
        self,
        pattern: str = DEFAULT_PATTERN,
        special_tokens: list[str] | None = None,
    ) -> None:
        self.pattern_str = pattern
        self._pattern = re.compile(pattern)

        self.special_tokens: list[str] = (
            list(DEFAULT_SPECIAL_TOKENS) if special_tokens is None else list(special_tokens)
        )
        # IDs 0..255: raw bytes | 256..256+k-1: special tokens | 256+k..: merges
        self.special_to_id: dict[str, int] = {
            tok: 256 + idx for idx, tok in enumerate(self.special_tokens)
        }
        self.id_to_special: dict[int, str] = {
            idx: tok for tok, idx in self.special_to_id.items()
        }
        self._special_re: re.Pattern[str] | None = self._compile_special_regex()

        self.merges: dict[tuple[int, int], int] = {}
        self.token_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def _compile_special_regex(self) -> re.Pattern[str] | None:
        if not self.special_tokens:
            return None
        # Sort longest-first so prefix collisions cannot happen.
        escaped = sorted((re.escape(t) for t in self.special_tokens), key=len, reverse=True)
        return re.compile("(" + "|".join(escaped) + ")")

    @property
    def vocab_size(self) -> int:
        return len(self.token_bytes) + len(self.special_tokens)

    @property
    def eos_token_id(self) -> int | None:
        return self.special_to_id.get("<|endoftext|>")

    def _iter_plain_segments(self, text: str) -> Iterable[str]:
        if not self._special_re:
            if text:
                yield text
            return
        for part in self._special_re.split(text):
            if part and part not in self.special_to_id:
                yield part

    def train(
        self,
        text: str,
        vocab_size: int = 4096,
        min_pair_freq: int = 2,
        verbose: bool = True,
    ) -> None:
        base_size = 256 + len(self.special_tokens)
        if vocab_size < base_size:
            raise ValueError(f"vocab_size ({vocab_size}) must be >= {base_size}")

        # Reset learned state for clean retraining.
        self.merges = {}
        self.token_bytes = {i: bytes([i]) for i in range(256)}

        # 1. Pre-tokenize into unique UTF-8 byte chunks with frequencies.
        chunk_counts: Counter[bytes] = Counter()
        for segment in self._iter_plain_segments(text):
            for chunk in self._pattern.findall(segment):
                chunk_counts[chunk.encode("utf-8")] += 1

        words: list[list[int]] = [list(chunk) for chunk in chunk_counts.keys()]
        freqs: list[int] = list(chunk_counts.values())

        # 2. Build initial pair counts and inverted index (pair -> word indices).
        pair_counts: dict[tuple[int, int], int] = {}
        pair_to_words: dict[tuple[int, int], set[int]] = {}
        for wi, seq in enumerate(words):
            if len(seq) < 2:
                continue
            f = freqs[wi]
            for a, b in zip(seq, seq[1:]):
                p = (a, b)
                pair_counts[p] = pair_counts.get(p, 0) + f
                pair_to_words.setdefault(p, set()).add(wi)

        # Python's heapq is a min-heap: negate count so highest count pops first.
        # Tuple tie-break on pair (a, b) keeps merges deterministic.
        heap: list[tuple[int, tuple[int, int]]] = [
            (-count, pair) for pair, count in pair_counts.items() if count >= min_pair_freq
        ]
        heapq.heapify(heap)

        num_merges = vocab_size - base_size
        iterator = range(num_merges)
        if verbose:
            iterator = tqdm(iterator, desc="Training NOVA BPE", unit="merge")

        next_id = base_size
        for _ in iterator:
            # 3. Pop top non-stale pair from lazy max-heap.
            best_pair: tuple[int, int] | None = None
            best_count = 0
            while heap:
                neg_c, candidate = heapq.heappop(heap)
                current = pair_counts.get(candidate, 0)
                if current == -neg_c and current >= min_pair_freq:
                    best_pair = candidate
                    best_count = current
                    break

            if best_pair is None:
                if verbose:
                    print(f"Stopped early at vocab_size={self.vocab_size} (no pair >= {min_pair_freq}).")
                break

            # 4. Register merge rule and token bytes.
            new_id = next_id
            next_id += 1
            self.merges[best_pair] = new_id
            self.token_bytes[new_id] = (
                self.token_bytes[best_pair[0]] + self.token_bytes[best_pair[1]]
            )

            # 5. Snapshot affected word indices before mutating inverted index.
            affected = list(pair_to_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)
            dirty_pairs: set[tuple[int, int]] = set()

            for wi in affected:
                old_seq = words[wi]
                new_seq = _merge_seq(old_seq, best_pair, new_id)
                if new_seq == old_seq:
                    continue

                f = freqs[wi]
                old_pairs = list(zip(old_seq, old_seq[1:]))
                new_pairs = list(zip(new_seq, new_seq[1:]))

                for p in old_pairs:
                    if p != best_pair:
                        pair_counts[p] = pair_counts.get(p, 0) - f
                        dirty_pairs.add(p)

                for p in new_pairs:
                    pair_counts[p] = pair_counts.get(p, 0) + f
                    dirty_pairs.add(p)

                old_set = set(old_pairs)
                new_set = set(new_pairs)
                for p in old_set - new_set:
                    wset = pair_to_words.get(p)
                    if wset is not None:
                        wset.discard(wi)
                for p in new_set - old_set:
                    pair_to_words.setdefault(p, set()).add(wi)

                words[wi] = new_seq

            # 6. Clean up depleted pairs and push updated counts onto heap.
            for p in dirty_pairs:
                c = pair_counts.get(p, 0)
                if c <= 0:
                    pair_counts.pop(p, None)
                    pair_to_words.pop(p, None)
                elif c >= min_pair_freq:
                    heapq.heappush(heap, (-c, p))

            if verbose and (new_id - base_size) % 500 == 0:
                tqdm.write(
                    f"  merge {new_id - base_size:>4}/{num_merges} | "
                    f"id={new_id} | count={best_count:,} | "
                    f"token={self.token_bytes[new_id]!r}"
                )

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode("utf-8"))
        # Apply learned merges strictly in training rank order (lowest merged ID first).
        while len(ids) >= 2:
            pairs = set(zip(ids, ids[1:]))
            best_pair = min(pairs, key=lambda p: self.merges.get(p, 10**18))
            if best_pair not in self.merges:
                break
            ids = _merge_seq(ids, best_pair, self.merges[best_pair])
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        if not text:
            return []
        if not allow_special or not self._special_re:
            out: list[int] = []
            for chunk in self._pattern.findall(text):
                out.extend(self._encode_chunk(chunk))
            return out

        out = []
        for part in self._special_re.split(text):
            if not part:
                continue
            if part in self.special_to_id:
                out.append(self.special_to_id[part])
            else:
                for chunk in self._pattern.findall(part):
                    out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids: Iterable[int]) -> str:
        raw = bytearray()
        for tid in ids:
            if tid in self.id_to_special:
                raw.extend(self.id_to_special[tid].encode("utf-8"))
            elif tid in self.token_bytes:
                raw.extend(self.token_bytes[tid])
            else:
                raise ValueError(f"Unknown token ID: {tid}")
        # Join bytes BEFORE decoding UTF-8 so split multi-byte characters reconstruct cleanly.
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        """Save tokenizer contract as portable integer merges (safe for C++/Kotlin/Java)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ordered_merges = sorted(
            ([a, b, new_id] for (a, b), new_id in self.merges.items()),
            key=lambda x: x[2],
        )
        payload = {
            "format": "nova-bpe-v1",
            "vocab_size": self.vocab_size,
            "pattern": self.pattern_str,
            "special_tokens": self.special_tokens,
            "merges": ordered_merges,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NovaBPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(pattern=payload["pattern"], special_tokens=payload["special_tokens"])
        for a, b, new_id in payload["merges"]:
            tok.merges[(a, b)] = new_id
            tok.token_bytes[new_id] = tok.token_bytes[a] + tok.token_bytes[b]
        return tok