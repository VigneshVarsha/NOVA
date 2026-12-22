from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset


SOURCES = [
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2"),
    ("HuggingFaceTB/smollm-corpus", "fineweb-edu-deduplicated"),
    ("HuggingFaceFW/fineweb-edu", "sample-10BT"),
]


def stream_corpus(target_mb: float, out_path: Path) -> None:
    target_bytes = int(target_mb * 1024 * 1024)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written_bytes = 0
    doc_count = 0
    sample_preview: list[str] = []
    delimiter = "\n<|endoftext|>\n"
    delimiter_bytes = delimiter.encode("utf-8")

    # Try preferred educational sources in order, stopping once target_bytes is reached.
    # For smollm-corpus, take up to half from cosmopedia-v2 and half from fineweb-edu-deduplicated
    # if both succeed, giving a nice mix of textbook-style and web-educational prose.
    with out_path.open("wb") as f:
        for idx, (repo, subset) in enumerate(SOURCES):
            if written_bytes >= target_bytes:
                break
            # Allow first source up to 50% of budget when trying both smollm-corpus subsets
            source_cap = target_bytes // 2 if (idx == 0 and written_bytes == 0) else target_bytes
            print(f"Streaming from {repo} ({subset}) ...")
            try:
                ds = load_dataset(repo, subset, split="train", streaming=True)
                source_docs = 0
                for row in ds:
                    text = row.get("text", "")
                    if not isinstance(text, str):
                        continue
                    text = text.strip()
                    if len(text) < 200:
                        continue
                    encoded = text.encode("utf-8")
                    f.write(encoded)
                    f.write(delimiter_bytes)
                    written_bytes += len(encoded) + len(delimiter_bytes)
                    doc_count += 1
                    source_docs += 1

                    if len(sample_preview) < 2:
                        first_line = text.splitlines()[0].strip()[:200]
                        sample_preview.append(first_line)

                    if source_docs % 500 == 0:
                        print(
                            f"  [{subset}] docs={source_docs:,} | "
                            f"total={written_bytes / (1024 * 1024):.2f} MiB"
                        )

                    if written_bytes >= source_cap:
                        break
                print(
                    f"Finished {repo} ({subset}): {source_docs:,} docs | "
                    f"total={written_bytes / (1024 * 1024):.2f} MiB"
                )
            except Exception as exc:
                print(f"  WARNING: Failed {repo} ({subset}): {exc}")
                continue

    if written_bytes < target_bytes * 0.25:
        raise RuntimeError(
            f"Downloaded only {written_bytes / (1024 * 1024):.2f} MiB, well below target {target_mb} MiB."
        )

    tinystories_path = Path("data/raw/TinyStoriesV2-GPT4-valid.txt")
    ts_mb = tinystories_path.stat().st_size / (1024 * 1024) if tinystories_path.exists() else 0.0

    print("\n=== Corpus Summary ===")
    print(f"Educational corpus: {out_path} ({written_bytes / (1024 * 1024):.2f} MiB, {doc_count:,} docs)")
    print(f"TinyStories paired: {tinystories_path} ({ts_mb:.2f} MiB)")
    print(f"Combined raw size:  {(written_bytes / (1024 * 1024)) + ts_mb:.2f} MiB")
    print("\nSample preview:")
    for i, line in enumerate(sample_preview, start=1):
        print(f"  {i}. {line}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream educational text for NOVA-Mini.")
    parser.add_argument("--target-mb", type=float, default=60.0)
    parser.add_argument("--output", default="data/raw/mini_edu.txt")
    args = parser.parse_args()
    stream_corpus(target_mb=args.target_mb, out_path=Path(args.output))


if __name__ == "__main__":
    main()
