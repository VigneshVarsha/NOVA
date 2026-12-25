from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from model import NovaConfig, NovaTransformer
from tokenizer.bpe import NovaBPETokenizer


def load_sft_examples(
    jsonl_path: Path,
    tok: NovaBPETokenizer,
    max_len: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    samples: list[tuple[torch.Tensor, torch.Tensor]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt_text = (
            f"<|system|>{row['system']}<|endoftext|>\n"
            f"<|user|>{row['user']}<|endoftext|>\n"
            f"<|assistant|>"
        )
        answer_text = f"{row['assistant']}<|eos|>"

        prompt_ids = tok.encode(prompt_text, allow_special=True)
        answer_ids = tok.encode(answer_text, allow_special=True)
        full_ids = (prompt_ids + answer_ids)[:max_len]

        if len(full_ids) < 2 or len(prompt_ids) >= len(full_ids):
            continue

        x = torch.tensor(full_ids[:-1], dtype=torch.long)
        y = torch.tensor(full_ids[1:], dtype=torch.long)

        # Mask prompt tokens with -100 so loss trains ONLY on the assistant reply.
        mask_len = max(0, len(prompt_ids) - 1)
        y[:mask_len] = -100
        samples.append((x, y))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill/SFT NOVA-Mini on Ollama JSONL data.")
    parser.add_argument("--data", default="data/distill/nova_sft.jsonl")
    parser.add_argument("--base-ckpt", default="checkpoints/mini/best.pt")
    parser.add_argument("--tokenizer", default="tokenizer/nova_bpe_8k.json")
    parser.add_argument("--out-ckpt", default="checkpoints/nova_sft/best.pt")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = NovaBPETokenizer.load(args.tokenizer)
    ckpt = torch.load(args.base_ckpt, map_location=device, weights_only=False)
    cfg = NovaConfig(**ckpt["config"])

    model = NovaTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.train()

    samples = load_sft_examples(Path(args.data), tok, max_len=cfg.context_length)
    if not samples:
        raise RuntimeError(f"No valid SFT samples found in {args.data}")

    print(f"SFT training NOVA-Mini on {len(samples)} examples | device={device}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for x, y in samples:
            x = x.unsqueeze(0).to(device)
            y = y.unsqueeze(0).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits, _ = model(x)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    y.view(-1),
                    ignore_index=-100,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
        print(f"Epoch {epoch}/{args.epochs} | avg_sft_loss={total_loss / len(samples):.4f}")

    out_path = Path(args.out_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": asdict(cfg)}, out_path)
    print(f"Saved distilled NOVA checkpoint to {out_path}")


if __name__ == "__main__":
    main()
