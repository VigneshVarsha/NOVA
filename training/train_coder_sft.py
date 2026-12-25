from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from model import NovaConfig, NovaTransformer
from tokenizer.bpe import NovaBPETokenizer


def load_examples(
    jsonl_path: Path,
    tok: NovaBPETokenizer,
    max_len: int,
) -> list[tuple[list[int], list[int]]]:
    samples: list[tuple[list[int], list[int]]] = []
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
        p_ids = tok.encode(prompt_text, allow_special=True)
        a_ids = tok.encode(answer_text, allow_special=True)
        full = (p_ids + a_ids)[:max_len]
        if len(full) < 4 or len(p_ids) >= len(full) - 2:
            continue
        x = full[:-1]
        y = list(full[1:])
        mask_len = max(0, len(p_ids) - 1)
        for i in range(mask_len):
            y[i] = -100
        samples.append((x, y))
    return samples


def make_batch(
    items: list[tuple[list[int], list[int]]],
    pad_id: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_t = max(len(x) for x, _ in items)
    # Round up to multiple of 8 for tensor-core efficiency on RTX 3050.
    max_t = ((max_t + 7) // 8) * 8
    xs = []
    ys = []
    for x, y in items:
        pad_n = max_t - len(x)
        xs.append(x + [pad_id] * pad_n)
        ys.append(y + [-100] * pad_n)
    return (
        torch.tensor(xs, dtype=torch.long, device=device),
        torch.tensor(ys, dtype=torch.long, device=device),
    )


@torch.no_grad()
def evaluate_sft(
    model: NovaTransformer,
    val_samples: list[tuple[list[int], list[int]]],
    pad_id: int,
    batch_size: int,
    device: str,
) -> float:
    was_training = model.training
    model.eval()
    losses = []
    for i in range(0, min(len(val_samples), 256), batch_size):
        batch = val_samples[i : i + batch_size]
        x, y = make_batch(batch, pad_id, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
        if torch.isfinite(loss):
            losses.append(float(loss.item()))
    if was_training:
        model.train()
    return sum(losses) / max(1, len(losses))


def main() -> None:
    parser = argparse.ArgumentParser(description="Batched assistant-only SFT for NOVA-Mini.")
    parser.add_argument("--data", default="data/distill/nova_coder_sft.jsonl")
    parser.add_argument("--base-ckpt", default="checkpoints/mini_continued/last.pt")
    parser.add_argument("--tokenizer", default="tokenizer/nova_bpe_8k.json")
    parser.add_argument("--out-dir", default="checkpoints/nova_coder_sft")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=2e-5)
    parser.add_argument("--max-minutes", type=float, default=22.0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(42)
    torch.manual_seed(42)

    tok = NovaBPETokenizer.load(args.tokenizer)
    pad_id = tok.special_to_id.get("<|pad|>", 0)

    ckpt = torch.load(args.base_ckpt, map_location=device, weights_only=False)
    cfg = NovaConfig(**ckpt["config"])
    model = NovaTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])

    print(f"Tokenizing {args.data} (ctx={cfg.context_length}) ...")
    all_samples = load_examples(Path(args.data), tok, max_len=cfg.context_length)
    random.shuffle(all_samples)
    val_count = max(64, min(400, len(all_samples) // 20))
    val_samples = all_samples[:val_count]
    train_samples = all_samples[val_count:]
    print(f"Loaded {len(train_samples):,} train / {len(val_samples):,} val SFT examples")

    # Sort-bucket slightly inside epochs? Keep random for robust generalization.
    steps_per_epoch = max(1, math.ceil(len(train_samples) / (args.batch_size * args.grad_accum)))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(60, max(10, total_steps // 15))

    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.05},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=(device == "cuda"),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val = evaluate_sft(model, val_samples, pad_id, args.batch_size, device)
    print(f"Baseline val SFT loss: {best_val:.4f} (ppl={math.exp(min(best_val, 20.0)):.2f})")

    t_start = time.perf_counter()
    deadline = t_start + args.max_minutes * 60.0
    step = 0
    history: list[dict[str, float]] = []
    stop_early = False

    model.train()
    for epoch in range(1, args.epochs + 1):
        random.shuffle(train_samples)
        cursor = 0
        while cursor < len(train_samples):
            if time.perf_counter() >= deadline:
                print(f"Reached time budget ({args.max_minutes:.1f} min); stopping cleanly.")
                stop_early = True
                break

            # Cosine LR schedule with linear warmup
            if step < warmup_steps:
                cur_lr = args.lr * (step + 1) / warmup_steps
            else:
                ratio = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
                cur_lr = args.min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (args.lr - args.min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            micro_done = 0
            for _ in range(args.grad_accum):
                if cursor >= len(train_samples):
                    break
                chunk = train_samples[cursor : cursor + args.batch_size]
                cursor += args.batch_size
                x, y = make_batch(chunk, pad_id, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    logits, _ = model(x)
                    loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        y.view(-1),
                        ignore_index=-100,
                    )
                    scaled = loss / args.grad_accum
                scaled.backward()
                accum_loss += float(loss.item())
                micro_done += 1

            if micro_done == 0:
                break
            avg_loss = accum_loss / micro_done
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1

            if step % 50 == 0 or step == 1:
                vram = torch.cuda.max_memory_allocated() / (1024 * 1024) if device == "cuda" else 0.0
                elapsed = time.perf_counter() - t_start
                print(
                    f"epoch {epoch}/{args.epochs} | step {step:>4}/{total_steps} | "
                    f"train_loss={avg_loss:.4f} | lr={cur_lr:.2e} | vram={vram:.0f} MB | t={elapsed:.0f}s"
                )

            if step % 200 == 0:
                val_loss = evaluate_sft(model, val_samples, pad_id, args.batch_size, device)
                tag = ""
                if val_loss < best_val:
                    best_val = val_loss
                    torch.save(
                        {"model": model.state_dict(), "config": asdict(cfg), "step": step, "val_loss": val_loss},
                        out_dir / "best.pt",
                    )
                    tag = " [BEST]"
                print(f"  -> EVAL step {step}: val_sft_loss={val_loss:.4f} (ppl={math.exp(min(val_loss, 20.0)):.2f}){tag}")
                history.append({"step": step, "train_loss": avg_loss, "val_loss": val_loss})

        if stop_early:
            break

        val_loss = evaluate_sft(model, val_samples, pad_id, args.batch_size, device)
        tag = ""
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {"model": model.state_dict(), "config": asdict(cfg), "step": step, "val_loss": val_loss},
                out_dir / "best.pt",
            )
            tag = " [BEST]"
        print(f"=== End epoch {epoch}: val_sft_loss={val_loss:.4f} (ppl={math.exp(min(val_loss, 20.0)):.2f}){tag} ===")
        history.append({"step": step, "train_loss": avg_loss, "val_loss": val_loss})

    torch.save(
        {"model": model.state_dict(), "config": asdict(cfg), "step": step, "val_loss": best_val},
        out_dir / "last.pt",
    )
    if not (out_dir / "best.pt").exists():
        torch.save(
            {"model": model.state_dict(), "config": asdict(cfg), "step": step, "val_loss": best_val},
            out_dir / "best.pt",
        )
    (out_dir / "metrics.json").write_text(json.dumps({"best_val_loss": best_val, "steps": step, "elapsed_s": round(time.perf_counter() - t_start, 1), "history": history}, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter() - t_start:.1f}s | best_val_sft_loss={best_val:.4f} | saved -> {out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
