from __future__ import annotations

import argparse
import contextlib
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import NovaConfig, NovaTransformer


def get_batch(
    data: np.memmap | np.ndarray,
    batch_size: int,
    block_size: int,
    device: str | torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (x, y) token sequences from a 1D uint16 array."""
    max_start = len(data) - block_size - 1
    if max_start <= 0:
        raise ValueError(
            f"Dataset length ({len(data)}) is too small for context_length ({block_size})."
        )
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack(
        [torch.from_numpy(np.asarray(data[i : i + block_size], dtype=np.int64)) for i in ix]
    )
    y = torch.stack(
        [torch.from_numpy(np.asarray(data[i + 1 : i + 1 + block_size], dtype=np.int64)) for i in ix]
    )
    if str(device).startswith("cuda"):
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)
    return x, y


def get_lr(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Cosine learning rate schedule with linear warmup."""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def configure_optimizer(
    model: NovaTransformer,
    lr: float,
    weight_decay: float,
    betas: Tuple[float, float] = (0.9, 0.95),
    device: str | torch.device = "cpu",
) -> torch.optim.AdamW:
    """Create AdamW applying weight decay only to 2D+ parameter tensors."""
    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    use_fused = str(device).startswith("cuda") and torch.cuda.is_available()
    return torch.optim.AdamW(
        optim_groups,
        lr=lr,
        betas=betas,
        fused=use_fused,
    )


def _autocast_ctx(device: str | torch.device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.amp.autocast("cuda", dtype=dtype)
    return contextlib.nullcontext()


@torch.no_grad()
def estimate_loss(
    model: NovaTransformer,
    train_data: np.memmap | np.ndarray,
    val_data: np.memmap | np.ndarray,
    batch_size: int,
    eval_iters: int,
    device: str | torch.device,
) -> Dict[str, float]:
    """Estimate average loss on train and val splits."""
    out: Dict[str, float] = {}
    was_training = model.training
    model.eval()
    block_size = model.config.context_length

    for split, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size, device)
            with _autocast_ctx(device):
                _, loss = model(x, targets=y)
            losses[k] = loss.item()
        out[split] = float(losses.mean().item())

    if was_training:
        model.train()
    return out


def save_checkpoint(
    path: Path,
    model: NovaTransformer,
    optimizer: torch.optim.Optimizer,
    config: NovaConfig,
    step: int,
    val_loss: float,
    best_val_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(config),
            "step": step,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
        },
        path,
    )


def plot_loss_curve(
    train_steps: List[int],
    train_losses: List[float],
    eval_steps: List[int],
    val_losses: List[float],
    out_path: Path,
) -> None:
    plt.figure(figsize=(9, 5))
    if train_steps:
        plt.plot(train_steps, train_losses, label="Train loss", alpha=0.85, linewidth=1.6)
    if eval_steps:
        plt.plot(eval_steps, val_losses, label="Val loss", marker="o", markersize=4, linewidth=2.0)
    plt.xlabel("Step")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("NOVA-Micro Training Curve")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def train(
    max_steps: int = 2500,
    batch_size: int = 32,
    grad_accum: int = 2,
    lr: float = 6e-4,
    min_lr: float = 6e-5,
    warmup_steps: int = 150,
    eval_interval: int = 250,
    eval_iters: int = 50,
    log_interval: int = 100,
    save_every: int = 0,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    data_dir: str | Path = "data/processed",
    out_dir: str | Path = "checkpoints",
    resume: str | Path | None = None,
    config: NovaConfig | None = None,
    device: str | None = None,
    seed: int = 42,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    data_path = Path(data_dir)
    train_bin = data_path / "train.bin"
    val_bin = data_path / "val.bin"
    if not train_bin.exists() or not val_bin.exists():
        raise FileNotFoundError(f"Missing processed binaries in {data_path}")

    train_data = np.memmap(train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_bin, dtype=np.uint16, mode="r")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    start_step = 0
    best_val_loss = float("inf")
    last_val_loss = float("inf")

    if resume is not None:
        ckpt = torch.load(Path(resume), map_location=device, weights_only=False)
        cfg = NovaConfig(**ckpt["config"])
        model = NovaTransformer(cfg).to(device)
        model.load_state_dict(ckpt["model"])
        optimizer = configure_optimizer(model, lr=lr, weight_decay=weight_decay, device=device)
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        last_val_loss = float(ckpt.get("val_loss", float("inf")))
        best_val_loss = float(ckpt.get("best_val_loss", last_val_loss))
        print(
            f"Resumed from {resume} at step {start_step} "
            f"(val_loss={last_val_loss:.4f}, best={best_val_loss:.4f})"
        )
    else:
        cfg = config if config is not None else NovaConfig()
        model = NovaTransformer(cfg).to(device)
        optimizer = configure_optimizer(model, lr=lr, weight_decay=weight_decay, device=device)

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    tokens_per_step = batch_size * grad_accum * cfg.context_length
    print(
        f"Training NOVA-Micro on {device} | params={model.count_parameters():,} | "
        f"batch={batch_size}x{grad_accum} | ctx={cfg.context_length} | "
        f"tokens/step={tokens_per_step:,} | max_steps={max_steps}"
    )

    train_hist_steps: List[int] = []
    train_hist_losses: List[float] = []
    eval_hist_steps: List[int] = []
    eval_hist_losses: List[float] = []

    model.train()
    t_start = time.perf_counter()
    t_window = t_start
    steps_in_window = 0
    last_train_loss = float("nan")

    for step in range(start_step, max_steps):
        cur_lr = get_lr(step, max_steps, max_lr=lr, min_lr=min_lr, warmup_steps=warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(grad_accum):
            x, y = get_batch(train_data, batch_size, cfg.context_length, device)
            with _autocast_ctx(device):
                _, loss = model(x, targets=y)
                scaled_loss = loss / grad_accum
            scaled_loss.backward()
            accum_loss += float(loss.item()) / grad_accum

        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        last_train_loss = accum_loss
        steps_in_window += 1
        step_num = step + 1

        should_eval = (step_num % eval_interval == 0) or (step_num == max_steps)
        should_log = (step_num % log_interval == 0) or (step_num == 1) or should_eval

        val_msg = ""
        if should_eval:
            evals = estimate_loss(model, train_data, val_data, batch_size, eval_iters, device)
            last_val_loss = evals["val"]
            ppl = math.exp(min(last_val_loss, 20.0))
            eval_hist_steps.append(step_num)
            eval_hist_losses.append(last_val_loss)
            val_msg = f" | val_loss={last_val_loss:.4f} (ppl={ppl:.2f})"
            if last_val_loss < best_val_loss:
                best_val_loss = last_val_loss
                save_checkpoint(
                    out_path / "best.pt",
                    model,
                    optimizer,
                    cfg,
                    step_num,
                    last_val_loss,
                    best_val_loss,
                )
                val_msg += " [BEST]"

        if should_log:
            now = time.perf_counter()
            dt = max(1e-6, now - t_window)
            tok_per_s = (steps_in_window * tokens_per_step) / dt
            vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if use_cuda else 0.0
            train_hist_steps.append(step_num)
            train_hist_losses.append(last_train_loss)
            print(
                f"step {step_num:>5}/{max_steps} | train_loss={last_train_loss:.4f}"
                f"{val_msg} | lr={cur_lr:.2e} | tok/s={tok_per_s:,.0f} | vram={vram_mb:.1f} MB"
            )
            t_window = now
            steps_in_window = 0

        if save_every > 0 and step_num % save_every == 0 and step_num < max_steps:
            save_checkpoint(
                out_path / f"step_{step_num}.pt",
                model,
                optimizer,
                cfg,
                step_num,
                last_val_loss,
                best_val_loss,
            )

    total_time = time.perf_counter() - t_start
    save_checkpoint(
        out_path / "last.pt",
        model,
        optimizer,
        cfg,
        max_steps,
        last_val_loss,
        best_val_loss,
    )
    plot_loss_curve(
        train_hist_steps,
        train_hist_losses,
        eval_hist_steps,
        eval_hist_losses,
        out_path / "loss_curve.png",
    )

    final_ppl = math.exp(min(last_val_loss, 20.0)) if math.isfinite(last_val_loss) else float("inf")
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024) if use_cuda else 0.0
    print(
        f"\nTraining complete in {total_time:.1f}s | "
        f"final_train_loss={last_train_loss:.4f} | final_val_loss={last_val_loss:.4f} | "
        f"best_val_loss={best_val_loss:.4f} | ppl={final_ppl:.2f} | peak_vram={peak_vram_mb:.1f} MB"
    )

    return {
        "elapsed_s": total_time,
        "final_train_loss": last_train_loss,
        "final_val_loss": last_val_loss,
        "best_val_loss": best_val_loss,
        "final_ppl": final_ppl,
        "peak_vram_mb": peak_vram_mb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NOVA-Micro from scratch.")
    parser.add_argument("--max-steps", type=int, default=2500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr", type=float, default=6e-5)
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=50)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--config", choices=["micro", "mini"], default="micro")
    parser.add_argument("--save-every", type=int, default=0, help="Optional interval to save step_N.pt checkpoints.")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = NovaConfig.mini() if args.config == "mini" else NovaConfig()

    train(
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        eval_interval=args.eval_interval,
        eval_iters=args.eval_iters,
        log_interval=args.log_interval,
        save_every=args.save_every,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        resume=args.resume,
        config=cfg,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
