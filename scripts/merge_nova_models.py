from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from model import NovaConfig, NovaTransformer
from training.train import estimate_loss

# Compatible NOVA-Mini family checkpoints (identical architecture + 8k vocab).
# NOVA-Micro (4k vocab, d=256, L=6) is excluded because different shapes/vocabs cannot be weight-merged.
MERGE_SOURCES: list[tuple[str, float]] = [
    ("checkpoints/mini/best.pt", 0.50),
    ("checkpoints/mini_continued/last.pt", 0.20),
    ("checkpoints/nova_sft/best.pt", 0.30),
]

OUT_PATH = Path("checkpoints/nova_unified/best.pt")


def merge_model_soup(
    sources: list[tuple[str, float]],
    out_path: Path,
) -> tuple[NovaConfig, dict[str, torch.Tensor]]:
    total_w = sum(w for _, w in sources)
    if not math.isclose(total_w, 1.0, rel_tol=1e-6):
        raise ValueError(f"Merge weights must sum to 1.0, got {total_w}")

    base_cfg: dict | None = None
    merged_state: dict[str, torch.Tensor] = {}

    for path_str, weight in sources:
        p = Path(path_str)
        if not p.exists():
            raise FileNotFoundError(f"Missing checkpoint: {p}")
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        sd = ckpt["model"]

        if base_cfg is None:
            base_cfg = cfg
            for k, v in sd.items():
                merged_state[k] = v.float() * weight
        else:
            for field in ("vocab_size", "context_length", "d_model", "n_layers", "n_heads", "ffn_hidden"):
                if cfg.get(field) != base_cfg.get(field):
                    raise ValueError(
                        f"Incompatible config field {field!r} in {p}: "
                        f"{cfg.get(field)} != {base_cfg.get(field)}"
                    )
            if set(sd.keys()) != set(merged_state.keys()):
                raise ValueError(f"State dict key mismatch in {p}")
            for k, v in sd.items():
                merged_state[k].add_(v.float(), alpha=weight)

        print(f"  + {weight:.2f} x {p}")

    assert base_cfg is not None
    final_cfg = NovaConfig(**base_cfg)

    # Preserve exact weight tying between token embedding and LM head.
    if final_cfg.tie_weights and "tok_emb.weight" in merged_state and "lm_head.weight" in merged_state:
        merged_state["lm_head.weight"] = merged_state["tok_emb.weight"]

    # Cast back to float32 cleanly.
    final_state = {k: v.to(torch.float32) for k, v in merged_state.items()}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": final_state,
            "config": asdict(final_cfg),
            "merge_sources": sources,
            "merge_method": "linear_model_soup",
        },
        out_path,
    )
    print(f"\nSaved unified model soup to {out_path}")
    return final_cfg, final_state


def main() -> None:
    print("Merging compatible NOVA-Mini family checkpoints (Model Soup):")
    cfg, state = merge_model_soup(MERGE_SOURCES, OUT_PATH)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_data = np.memmap("data/processed_mini/train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap("data/processed_mini/val.bin", dtype=np.uint16, mode="r")

    print(f"\nEvaluating validation loss on {device} (eval_iters=40, batch_size=16)...")
    model_names = [
        ("mini/best.pt", "checkpoints/mini/best.pt"),
        ("mini_continued/last.pt", "checkpoints/mini_continued/last.pt"),
        ("nova_sft/best.pt", "checkpoints/nova_sft/best.pt"),
        ("nova_unified/best.pt", str(OUT_PATH)),
    ]
    torch.manual_seed(42)
    for label, ckpt_path in model_names:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        m = NovaTransformer(NovaConfig(**ckpt["config"])).to(device)
        m.load_state_dict(ckpt["model"])
        m.eval()
        torch.manual_seed(42)  # exact same validation batches for fair comparison
        losses = estimate_loss(m, train_data, val_data, batch_size=16, eval_iters=40, device=device)
        v = losses["val"]
        print(f"  {label:<24} | val_loss={v:.4f} | ppl={math.exp(min(v, 20.0)):.2f}")


if __name__ == "__main__":
    main()
