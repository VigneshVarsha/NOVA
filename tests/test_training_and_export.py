from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from export.export_cross_device import NovaONNXWrapper
from model import NovaConfig, NovaTransformer
from training.train import train


def test_training_loop_two_steps_and_checkpoint_parity(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "ckpt"
    data_dir.mkdir(parents=True)

    # Small synthetic uint16 token streams
    rng = np.random.default_rng(0)
    train_tokens = rng.integers(0, 128, size=1024, dtype=np.uint16)
    val_tokens = rng.integers(0, 128, size=512, dtype=np.uint16)
    train_tokens.tofile(data_dir / "train.bin")
    val_tokens.tofile(data_dir / "val.bin")

    cfg = NovaConfig(
        vocab_size=128,
        context_length=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        ffn_hidden=64,
        dropout=0.0,
        tie_weights=True,
    )

    metrics = train(
        max_steps=2,
        batch_size=4,
        grad_accum=1,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        eval_interval=2,
        eval_iters=2,
        log_interval=1,
        data_dir=data_dir,
        out_dir=out_dir,
        config=cfg,
        device="cpu",
        seed=123,
    )

    assert np.isfinite(metrics["final_train_loss"])
    assert np.isfinite(metrics["final_val_loss"])
    assert (out_dir / "best.pt").exists()
    assert (out_dir / "last.pt").exists()
    assert (out_dir / "loss_curve.png").exists()

    # Checkpoint save/reload parity check
    ckpt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    reloaded = NovaTransformer(NovaConfig(**ckpt["config"]))
    reloaded.load_state_dict(ckpt["model"])
    reloaded.eval()

    last_ckpt = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    last_model = NovaTransformer(NovaConfig(**last_ckpt["config"]))
    last_model.load_state_dict(last_ckpt["model"])
    last_model.eval()

    x = torch.randint(0, cfg.vocab_size, (1, 10))
    with torch.no_grad():
        logits_best, _ = reloaded(x)
        logits_last, _ = last_model(x)
    assert torch.allclose(logits_best, logits_last, atol=1e-6)


def test_exported_onnx_output_shape() -> None:
    onnx_path = Path("export/nova_micro.onnx")
    assert onnx_path.exists(), f"Missing exported ONNX model: {onnx_path}"

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    seq_len = 12
    inp = np.random.randint(0, 4096, size=(1, seq_len), dtype=np.int64)
    logits = sess.run(["logits"], {"input_ids": inp})[0]
    assert logits.shape == (1, seq_len, 4096)
