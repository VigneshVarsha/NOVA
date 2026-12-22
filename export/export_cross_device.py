from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from model import NovaConfig, NovaTransformer


class NovaONNXWrapper(nn.Module):
    """Trace-friendly forward wrapper returning only logits."""

    def __init__(self, model: NovaTransformer) -> None:
        super().__init__()
        self.model = model

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(idx, targets=None)
        return logits


def export_model(
    checkpoint_path: str | Path = "checkpoints/best.pt",
    tokenizer_path: str | Path = "tokenizer/nova_bpe_4k.json",
    out_dir: str | Path = "export",
    opset: int = 18,
) -> dict[str, float | str]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    cfg = NovaConfig(**ckpt["config"])
    model = NovaTransformer(cfg).cpu()
    model.load_state_dict(ckpt["model"])
    model.eval()

    wrapper = NovaONNXWrapper(model).eval()

    fp32_path = out_path / "nova_micro.onnx"
    int8_path = out_path / "nova_micro_int8.onnx"
    config_path = out_path / "nova_config.json"
    tok_out_path = out_path / "nova_bpe_4k.json"

    dummy_input = torch.randint(0, cfg.vocab_size, (1, 16), dtype=torch.long)

    # Export ONNX (supports both dynamo=False legacy exporter and opset 18)
    export_kwargs = dict(
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size", 1: "seq_len"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(wrapper, (dummy_input,), str(fp32_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (dummy_input,), str(fp32_path), **export_kwargs)

    # Pre-process graph (removes redundant Cast/identity nodes from RMSNorm) before dynamic INT8 quantization.
    pre_path = out_path / "_nova_micro_pre.onnx"
    quant_pre_process(str(fp32_path), str(pre_path), skip_symbolic_shape=True)
    quantize_dynamic(
        model_input=str(pre_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QInt8,
    )
    pre_path.unlink(missing_ok=True)

    # Save portable config + tokenizer alongside ONNX artifacts
    config_path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    tok_src = Path(tokenizer_path)
    if tok_src.resolve() != tok_out_path.resolve():
        shutil.copy2(tok_src, tok_out_path)

    # Numerical parity check: PyTorch FP32 vs ONNX Runtime FP32
    test_input = torch.randint(0, cfg.vocab_size, (1, 24), dtype=torch.long)
    with torch.no_grad():
        pt_logits = wrapper(test_input).numpy()

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_fp32_logits = sess_fp32.run(["logits"], {"input_ids": test_input.numpy()})[0]
    max_abs_err = float(np.max(np.abs(pt_logits - ort_fp32_logits)))

    # Quick smoke run on INT8 session
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    ort_int8_logits = sess_int8.run(["logits"], {"input_ids": test_input.numpy()})[0]
    int8_max_abs_err = float(np.max(np.abs(pt_logits - ort_int8_logits)))

    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)

    print(f"Exported FP32 ONNX: {fp32_path} ({fp32_mb:.2f} MiB)")
    print(f"Exported INT8 ONNX: {int8_path} ({int8_mb:.2f} MiB)")
    print(f"Saved config:       {config_path}")
    print(f"Copied tokenizer:   {tok_out_path}")
    print(f"FP32 parity max abs error: {max_abs_err:.6e} (shape={ort_fp32_logits.shape})")
    print(f"INT8 max abs error vs FP32: {int8_max_abs_err:.6e} (shape={ort_int8_logits.shape})")

    return {
        "fp32_path": str(fp32_path),
        "int8_path": str(int8_path),
        "fp32_mb": fp32_mb,
        "int8_mb": int8_mb,
        "fp32_max_abs_err": max_abs_err,
        "int8_max_abs_err": int8_max_abs_err,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export NOVA-Micro to ONNX FP32 and INT8.")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--tokenizer", default="tokenizer/nova_bpe_4k.json")
    parser.add_argument("--out-dir", default="export")
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()

    export_model(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        out_dir=args.out_dir,
        opset=args.opset,
    )


if __name__ == "__main__":
    main()
