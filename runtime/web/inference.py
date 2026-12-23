from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from runtime.db.nova_db import ROOT_DIR
from tokenizer.bpe import NovaBPETokenizer


MODEL_FILENAME = "nova_micro_int8.onnx"


class NovaInference:
    """Local ONNX Runtime generation using NOVA's exported BPE tokenizer."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        config_path: str | Path | None = None,
    ) -> None:
        export_dir = ROOT_DIR / "export"
        selected_model = Path(model_path) if model_path else export_dir / MODEL_FILENAME
        selected_tokenizer = (
            Path(tokenizer_path) if tokenizer_path else export_dir / "nova_bpe_4k.json"
        )
        selected_config = Path(config_path) if config_path else export_dir / "nova_config.json"
        self.config = json.loads(selected_config.read_text(encoding="utf-8"))
        self.context_length = int(self.config["context_length"])
        model_parts = selected_model.stem.split("_")
        if len(model_parts) >= 3 and model_parts[0] == "nova":
            self.model_name = (
                f"NOVA-{model_parts[1].capitalize()} "
                f"{' '.join(part.upper() for part in model_parts[2:])}"
            )
        else:
            self.model_name = selected_model.stem.replace("_", " ").capitalize()
        self.tokenizer = NovaBPETokenizer.load(selected_tokenizer)
        self.session = ort.InferenceSession(
            str(selected_model),
            providers=["CPUExecutionProvider"],
        )

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int = 40,
    ) -> str:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        ids = self.tokenizer.encode(prompt, allow_special=True)
        if not ids:
            ids = [self.tokenizer.eos_token_id or 0]
        generated: list[int] = []

        for _ in range(max_new_tokens):
            context = np.asarray([ids[-self.context_length :]], dtype=np.int64)
            logits = self.session.run(["logits"], {"input_ids": context})[0][0, -1, :]
            if temperature == 0:
                next_id = int(np.argmax(logits))
            else:
                scaled = logits / temperature
                if 0 < top_k < scaled.shape[0]:
                    indices = np.argpartition(scaled, -top_k)[-top_k:]
                    filtered = np.full_like(scaled, -np.inf)
                    filtered[indices] = scaled[indices]
                    scaled = filtered
                scaled = scaled - np.max(scaled)
                probabilities = np.exp(scaled)
                probabilities /= np.sum(probabilities)
                next_id = int(np.random.choice(len(probabilities), p=probabilities))
            if next_id == self.tokenizer.eos_token_id:
                break
            ids.append(next_id)
            generated.append(next_id)

        return self.tokenizer.decode(generated)
