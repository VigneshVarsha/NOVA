from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import torch

from model import NovaConfig, NovaTransformer
from tokenizer.bpe import NovaBPETokenizer

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[2]
CODER_V2_CKPT = ROOT_DIR / "checkpoints" / "nova_coder_sft_v2" / "best.pt"
CODER_CKPT = ROOT_DIR / "checkpoints" / "nova_coder_sft" / "best.pt"
UNIFIED_CKPT = ROOT_DIR / "checkpoints" / "nova_unified" / "best.pt"
MINI_TOK = ROOT_DIR / "tokenizer" / "nova_bpe_8k.json"

SYSTEM_PROMPT = (
    "You are NOVA, a personal local-first AI assistant created and built by Devarakonda Vignesh Varsha. "
    "Be helpful, concise, and accurate."
)


class NovaCustomChatEngine:
    """Runs our own trained from-scratch 17.3M NOVA-Mini SFT model (zero Ollama, zero cloud)."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
    ) -> None:
        self._explicit_ckpt = Path(checkpoint_path) if checkpoint_path else None
        self._tok_path = Path(tokenizer_path) if tokenizer_path else MINI_TOK
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model: NovaTransformer | None = None
        self._tok: NovaBPETokenizer | None = None
        self._loaded_path: Path | None = None
        self._lock = threading.Lock()

    def resolve_checkpoint(self) -> Path | None:
        if self._explicit_ckpt is not None:
            return self._explicit_ckpt if self._explicit_ckpt.exists() else None
        for p in (CODER_V2_CKPT, CODER_CKPT, UNIFIED_CKPT):
            if p.exists():
                return p
        return None

    def is_available(self) -> bool:
        return self.resolve_checkpoint() is not None and self._tok_path.exists()

    def model_label(self) -> str:
        p = self.resolve_checkpoint()
        if p is None:
            return "NOVA Custom (untrained)"
        if "nova_coder_sft_v2" in p.parts:
            return "NOVA-Coder v2 (17.3M SFT)"
        if "nova_coder_sft" in p.parts:
            return "NOVA-Coder SFT (17.3M)"
        return "NOVA-Unified (17.3M)"

    def _ensure_loaded(self) -> tuple[NovaTransformer, NovaBPETokenizer]:
        with self._lock:
            ckpt_path = self.resolve_checkpoint()
            if ckpt_path is None:
                raise RuntimeError("No custom NOVA-Mini SFT checkpoint found.")
            if self._model is not None and self._loaded_path == ckpt_path and self._tok is not None:
                return self._model, self._tok
            tok = NovaBPETokenizer.load(self._tok_path)
            ckpt = torch.load(ckpt_path, map_location=self._device, weights_only=False)
            cfg = NovaConfig(**ckpt["config"])
            model = NovaTransformer(cfg).to(self._device)
            model.load_state_dict(ckpt["model"])
            model.eval()
            self._model = model
            self._tok = tok
            self._loaded_path = ckpt_path
            logger.info("Loaded custom NOVA checkpoint %s on %s", ckpt_path, self._device)
            return model, tok

    @torch.no_grad()
    def generate_reply(
        self,
        user_prompt: str,
        max_new_tokens: int = 180,
        temperature: float = 0.5,
        top_k: int = 32,
        repetition_penalty: float = 1.18,
    ) -> dict[str, Any]:
        model, tok = self._ensure_loaded()
        prompt_text = (
            f"<|system|>{SYSTEM_PROMPT}<|endoftext|>\n"
            f"<|user|>{user_prompt.strip()}<|endoftext|>\n"
            f"<|assistant|>"
        )
        ids = tok.encode(prompt_text, allow_special=True)
        stop_ids = {
            tid
            for tid in (
                tok.special_to_id.get("<|eos|>"),
                tok.special_to_id.get("<|endoftext|>"),
            )
            if tid is not None
        }
        x = torch.tensor([ids[-model.config.context_length :]], dtype=torch.long, device=self._device)
        generated: list[int] = []

        for _ in range(max_new_tokens):
            idx_cond = x[:, -model.config.context_length :]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :].clone()

            # Apply repetition penalty on recently generated tokens to prevent loops.
            if repetition_penalty > 1.0 and generated:
                seen = set(generated[-64:])
                for tid in seen:
                    val = logits[0, tid]
                    logits[0, tid] = val / repetition_penalty if val > 0 else val * repetition_penalty

            if temperature <= 0.0:
                next_id = int(torch.argmax(logits, dim=-1).item())
            else:
                scaled = logits / temperature
                if top_k > 0:
                    vals, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                    scaled[scaled < vals[:, [-1]]] = -float("inf")
                probs = torch.softmax(scaled, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())
            if next_id in stop_ids:
                break
            generated.append(next_id)
            x = torch.cat((x, torch.tensor([[next_id]], dtype=torch.long, device=self._device)), dim=1)

        text = tok.decode(generated).strip()
        if not text:
            text = "I am still learning this topic. Try rephrasing your question or switch to **4B Standalone** mode for deeper answers."
        return {"reply": text, "model": self.model_label()}
