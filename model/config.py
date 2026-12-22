from __future__ import annotations

from dataclasses import dataclass


@dataclass
class NovaConfig:
    vocab_size: int = 4096
    context_length: int = 256
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    ffn_hidden: int = 704  # multiple of 64 for SwiGLU
    dropout: float = 0.1
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_weights: bool = True

    def __post_init__(self) -> None:
        assert self.d_model % self.n_heads == 0, (
            f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
        )
        head_dim = self.d_model // self.n_heads
        assert head_dim % 2 == 0, (
            f"head_dim ({head_dim}) must be even for RoPE"
        )

    @classmethod
    def mini(cls) -> "NovaConfig":
        """NOVA-Mini preset (~22M-25M params, chat-ready 8k vocab, 512 context)."""
        return cls(
            vocab_size=8192,
            context_length=512,
            d_model=384,
            n_layers=8,
            n_heads=6,
            ffn_hidden=1024,
            dropout=0.1,
            tie_weights=True,
        )
