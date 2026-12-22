from __future__ import annotations

import torch

from model import NovaConfig, NovaTransformer


def _make_small_config(**overrides) -> NovaConfig:
    defaults = dict(
        vocab_size=256,
        context_length=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        ffn_hidden=128,
        dropout=0.0,
        tie_weights=True,
    )
    defaults.update(overrides)
    return NovaConfig(**defaults)


def test_output_shape_and_finite_loss() -> None:
    cfg = _make_small_config()
    model = NovaTransformer(cfg)
    model.eval()

    x = torch.randint(0, cfg.vocab_size, (4, cfg.context_length))
    y = torch.randint(0, cfg.vocab_size, (4, cfg.context_length))
    logits, loss = model(x, targets=y)

    assert logits.shape == (4, cfg.context_length, cfg.vocab_size)
    assert loss is not None
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_shorter_sequence_length() -> None:
    cfg = _make_small_config(context_length=32)
    model = NovaTransformer(cfg)
    model.eval()

    x = torch.randint(0, cfg.vocab_size, (2, 7))
    logits, loss = model(x)

    assert logits.shape == (2, 7, cfg.vocab_size)
    assert loss is None


def test_causal_masking_property() -> None:
    cfg = _make_small_config(dropout=0.0)
    model = NovaTransformer(cfg)
    model.eval()

    x1 = torch.randint(0, cfg.vocab_size, (2, 12))
    x2 = x1.clone()
    # Mutate token at index 6 and later
    x2[:, 6] = (x2[:, 6] + 1) % cfg.vocab_size
    x2[:, 11] = (x2[:, 11] + 7) % cfg.vocab_size

    logits1, _ = model(x1)
    logits2, _ = model(x2)

    # Positions 0..5 must be completely unaffected by changes at >= 6
    assert torch.allclose(logits1[:, :6, :], logits2[:, :6, :], atol=1e-5, rtol=1e-5)
    # Position 6 itself should reflect the changed input token
    assert not torch.allclose(logits1[:, 6, :], logits2[:, 6, :], atol=1e-5)


def test_weight_tying_shares_tensor() -> None:
    cfg = _make_small_config(tie_weights=True)
    model = NovaTransformer(cfg)
    assert model.lm_head.weight is model.tok_emb.weight
    assert model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()


def test_generate_appends_exact_tokens() -> None:
    cfg = _make_small_config(context_length=16)
    model = NovaTransformer(cfg)
    model.eval()

    prompt = torch.randint(0, cfg.vocab_size, (2, 10))
    out = model.generate(prompt, max_new_tokens=12, temperature=1.0, top_k=16)
    # Crosses context_length (10 + 12 = 22 > 16) to also verify context cropping
    assert out.shape == (2, 22)
    assert torch.equal(out[:, :10], prompt)


def test_backward_produces_nonzero_gradients() -> None:
    cfg = _make_small_config(dropout=0.0)
    model = NovaTransformer(cfg)
    model.train()

    x = torch.randint(0, cfg.vocab_size, (3, 16))
    y = torch.randint(0, cfg.vocab_size, (3, 16))
    _, loss = model(x, targets=y)
    assert loss is not None
    loss.backward()

    for name, param in model.named_parameters():
        assert param.requires_grad
        assert param.grad is not None, f"Missing grad for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"
