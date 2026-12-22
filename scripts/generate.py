from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model import NovaConfig, NovaTransformer
from tokenizer.bpe import NovaBPETokenizer


def load_model_and_tokenizer(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    device: str,
) -> tuple[NovaTransformer, NovaBPETokenizer]:
    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    cfg = NovaConfig(**ckpt["config"])
    model = NovaTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = NovaBPETokenizer.load(tokenizer_path)
    return model, tok


def generate_text(
    model: NovaTransformer,
    tok: NovaBPETokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    device: str,
) -> str:
    ids = tok.encode(prompt, allow_special=True)
    if not ids:
        ids = [tok.eos_token_id or 0]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        x,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    gen_ids = out[0].tolist()
    return tok.decode(gen_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with trained NOVA-Micro.")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--tokenizer", default="tokenizer/nova_bpe_4k.json")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, tok = load_model_and_tokenizer(args.checkpoint, args.tokenizer, args.device)
    print(f"Loaded {args.checkpoint} on {args.device} (params={model.count_parameters():,})")

    if args.interactive:
        print("NOVA-Micro interactive mode. Type 'exit' or 'quit' to stop.\n")
        while True:
            try:
                user_prompt = input("Prompt> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if user_prompt.lower() in {"exit", "quit"}:
                break
            if not user_prompt:
                continue
            text = generate_text(
                model,
                tok,
                prompt=user_prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k if args.top_k > 0 else None,
                device=args.device,
            )
            print(f"\n{text}\n")
    else:
        prompt = args.prompt or "Once upon a time, a little dog"
        text = generate_text(
            model,
            tok,
            prompt=prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k if args.top_k > 0 else None,
            device=args.device,
        )
        print(f"=== Prompt: {prompt!r} ===")
        print(text)


if __name__ == "__main__":
    main()
