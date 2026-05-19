"""Tiny CLI for poking at a trained BelGPT checkpoint.

    python -m belgpt.cli --model checkpoints/dpo "Прывітанне, раскажы пра Беларусь"

Without a checkpoint argument, uses Qwen/Qwen2.5-7B-Instruct as a
placeholder so the CLI smoke-tests before you've trained anything.
"""
from __future__ import annotations

import argparse
import sys

DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="*", help="Prompt text. Reads stdin if empty.")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--system", default="Ты — карысны двухмоўны асістэнт, які адказвае на беларускай мове.")
    args = ap.parse_args(argv)

    prompt = " ".join(args.prompt) if args.prompt else sys.stdin.read().strip()
    if not prompt:
        print("error: empty prompt", file=sys.stderr)
        return 2

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": prompt},
    ]
    ids = tok.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True)
    if torch.cuda.is_available():
        ids = ids.to(mdl.device)

    out = mdl.generate(
        ids,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.temperature > 0,
        temperature=args.temperature,
        top_p=args.top_p,
        pad_token_id=tok.eos_token_id,
    )
    print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
