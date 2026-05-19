"""Direct Preference Optimization on top of the SFT model.

Expects a JSONL with one row per preference pair:
    {"prompt": "...",
     "chosen": "...",
     "rejected": "..."}

The trainer applies the model's chat template internally; provide raw
content strings for prompt/chosen/rejected (single-turn) or pre-rendered
strings if you need multi-turn.

Run:
    accelerate launch -m dpo.train \
        --model checkpoints/sft \
        --pairs data/dpo/pairs.jsonl \
        --out checkpoints/dpo
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path

import torch


def _load_pairs(path: Path):
    from datasets import Dataset

    rows: list[dict] = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as r:
        for line in r:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "prompt" in row and "chosen" in row and "rejected" in row:
                rows.append(row)
    if not rows:
        raise SystemExit(f"no DPO pairs found in {path}")
    return Dataset.from_list(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="SFT checkpoint.")
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-7)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-prompt-len", type=int, default=1024)
    ap.add_argument("--max-len", type=int, default=2048)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    )
    ref = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    )

    ds = _load_pairs(args.pairs)

    targs = DPOConfig(
        output_dir=str(args.out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.0,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_steps=500,
        save_total_limit=2,
        seed=1337,
        beta=args.beta,
        max_prompt_length=args.max_prompt_len,
        max_length=args.max_len,
        report_to=["wandb"] if "WANDB_API_KEY" in os.environ else [],
    )

    trainer = DPOTrainer(model=model, ref_model=ref, args=targs, train_dataset=ds, tokenizer=tok)
    trainer.train()
    trainer.save_model(str(args.out))
    tok.save_pretrained(args.out)
    print(f"OK -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
