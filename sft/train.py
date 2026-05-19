"""Supervised fine-tuning on top of the merged continued-pretraining
checkpoint. Uses TRL's SFTTrainer with the base model's native chat
template (Qwen / Gemma / Llama / Mistral).

Run:
    accelerate launch -m sft.train \
        --model checkpoints/merged3 \
        --mix tulu_be_v0 \
        --out checkpoints/sft
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from .data import load_local, load_mix, render


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Continued-pretrained merged checkpoint.")
    ap.add_argument("--mix", default=None, help="Named SFT mix (see sft/mixes.yaml).")
    ap.add_argument("--jsonl", type=Path, default=None, help="Or a local JSONL with chat messages.")
    ap.add_argument("--mixes-yaml", type=Path, default=Path("sft/mixes.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    args = ap.parse_args()

    if not args.mix and not args.jsonl:
        raise SystemExit("provide --mix or --jsonl")

    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    examples = load_local(args.jsonl) if args.jsonl else load_mix(args.mixes_yaml, args.mix)
    if not examples:
        raise SystemExit("no SFT examples loaded")

    texts = [render(e, tok) for e in examples]
    ds = Dataset.from_dict({"text": texts})

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2"
    )

    targs = SFTConfig(
        output_dir=str(args.out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.0,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        save_steps=500,
        save_total_limit=2,
        seed=1337,
        max_seq_length=args.seq_len,
        packing=True,
        dataset_text_field="text",
        report_to=["wandb"] if "WANDB_API_KEY" in os.environ else [],
    )

    trainer = SFTTrainer(model=model, args=targs, train_dataset=ds, tokenizer=tok)
    trainer.train()
    trainer.save_model(str(args.out))
    tok.save_pretrained(args.out)
    print(f"OK -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
