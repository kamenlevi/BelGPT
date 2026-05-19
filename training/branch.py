"""Train a single LoRA branch on one Belarusian data shard.

Designed to run independently per branch (one GPU each, or sequentially
on a single GPU). Reads the JSONL shard, tokenizes + packs into
fixed-length sequences, trains a LoRA adapter, and saves it to --out.

Run:
    accelerate launch -m training.branch \
        --config training/configs/branch_qwen25_7b.yaml \
        --shard data/shards/branch_00.jsonl.gz \
        --out checkpoints/iter1/branch_00

Add `--deepspeed training/ds_zero2.json` for multi-GPU.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import IterableDataset


class PackedShardDataset(IterableDataset):
    """Streams a JSONL[.gz] shard, tokenizes, and packs into fixed-length
    sequences. Documents are joined by the tokenizer's EOS so packing
    doesn't smear loss across unrelated documents."""

    def __init__(self, shard: Path, tokenizer, seq_len: int, sep_token_id: int | None):
        self.shard = shard
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.sep = sep_token_id if sep_token_id is not None else tokenizer.eos_token_id

    def __iter__(self):
        buf: list[int] = []
        opener = gzip.open if self.shard.suffix == ".gz" else open
        with opener(self.shard, "rt", encoding="utf-8") as r:
            for line in r:
                try:
                    text = json.loads(line)["text"]
                except Exception:
                    continue
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                if not ids:
                    continue
                buf.extend(ids)
                buf.append(self.sep)
                while len(buf) >= self.seq_len:
                    chunk = buf[: self.seq_len]
                    buf = buf[self.seq_len :]
                    yield {
                        "input_ids": torch.tensor(chunk, dtype=torch.long),
                        "attention_mask": torch.ones(self.seq_len, dtype=torch.long),
                        "labels": torch.tensor(chunk, dtype=torch.long),
                    }


def _load_cfg(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--shard", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume-from", type=Path, default=None, help="Resume from prior merged checkpoint (M_{iter-1}).")
    args = ap.parse_args()

    cfg = _load_cfg(args.config)
    args.out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    base_id = str(args.resume_from) if args.resume_from else cfg["model"]["base"]
    tok = AutoTokenizer.from_pretrained(base_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_id,
        torch_dtype=getattr(torch, cfg["model"].get("torch_dtype", "bfloat16")),
        attn_implementation=cfg["model"].get("attn_implementation", "sdpa"),
    )

    lora_cfg = cfg.get("lora", {})
    if lora_cfg.get("enabled", True):
        from peft import LoraConfig, get_peft_model

        peft_cfg = LoraConfig(
            r=lora_cfg["r"],
            lora_alpha=lora_cfg["alpha"],
            lora_dropout=lora_cfg["dropout"],
            target_modules=lora_cfg["target_modules"],
            bias=lora_cfg.get("bias", "none"),
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_cfg)
        model.print_trainable_parameters()

    ds = PackedShardDataset(
        shard=args.shard,
        tokenizer=tok,
        seq_len=cfg["data"]["seq_len"],
        sep_token_id=cfg["data"].get("doc_separator_token"),
    )

    train_cfg = cfg["train"]
    optim_cfg = cfg["optim"]
    targs = TrainingArguments(
        output_dir=str(args.out),
        max_steps=train_cfg["max_steps"],
        per_device_train_batch_size=train_cfg["per_device_batch_size"],
        gradient_accumulation_steps=train_cfg["grad_accum_steps"],
        learning_rate=optim_cfg["lr"],
        lr_scheduler_type=optim_cfg["scheduler"],
        warmup_steps=optim_cfg["warmup_steps"],
        weight_decay=optim_cfg["weight_decay"],
        adam_beta1=optim_cfg["betas"][0],
        adam_beta2=optim_cfg["betas"][1],
        adam_epsilon=optim_cfg["eps"],
        max_grad_norm=optim_cfg["grad_clip"],
        optim=optim_cfg["optimizer"],
        bf16=train_cfg["bf16"],
        gradient_checkpointing=train_cfg["gradient_checkpointing"],
        logging_steps=train_cfg["logging_steps"],
        save_steps=train_cfg["save_steps"],
        save_total_limit=train_cfg["save_total_limit"],
        seed=train_cfg["seed"],
        report_to=["wandb"] if "WANDB_API_KEY" in __import__("os").environ else [],
        run_name=args.out.name,
        deepspeed="training/ds_zero2.json" if cfg.get("deepspeed", {}).get("enabled") else None,
    )

    trainer = Trainer(model=model, args=targs, train_dataset=ds, tokenizer=tok)
    trainer.train()
    trainer.save_model(str(args.out))
    tok.save_pretrained(args.out)
    print(f"OK -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
