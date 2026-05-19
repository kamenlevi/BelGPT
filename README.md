# BelGPT

A Belarusian-first large language model built by continued pre-training an
open foundation model (default: Qwen-2.5-7B, Apache-2.0) on a curated
Belarusian corpus, using a Branch-and-Merge style continual-learning
procedure with LoRA branches and `mergekit`-based TIES+DARE merging.

The recipe is a 2026 evolution of INSAIT's [bgGPT](https://arxiv.org/abs/2412.10893),
adapted for Belarusian. See `model_card.md` for the design rationale and
`/root/.claude/plans/research-the-exact-way-ticklish-pearl.md` for the
full research write-up.

## Why this repo exists

Belarusian is under-served by current LLMs:

- Token efficiency: most tokenizers split Belarusian words into 2–3× more
  tokens than English.
- Knowledge: Wikipedia + curated literature exist, but web data in `be`
  is small (a few GB after dedup).
- Cultural fluency: existing Russian-heavy models default to Russian when
  the prompt is ambiguous.

We address all three with a single pipeline.

## Pipeline at a glance

```
data sources       →  data/pipeline   →  cleaned shards
                                          │
tokenizer (extend) ←─── tokenizer/extend ─┤
                                          ▼
                                   training/branch  (k LoRA branches)
                                          │
                                   training/merge   (TIES + DARE)  ◄─┐
                                          │                          │
                                          └──── BAM iterations ──────┘
                                          ▼
                                       sft/train
                                          ▼
                                       dpo/train
                                          ▼
                                       eval/run_be_eval
                                          ▼
                                       HF release
```

## What needs your hands

This repo is the **runnable codebase**. The following steps need real
infrastructure or credentials that only you can provide:

| Step | What you have to do |
|---|---|
| GPU training (Phase 3–4) | Rent H100s on RunPod / Lambda / Together / a SLURM cluster you control. Estimate: 500–1500 H100-hours, ≈ $2k–$8k spot. |
| HuggingFace push | `huggingface-cli login` with a write token in the run environment. |
| Weights & Biases logging | `wandb login` (optional, `WANDB_MODE=disabled` works). |
| CommonCrawl pull | Free, but bandwidth- and storage-heavy. Use a machine with ≥ 2 TB temp disk. |
| Native instruction data | Recruit Belarusian-speaking annotators (Wikipedia community, journalists, students). 5–20k prompts is the realistic target. |

Everything else (data filtering, tokenizer fitting, training driver,
merge driver, SFT/DPO scripts, eval harness, model card) is in this repo
and runnable.

## Quick start

```bash
# 1. install (Python 3.11+, CUDA 12.x for training)
pip install -e ".[data,train,eval]"

# 2. fetch + clean Belarusian data
make data

# 3. (optional) extend tokenizer for Belarusian
make tokenizer

# 4. one BAM iteration (4 branches → merge)
make bam ITER=1

# 5. SFT + DPO
make sft
make dpo

# 6. evaluate
make eval
```

Each `make` target prints the exact command it runs so you can copy it
into a SLURM script.

## Hardware

Designed for 1–8× H100 80GB. Defaults are tuned for a single H100 with
LoRA (`r=64`); switch to `training/configs/branch_full.yaml` for
full-parameter training on 8× H100.

## Layout

```
data/         data sources + cleaning pipeline (uses datatrove)
tokenizer/    tokens/word benchmark + SentencePiece extension utility
training/     LoRA branch trainer + mergekit driver + BAM orchestrator
sft/          supervised fine-tuning (TRL SFTTrainer)
dpo/          preference optimization (TRL DPOTrainer)
eval/         BelarusianGLUE + UD-be + translated lm-eval-harness tasks
belgpt/       CLI for trying the trained model end-to-end
```

## License

Code: Apache-2.0. Model weights inherit the base model's license
(Apache-2.0 if base = Qwen-2.5-7B, Gemma terms if base = Gemma-3).

Training data: each source carries its own license; see `data/sources.yaml`.
