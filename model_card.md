# BelGPT model card

> Fill in the bracketed values during the actual training run. This file
> is the public artifact that ships with the released weights — its
> purpose is to be honest about every choice we made, fixing the
> transparency gap we called out in bgGPT.

## Identity

- **Name:** BelGPT
- **Version:** v0.1
- **Base model:** [Qwen/Qwen2.5-7B] (Apache-2.0)
- **Parameter count:** [~7.6 B]
- **Languages:** Belarusian (primary), Russian (replay), English (replay)
- **License (weights):** inherits base — Apache-2.0
- **License (code):** Apache-2.0
- **Authors:** [list]
- **Contact:** [email or issue tracker]

## Intended use

- Belarusian chat, summarization, translation (be↔ru, be↔en).
- Classroom and research use.

Out of scope:

- Safety-critical advice (medical, legal, financial) without expert review.
- High-stakes decisions without human-in-the-loop.

## Training data

| Source | Approx tokens | License | Pipeline stage |
|---|---|---|---|
| be.wikipedia (latest dump) | [~150 M] | CC-BY-SA-4.0 | clean → dedup |
| OSCAR-2301 `be` | [~400 M] | OSCAR terms | lang-id → dedup → PPL |
| mC4 `be` | [~1.2 B] | ODC-BY | lang-id → dedup → PPL |
| CulturaX `be` | [~2.5 B] | mixed | lang-id → dedup → PPL |
| Custom CC-be extraction | [~3 B] | per CC | full pipeline |
| BelarusianGLUE train splits | [~5 M] | per dataset | clean only |
| UD_Belarusian-HSE | [~0.2 M] | CC-BY-NC-SA | clean only |
| Tatoeba `be` | [~0.5 M] | CC-BY-2.0 FR | clean only |
| English replay (FineWeb-edu sample) | [~1 B] | ODC-BY | sample only |
| Russian replay (CulturaX `ru` sample) | [~0.5 B] | mixed | sample only |
| Code replay (StarCoder2 sample) | [~0.3 B] | per source | sample only |
| **Total** | **[~9.5 B]** | | |

Full breakdown machine-readable in `data/sources.yaml`.

## Training recipe

### Continued pre-training (BAM)

- **Branches per iteration:** 4
- **BAM iterations:** 3
- **Per-branch steps:** 2000
- **Sequence length:** 4096
- **Per-branch effective batch:** 1 M tokens (BS 64 × 4096 / grad-acc as needed)
- **Optimizer:** AdamW (β1 0.9, β2 0.95, ε 1e-8, wd 0.1)
- **LR schedule:** cosine, peak 1e-4, end 1e-5, 200-step linear warmup
- **Precision:** BF16 + FlashAttention-2
- **Parallelism:** LoRA r=64 α=128, target = all linear; DeepSpeed ZeRO-2
- **Replay mix per branch:** 75% Belarusian shard / 15% English / 10% Russian
- **Merge:** TIES + DARE via mergekit, density 0.7, weight 1.0 per branch

### SFT

- **Data:** [10–30 k] native Belarusian instructions + filtered MT'd Tulu / OpenAssistant.
- **Steps:** 1 epoch, packing on, BS 32, LR 5e-6 cosine, 3 epochs early-stop on dev.

### DPO

- **Pairs:** [5–10 k] preference pairs (RLAIF + 10% human-audited).
- **β:** 0.1, LR 5e-7, 1 epoch.

## Evaluation

| Benchmark | Type | BelGPT v0.1 | Base (Qwen2.5-7B-IT) | Δ |
|---|---|---|---|---|
| BelarusianGLUE (avg) | native | [TBD] | [TBD] | [TBD] |
| UD_Belarusian-HSE (LAS) | native | [TBD] | [TBD] | [TBD] |
| MMLU-be (translated) | MT | [TBD] | [TBD] | [TBD] |
| HellaSwag-be (translated) | MT | [TBD] | [TBD] | [TBD] |
| ARC-Challenge-be (translated) | MT | [TBD] | [TBD] | [TBD] |
| English MMLU (forgetting check) | base | [TBD] | [TBD] | [TBD] |
| Belarusian chat (200-prompt, human) | native | [TBD]% win | reference | — |

## Compute & cost

- **GPUs:** [N × H100 80GB], [provider]
- **Total GPU-hours:** [TBD]
- **Estimated CO2:** [TBD] kg ([calculator])

## Limitations

- Belarusian web data is small; expect weaker world-knowledge than the base
  has in English.
- DPO data is partly RLAIF — biases of the judge model can propagate.
- No vision / audio modality.
- Tarashkievica vs. Narkamauka orthography balance follows the corpus
  composition (mostly Narkamauka). Tarashkievica fluency is weaker.

## How to cite

```bibtex
@misc{belgpt2026,
  title  = {BelGPT: A Belarusian-first LLM via BAM continued pretraining},
  author = {[authors]},
  year   = {2026},
  url    = {https://huggingface.co/[org]/BelGPT-Qwen-2.5-7B-IT-v0.1}
}
```
