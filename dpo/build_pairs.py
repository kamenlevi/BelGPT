"""Build DPO preference pairs via RLAIF.

For each prompt:
  - sample two responses (one from our SFT model, one from a stronger
    "teacher" model);
  - have a judge model rank them (or use a fixed heuristic);
  - emit (prompt, chosen, rejected).

Sample 10% for human audit and keep only audited-positive pairs in the
final mix.

Run:
    python -m dpo.build_pairs \
        --prompts data/dpo/prompts.jsonl \
        --sft-model checkpoints/sft \
        --teacher-model meta-llama/Llama-3.1-70B-Instruct \
        --judge-endpoint https://api.openai.com/v1 \
        --out data/dpo/pairs.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _vllm_generate(model_id: str, prompts: list[str], max_new: int = 512) -> list[str]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_id, dtype="bfloat16", trust_remote_code=True)
    sp = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=max_new)
    outs = llm.generate(prompts, sp)
    return [o.outputs[0].text for o in outs]


def _judge(prompt: str, a: str, b: str, endpoint: str | None) -> int:
    """Returns 0 if a > b, 1 otherwise. Falls back to length heuristic
    when no judge endpoint is configured (clearly a weak fallback)."""
    if not endpoint:
        return 0 if len(a) > len(b) else 1
    # Hook your judge here (OpenAI / Anthropic API call).
    raise NotImplementedError("Plug in your judge model call here.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, required=True, help="JSONL with one 'prompt' field per line.")
    ap.add_argument("--sft-model", required=True)
    ap.add_argument("--teacher-model", required=True)
    ap.add_argument("--judge-endpoint", default=os.environ.get("BELGPT_JUDGE_ENDPOINT"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    prompts = [json.loads(line)["prompt"] for line in args.prompts.read_text().splitlines() if line.strip()]
    print(f"Generating from SFT model on {len(prompts)} prompts ...")
    sft_outs = _vllm_generate(args.sft_model, prompts)
    print(f"Generating from teacher model on {len(prompts)} prompts ...")
    teach_outs = _vllm_generate(args.teacher_model, prompts)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as w:
        for p, a, b in zip(prompts, sft_outs, teach_outs, strict=True):
            winner = _judge(p, a, b, args.judge_endpoint)
            chosen, rejected = (a, b) if winner == 0 else (b, a)
            w.write(json.dumps({"prompt": p, "chosen": chosen, "rejected": rejected}, ensure_ascii=False) + "\n")
    print(f"OK -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
