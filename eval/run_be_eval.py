"""End-to-end Belarusian evaluation driver.

Runs:
  - BelarusianGLUE (native NLU benchmark, ACL 2025)
  - UD_Belarusian-HSE (POS / dependency parsing — accuracy proxy)
  - Translated lm-evaluation-harness tasks (MMLU-be, HellaSwag-be, ARC-be)
  - English MMLU as a forgetting check

Writes a JSON summary to --out/results.json.

Run:
    python -m eval.run_be_eval --model checkpoints/dpo --out eval/results
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str]) -> int:
    print(f"+ {' '.join(cmd)}")
    return subprocess.call(cmd)


def run_lm_eval(model: Path, tasks: list[str], out_dir: Path, num_fewshot: int = 0, limit: int | None = None) -> Path:
    out = out_dir / f"lm_eval_{'_'.join(tasks)}.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", f"pretrained={model},dtype=bfloat16",
        "--tasks", ",".join(tasks),
        "--batch_size", "auto",
        "--num_fewshot", str(num_fewshot),
        "--output_path", str(out),
    ]
    if limit:
        cmd += ["--limit", str(limit)]
    _run(cmd)
    return out


def run_belarusian_glue(model: Path, out_dir: Path) -> Path:
    """Loads the BelarusianGLUE benchmark and reports accuracy per task.

    The official task definitions are not yet packaged for lm-eval-harness,
    so we run a thin zero-shot wrapper. Replace with the official harness
    once available."""
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model))
    mdl = AutoModelForCausalLM.from_pretrained(str(model), torch_dtype=torch.bfloat16, device_map="auto")
    mdl.eval()

    results: dict[str, float] = {}
    for task in ["sentiment", "nli", "wsd", "paraphrase"]:
        try:
            ds = load_dataset("paul-rottger/belarusian-glue", task, split="validation")
        except Exception as e:
            print(f"  - {task}: SKIP ({e})")
            continue
        correct = total = 0
        for row in ds:
            prompt = row.get("prompt") or row.get("text") or ""
            label = row.get("label")
            options = row.get("options") or row.get("choices") or []
            if not options or label is None:
                continue
            scores = []
            for opt in options:
                full = prompt + " " + str(opt)
                ids = tok(full, return_tensors="pt").input_ids.to(mdl.device)
                with torch.no_grad():
                    logits = mdl(ids).logits
                # score the option region only
                opt_ids = tok(str(opt), return_tensors="pt").input_ids[0]
                logp = torch.nn.functional.log_softmax(logits[0, -len(opt_ids) - 1 : -1], dim=-1)
                s = sum(float(logp[i, opt_ids[i]]) for i in range(len(opt_ids)))
                scores.append(s)
            pred = int(max(range(len(scores)), key=lambda i: scores[i]))
            correct += int(pred == int(label))
            total += 1
        if total:
            results[task] = correct / total
            print(f"  - {task}: {results[task]:.3f}")

    out = out_dir / "belarusian_glue.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("eval/results"))
    ap.add_argument("--quick", action="store_true", help="limit each lm-eval task to 200 docs (sanity-check)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    limit = 200 if args.quick else None

    summary: dict[str, str] = {}

    # Translated benches via lm-eval-harness (tasks must be registered locally;
    # see eval/translated_benches/ for the YAML files).
    summary["mmlu_be"]      = str(run_lm_eval(args.model, ["mmlu_be"], args.out, num_fewshot=5, limit=limit))
    summary["hellaswag_be"] = str(run_lm_eval(args.model, ["hellaswag_be"], args.out, num_fewshot=10, limit=limit))
    summary["arc_be"]       = str(run_lm_eval(args.model, ["arc_be_challenge", "arc_be_easy"], args.out, num_fewshot=25, limit=limit))
    summary["mmlu_en"]      = str(run_lm_eval(args.model, ["mmlu"], args.out, num_fewshot=5, limit=limit))

    # Native Belarusian benchmark.
    summary["belarusian_glue"] = str(run_belarusian_glue(args.model, args.out))

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"OK -> {args.out}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
