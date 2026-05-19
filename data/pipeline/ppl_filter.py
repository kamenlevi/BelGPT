"""Drop documents whose Belarusian KenLM perplexity is way above the
Wikipedia baseline. This kills SEO spam, machine-translation garbage,
and OCR noise that survives language-ID filtering.

Run:
    python -m data.pipeline.ppl_filter --in data/cleaned/dedup --kenlm data/kenlm/be.arpa --out data/cleaned/ppl
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from pathlib import Path

from tqdm import tqdm

# Empirically Wikipedia PPL on `be` lands ~150–500. Web tail is up to ~5000.
# Pick a cutoff at 1500 by default; ablate per corpus.
DEFAULT_MAX_PPL = 1500.0
SENT = re.compile(r"(?<=[.!?])\s+")


def _doc_ppl(model, text: str) -> float:
    sents = [s for s in SENT.split(text) if len(s) > 10][:64]
    if not sents:
        return float("inf")
    total_logp = 0.0
    total_tokens = 0
    for s in sents:
        # KenLM scores log10 prob; convert to natural log.
        logp = model.score(s, bos=True, eos=True)
        total_logp += logp
        total_tokens += len(s.split()) + 1
    if total_tokens == 0:
        return float("inf")
    nll = -total_logp / total_tokens
    return math.pow(10, nll)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kenlm", type=Path, required=True)
    ap.add_argument("--max-ppl", type=float, default=DEFAULT_MAX_PPL)
    args = ap.parse_args()

    import kenlm

    model = kenlm.Model(str(args.kenlm))

    kept = total = 0
    for src in sorted(args.inp.rglob("*.jsonl.gz")):
        rel = src.relative_to(args.inp)
        out_path = args.out / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(src, "rt", encoding="utf-8") as r, gzip.open(out_path, "wt", encoding="utf-8") as w:
            for line in tqdm(r, desc=f"ppl:{src.name}"):
                doc = json.loads(line)
                total += 1
                # Only PPL-filter primary (Belarusian). Replay shards skip this stage.
                if "/primary/" in str(src):
                    ppl = _doc_ppl(model, doc["text"])
                    doc["meta"] = {**doc.get("meta", {}), "ppl": round(ppl, 1)}
                    if ppl > args.max_ppl:
                        continue
                w.write(json.dumps(doc, ensure_ascii=False) + "\n")
                kept += 1
    print(f"ppl_filter: kept {kept}/{total} ({100 * kept / max(total, 1):.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
