"""Print token counts per shard using the chosen base tokenizer.

Run:
    python -m data.pipeline.stats --in data/shards [--tokenizer Qwen/Qwen2.5-7B]
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from tqdm import tqdm


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--sample-docs", type=int, default=2000, help="Per-shard sample for token-count estimate.")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    grand_chars = grand_tokens = grand_docs = 0
    for shard in sorted(args.inp.glob("*.jsonl.gz")):
        chars = tokens = docs = 0
        with gzip.open(shard, "rt", encoding="utf-8") as r:
            for i, line in enumerate(tqdm(r, desc=shard.name)):
                doc = json.loads(line)
                docs += 1
                if i >= args.sample_docs:
                    chars += len(doc["text"])
                    continue
                t = tok.encode(doc["text"], add_special_tokens=False)
                tokens += len(t)
                chars += len(doc["text"])
        if docs and tokens:
            ratio = tokens / max(chars, 1)
            est_total = int(chars * ratio)
            print(f"{shard.name}: docs={docs} chars={chars:,} ~tokens={est_total:,}")
            grand_tokens += est_total
        else:
            print(f"{shard.name}: empty")
        grand_docs += docs
        grand_chars += chars
    print(f"\nTOTAL: docs={grand_docs:,} chars={grand_chars:,} ~tokens={grand_tokens:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
