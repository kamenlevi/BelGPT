"""Train a 5-gram KenLM on clean Belarusian text (Wikipedia by default).

The resulting .arpa is used by ppl_filter.py to drop high-perplexity web
documents. KenLM must be installed and on PATH; pip install kenlm gives
you the Python bindings but you still need the lmplz CLI from
https://github.com/kpu/kenlm.

Run:
    python -m data.pipeline.train_kenlm --wiki be --out data/kenlm/be.arpa
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

from tqdm import tqdm

ORDER = 5


def dump_corpus(jsonl_glob: list[Path], out_txt: Path) -> int:
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_txt.open("w", encoding="utf-8") as w:
        for src in jsonl_glob:
            opener = gzip.open if src.suffix == ".gz" else open
            with opener(src, "rt", encoding="utf-8") as r:
                for line in tqdm(r, desc=f"corpus:{src.name}"):
                    try:
                        text = json.loads(line)["text"]
                    except Exception:
                        continue
                    for para in text.splitlines():
                        para = para.strip()
                        if len(para) > 20:
                            w.write(para + "\n")
                            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki", default="be", help="Lang code; expects data/raw/primary/wikipedia_{wiki}.jsonl.gz")
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="Optional extra clean corpora.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if not shutil.which("lmplz"):
        print("ERROR: 'lmplz' (KenLM) not on PATH. Build from https://github.com/kpu/kenlm and add bin/ to PATH.", file=sys.stderr)
        return 2

    wiki = Path("data/raw/primary") / f"wikipedia_{args.wiki}.jsonl.gz"
    sources = [wiki, *args.extra]
    sources = [s for s in sources if s.exists()]
    if not sources:
        print(f"ERROR: no input found ({wiki} missing). Run `make data` first.", file=sys.stderr)
        return 2

    tmp_txt = args.out.with_suffix(".corpus.txt")
    lines = dump_corpus(sources, tmp_txt)
    print(f"Wrote {lines} lines to {tmp_txt}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["lmplz", "-o", str(ORDER), "--text", str(tmp_txt), "--arpa", str(args.out), "--discount_fallback"]
    print(f"+ {' '.join(cmd)}")
    subprocess.check_call(cmd)
    print(f"OK -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
