"""Measure tokens/word for Belarusian across candidate base tokenizers.

If the chosen base wastes >= 2x tokens vs an ideal Belarusian-trained
SentencePiece, run tokenizer/extend.py to expand the vocabulary.

Run:
    python -m tokenizer.benchmark --base Qwen/Qwen2.5-7B --sample data/cleaned/pii
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path

from rich.console import Console
from rich.table import Table

WORD = re.compile(r"\w+", re.UNICODE)

DEFAULT_BASES = [
    "Qwen/Qwen2.5-7B",
    "meta-llama/Meta-Llama-3.1-8B",
    "google/gemma-2-9b",
    "google/gemma-3-4b-pt",
    "mistralai/Mistral-7B-v0.3",
]


def _read_belarusian(sample_dir: Path, max_chars: int = 2_000_000) -> str:
    primary = sample_dir / "primary" if (sample_dir / "primary").exists() else sample_dir
    out = []
    n = 0
    for p in sorted(primary.rglob("*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as r:
            for line in r:
                try:
                    text = json.loads(line)["text"]
                except Exception:
                    continue
                out.append(text)
                n += len(text)
                if n >= max_chars:
                    return "\n\n".join(out)
    return "\n\n".join(out)


def _measure(tokenizer_id: str, text: str) -> tuple[float, float]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_id)
    n_tokens = len(tok.encode(text, add_special_tokens=False))
    n_words = len(WORD.findall(text))
    n_chars = len(text)
    return n_tokens / max(n_words, 1), n_tokens / max(n_chars, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path, required=True, help="Folder with cleaned Belarusian JSONL shards.")
    ap.add_argument("--base", action="append", default=None, help="Tokenizer id(s) to test (repeatable).")
    args = ap.parse_args()

    bases = args.base or DEFAULT_BASES
    text = _read_belarusian(args.sample)
    if not text:
        print(f"ERROR: no Belarusian text found under {args.sample}")
        return 2

    console = Console()
    table = Table(title=f"Tokens/word on {len(text):,} chars of Belarusian text")
    table.add_column("tokenizer")
    table.add_column("tokens/word", justify="right")
    table.add_column("tokens/char", justify="right")
    table.add_column("verdict")

    for base in bases:
        try:
            tpw, tpc = _measure(base, text)
        except Exception as e:
            table.add_row(base, "—", "—", f"ERR {e}")
            continue
        verdict = "ok" if tpw < 2.0 else "extend recommended"
        table.add_row(base, f"{tpw:.2f}", f"{tpc:.2f}", verdict)
    console.print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
