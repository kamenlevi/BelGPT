"""Lightweight PII redaction: emails, phone numbers, IP addresses,
credit-card-like sequences. Belarusian-text-aware (keeps Cyrillic
intact). Not a substitute for a real PII model — calibrate before
release.

Run:
    python -m data.pipeline.pii_scrub --in data/cleaned/ppl --out data/cleaned/pii
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path

from tqdm import tqdm

EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE = re.compile(r"\+?\d[\d \-()]{7,}\d")
IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
CC = re.compile(r"\b(?:\d[ \-]?){13,19}\b")

REPLACEMENTS = (
    (EMAIL, "<EMAIL>"),
    (CC, "<CARD>"),
    (PHONE, "<PHONE>"),
    (IP, "<IP>"),
)


def scrub(text: str) -> tuple[str, int]:
    redactions = 0
    for pat, tok in REPLACEMENTS:
        text, n = pat.subn(tok, text)
        redactions += n
    return text, redactions


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    total_red = 0
    for src in sorted(args.inp.rglob("*.jsonl.gz")):
        rel = src.relative_to(args.inp)
        out_path = args.out / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(src, "rt", encoding="utf-8") as r, gzip.open(out_path, "wt", encoding="utf-8") as w:
            for line in tqdm(r, desc=f"pii:{src.name}"):
                doc = json.loads(line)
                doc["text"], n = scrub(doc["text"])
                total_red += n
                w.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"pii_scrub: total redactions = {total_red}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
