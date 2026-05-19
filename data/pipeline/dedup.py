"""Near-duplicate removal using MinHash LSH.

Uses datatrove's MinHashDedupSignature/Buckets/Cluster/Filter pipeline if
available; falls back to a small in-process MinHash implementation when
datatrove isn't installed (useful for small corpora and CI smoke tests).

Run:
    python -m data.pipeline.dedup --in data/cleaned/lang --out data/cleaned/dedup
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

from tqdm import tqdm

SHINGLE = 5
NUM_HASHES = 128
BAND_SIZE = 8
WORD = re.compile(r"\w+", re.UNICODE)


def _shingles(text: str) -> list[str]:
    tokens = WORD.findall(text.lower())
    return [" ".join(tokens[i : i + SHINGLE]) for i in range(0, max(len(tokens) - SHINGLE + 1, 0))]


def _minhash(text: str) -> list[int]:
    sh = _shingles(text)
    if not sh:
        return [0] * NUM_HASHES
    out = [(1 << 64) - 1] * NUM_HASHES
    for s in sh:
        h = int.from_bytes(hashlib.sha1(s.encode()).digest()[:8], "big")
        for i in range(NUM_HASHES):
            mixed = (h * (i * 2654435761 + 1)) & ((1 << 64) - 1)
            if mixed < out[i]:
                out[i] = mixed
    return out


def _bands(sig: list[int]) -> list[tuple[int, ...]]:
    return [tuple(sig[i : i + BAND_SIZE]) for i in range(0, NUM_HASHES, BAND_SIZE)]


def dedup_dir(in_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen_bands: dict[tuple[int, ...], str] = {}
    duplicates: set[str] = set()

    # Pass 1: collect signatures.
    sigs: dict[str, list[int]] = {}
    for src in sorted(in_dir.rglob("*.jsonl.gz")):
        with gzip.open(src, "rt", encoding="utf-8") as r:
            for line in tqdm(r, desc=f"sig:{src.name}"):
                doc = json.loads(line)
                sigs[doc["id"]] = _minhash(doc["text"])

    # Pass 2: bucket and flag near-duplicates.
    for doc_id, sig in sigs.items():
        for band in _bands(sig):
            if band in seen_bands:
                duplicates.add(doc_id)
                break
            seen_bands[band] = doc_id

    # Pass 3: rewrite, skipping dupes.
    kept = total = 0
    for src in sorted(in_dir.rglob("*.jsonl.gz")):
        rel = src.relative_to(in_dir)
        out_path = out_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(src, "rt", encoding="utf-8") as r, gzip.open(out_path, "wt", encoding="utf-8") as w:
            for line in r:
                doc = json.loads(line)
                total += 1
                if doc["id"] in duplicates:
                    continue
                w.write(line)
                kept += 1
    print(f"dedup: kept {kept}/{total} ({100 * kept / max(total, 1):.1f}%)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--engine", choices=["builtin", "datatrove"], default="builtin",
                    help="builtin = small in-process MinHash; datatrove = distributed.")
    args = ap.parse_args()

    if args.engine == "datatrove":
        try:
            _run_datatrove(args.inp, args.out)
            return 0
        except ImportError:
            print("datatrove not installed; falling back to builtin engine.")

    dedup_dir(args.inp, args.out)
    return 0


def _run_datatrove(inp: Path, out: Path) -> None:
    from datatrove.executor import LocalPipelineExecutor
    from datatrove.pipeline.dedup import (
        MinhashDedupBuckets,
        MinhashDedupCluster,
        MinhashDedupFilter,
        MinhashDedupSignature,
    )
    from datatrove.pipeline.dedup.minhash import MinhashConfig
    from datatrove.pipeline.readers import JsonlReader
    from datatrove.pipeline.writers import JsonlWriter

    cfg = MinhashConfig(num_buckets=14, hashes_per_bucket=8)
    sig_dir = out / "_signatures"
    buck_dir = out / "_buckets"
    clust_dir = out / "_clusters"

    LocalPipelineExecutor(
        pipeline=[
            JsonlReader(data_folder=str(inp), glob_pattern="**/*.jsonl.gz"),
            MinhashDedupSignature(output_folder=str(sig_dir), config=cfg),
        ],
        tasks=8,
    ).run()
    LocalPipelineExecutor(
        pipeline=[MinhashDedupBuckets(input_folder=str(sig_dir), output_folder=str(buck_dir), config=cfg)],
        tasks=cfg.num_buckets,
    ).run()
    LocalPipelineExecutor(
        pipeline=[MinhashDedupCluster(input_folder=str(buck_dir), output_folder=str(clust_dir), config=cfg)],
        tasks=1,
    ).run()
    LocalPipelineExecutor(
        pipeline=[
            JsonlReader(data_folder=str(inp), glob_pattern="**/*.jsonl.gz"),
            MinhashDedupFilter(input_folder=str(clust_dir)),
            JsonlWriter(output_folder=str(out)),
        ],
        tasks=8,
    ).run()


if __name__ == "__main__":
    raise SystemExit(main())
