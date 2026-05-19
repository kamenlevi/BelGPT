"""Build per-branch training shards with the right primary/replay mix.

Each BAM branch sees a different slice of Belarusian primary data plus a
shared replay sample, so branches diverge during training but anchor on
the same English/Russian/code memory.

Default mix (matches model_card.md):
    75% Belarusian primary (branch-specific slice)
    15% English replay
    10% Russian replay
     0–5% code replay (folded into English share)

Run:
    python -m data.pipeline.combine --in data/cleaned/pii --branches 4 --out data/shards
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from pathlib import Path

from tqdm import tqdm

MIX = {"primary": 0.75, "replay_en": 0.15, "replay_ru": 0.10}


def _hash_bucket(doc_id: str, k: int) -> int:
    h = hashlib.md5(doc_id.encode()).digest()
    return int.from_bytes(h[:4], "big") % k


def _collect(in_root: Path, stage: str) -> list[Path]:
    return sorted((in_root / stage).rglob("*.jsonl.gz")) if (in_root / stage).exists() else []


def _stream(paths: list[Path]):
    for p in paths:
        with gzip.open(p, "rt", encoding="utf-8") as r:
            for line in r:
                try:
                    yield json.loads(line)
                except Exception:
                    continue


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--branches", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    primary = _collect(args.inp, "primary")
    replay = _collect(args.inp, "replay")

    if not primary:
        print(f"ERROR: no primary data under {args.inp}/primary")
        return 2

    # Split replay sources by id keyword.
    replay_en = [p for p in replay if any(k in p.name for k in ("fineweb", "starcoder", "the_stack"))]
    replay_ru = [p for p in replay if "ru" in p.name.lower() or "culturax_ru" in p.name]
    replay_other = [p for p in replay if p not in replay_en and p not in replay_ru]
    replay_en.extend(replay_other)  # fold leftovers into the English bucket

    writers = []
    for b in range(args.branches):
        out = args.out / f"branch_{b:02d}.jsonl.gz"
        writers.append(gzip.open(out, "wt", encoding="utf-8"))

    # Pass 1: primary is partitioned across branches by hash.
    n_primary = [0] * args.branches
    for doc in tqdm(_stream(primary), desc="primary"):
        b = _hash_bucket(doc["id"], args.branches)
        writers[b].write(json.dumps(doc, ensure_ascii=False) + "\n")
        n_primary[b] += 1

    # Pass 2: replay is broadcast — every branch sees the same replay docs (shuffled).
    replay_docs = list(_stream(replay_en + replay_ru))
    rng.shuffle(replay_docs)
    target_en = int(sum(n_primary) / args.branches / MIX["primary"] * MIX["replay_en"])
    target_ru = int(sum(n_primary) / args.branches / MIX["primary"] * MIX["replay_ru"])
    pool_en = [d for d in replay_docs if d["source"] != "culturax_ru_sample"]
    pool_ru = [d for d in replay_docs if d["source"] == "culturax_ru_sample"]
    for b in range(args.branches):
        for d in pool_en[:target_en]:
            writers[b].write(json.dumps(d, ensure_ascii=False) + "\n")
        for d in pool_ru[:target_ru]:
            writers[b].write(json.dumps(d, ensure_ascii=False) + "\n")

    for w in writers:
        w.close()

    for b in range(args.branches):
        print(f"branch_{b:02d}: {n_primary[b]} primary + {target_en} en + {target_ru} ru replay")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
