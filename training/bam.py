"""BAM orchestrator: branch -> merge -> (optional) re-branch.

`--phase branches`  trains all branches sequentially (single-host) or
                    prints SLURM commands for multi-host execution.
`--phase merge`     runs mergekit on existing branches.
`--phase all`       does both.

For multi-host parallelism, prefer launching the printed branch
commands across nodes from your scheduler (Slurm/K8s/Ray).

Run:
    python -m training.bam --phase all \
        --base Qwen/Qwen2.5-7B --data data/shards \
        --iter 1 --branches 4 --out checkpoints
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path


def _branch_paths(out_root: Path, it: int, k: int) -> list[Path]:
    return [out_root / f"iter{it}" / f"branch_{b:02d}" for b in range(k)]


def _shard_path(data: Path, b: int) -> Path:
    return data / f"branch_{b:02d}.jsonl.gz"


def run_branches(args) -> int:
    cmds: list[list[str]] = []
    prior = args.resume_from
    for b in range(args.branches):
        shard = _shard_path(args.data, b)
        if not shard.exists():
            print(f"ERROR: missing shard {shard}", file=sys.stderr)
            return 2
        out_path = _branch_paths(args.out, args.iter, args.branches)[b]
        cmd = [
            "accelerate", "launch", "-m", "training.branch",
            "--config", str(args.config),
            "--shard", str(shard),
            "--out", str(out_path),
        ]
        if prior is not None:
            cmd += ["--resume-from", str(prior)]
        cmds.append(cmd)

    if args.dry_run:
        for c in cmds:
            print(shlex.join(c))
        return 0

    for c in cmds:
        print(f"+ {shlex.join(c)}")
        subprocess.check_call(c)
    return 0


def run_merge(args) -> int:
    branches = _branch_paths(args.out, args.iter, args.branches)
    missing = [b for b in branches if not b.exists()]
    if missing:
        print(f"ERROR: missing branches: {missing}", file=sys.stderr)
        return 2
    merged = args.out / f"merged{args.iter}"
    cmd = [
        sys.executable, "-m", "training.merge",
        "--base", args.base,
        "--branch-paths", *map(str, branches),
        "--method", args.merge_method,
        "--out", str(merged),
    ]
    print(f"+ {shlex.join(cmd)}")
    subprocess.check_call(cmd)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["branches", "merge", "all"], required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--data", type=Path, default=Path("data/shards"))
    ap.add_argument("--iter", type=int, default=1)
    ap.add_argument("--branches", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path("checkpoints"))
    ap.add_argument("--config", type=Path, default=Path("training/configs/branch_qwen25_7b.yaml"))
    ap.add_argument("--merge-method", default="ties", choices=["ties", "dare_ties", "linear", "model_stock"])
    ap.add_argument("--resume-from", type=Path, default=None, help="Path to merged checkpoint M_{iter-1}.")
    ap.add_argument("--dry-run", action="store_true", help="Just print the commands.")
    args = ap.parse_args()

    if args.phase in ("branches", "all"):
        rc = run_branches(args)
        if rc != 0:
            return rc
    if args.phase in ("merge", "all"):
        rc = run_merge(args)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
