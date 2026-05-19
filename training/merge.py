"""Merge N LoRA-trained branches into a single base+delta checkpoint
using mergekit (TIES + DARE by default).

Two modes:
 1. LoRA branches: first merge each LoRA into a fp16/bf16 base via
    `peft`, then merge those bases with mergekit.
 2. Full-FT branches: feed them straight into mergekit.

Run:
    python -m training.merge \
        --base Qwen/Qwen2.5-7B \
        --branch-paths checkpoints/iter1/branch_00 ... branch_0N \
        --out checkpoints/merged1
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


def lora_to_full(base: str, lora_dir: Path, out_dir: Path) -> Path:
    """Merge a LoRA adapter into the base, returning a self-contained checkpoint."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"  - materializing LoRA {lora_dir} into full weights ...")
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, lora_dir)
    model = model.merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return out_dir


def _is_lora(ckpt: Path) -> bool:
    return (ckpt / "adapter_config.json").exists()


def build_mergekit_config(base: str, branches: list[Path], template: Path, out_yaml: Path) -> Path:
    cfg = yaml.safe_load(template.read_text())
    cfg["base_model"] = base
    cfg["models"] = [
        {"model": str(b), "parameters": {"weight": 1.0, "density": 0.7}}
        for b in branches
    ]
    out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out_yaml


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--branch-paths", nargs="+", required=True, type=Path)
    ap.add_argument("--template", type=Path, default=Path("training/configs/merge_ties_dare.yaml"))
    ap.add_argument("--method", choices=["ties", "dare_ties", "linear", "model_stock"], default="ties")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scratch", type=Path, default=None, help="Where to materialize LoRA->full checkpoints.")
    args = ap.parse_args()

    if shutil.which("mergekit-yaml") is None:
        print("ERROR: 'mergekit-yaml' CLI not found. Install via: pip install 'mergekit @ git+https://github.com/arcee-ai/mergekit'", file=sys.stderr)
        return 2

    scratch = args.scratch or Path(tempfile.mkdtemp(prefix="belgpt-merge-"))
    scratch.mkdir(parents=True, exist_ok=True)

    full_branches: list[Path] = []
    for b in args.branch_paths:
        if _is_lora(b):
            full = scratch / f"full_{b.name}"
            if not full.exists():
                lora_to_full(args.base, b, full)
            full_branches.append(full)
        else:
            full_branches.append(b)

    cfg_yaml = scratch / "merge.yaml"
    build_mergekit_config(args.base, full_branches, args.template, cfg_yaml)
    # Patch in non-default method by overriding merge_method in the YAML if requested.
    if args.method != "ties":
        cfg = yaml.safe_load(cfg_yaml.read_text())
        cfg["merge_method"] = args.method
        cfg_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False))

    args.out.mkdir(parents=True, exist_ok=True)
    cmd = ["mergekit-yaml", str(cfg_yaml), str(args.out), "--cuda", "--allow-crimes", "--copy-tokenizer"]
    print(f"+ {' '.join(cmd)}")
    subprocess.check_call(cmd)
    print(f"OK -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
