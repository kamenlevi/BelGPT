"""Extend a base tokenizer's vocabulary with Belarusian tokens.

Pipeline:
 1. Train a small SentencePiece-BPE model on Belarusian corpus (~10k merges).
 2. Diff against the base tokenizer; add tokens that aren't already there.
 3. Expand the base model's input/output embeddings; initialize new rows
    from the mean of their constituent base-token embeddings (Lample et al.).
 4. Save the resulting (tokenizer, model) pair.

Skip this if benchmark.py reports tokens/word < 2.0 on the base.

Run:
    python -m tokenizer.extend \
        --base Qwen/Qwen2.5-7B \
        --corpus data/cleaned/pii \
        --new-tokens 8000 \
        --out tokenizer/artifacts/belgpt-base
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import sentencepiece as spm
import torch
from tqdm import tqdm


def _dump_corpus(corpus_dir: Path, out_txt: Path, max_chars: int = 200_000_000) -> int:
    primary = corpus_dir / "primary" if (corpus_dir / "primary").exists() else corpus_dir
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    n_lines = n_chars = 0
    with out_txt.open("w", encoding="utf-8") as w:
        for src in sorted(primary.rglob("*.jsonl.gz")):
            with gzip.open(src, "rt", encoding="utf-8") as r:
                for line in tqdm(r, desc=f"spm:{src.name}"):
                    try:
                        text = json.loads(line)["text"]
                    except Exception:
                        continue
                    for para in text.splitlines():
                        para = para.strip()
                        if len(para) > 20:
                            w.write(para + "\n")
                            n_lines += 1
                            n_chars += len(para)
                            if n_chars >= max_chars:
                                return n_lines
    return n_lines


def train_spm(corpus_txt: Path, out_prefix: Path, vocab_size: int) -> Path:
    spm.SentencePieceTrainer.Train(
        input=str(corpus_txt),
        model_prefix=str(out_prefix),
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=0.9995,
        normalization_rule_name="nfkc",
        num_threads=8,
        split_digits=True,
        byte_fallback=True,
        max_sentence_length=8192,
    )
    return out_prefix.with_suffix(".model")


def _load_spm_vocab(spm_model: Path) -> list[str]:
    sp = spm.SentencePieceProcessor()
    sp.Load(str(spm_model))
    return [sp.IdToPiece(i) for i in range(sp.GetPieceSize())]


def extend(base_id: str, new_tokens: list[str], out_dir: Path) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_id, use_fast=True)
    existing = set(tok.get_vocab().keys())
    to_add = [t for t in new_tokens if t and t not in existing and not t.startswith("<")]
    added = tok.add_tokens(to_add)
    print(f"Added {added} new tokens (out of {len(new_tokens)} candidates).")

    print(f"Loading base model {base_id} ...")
    model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16)
    old_vocab_size = model.get_input_embeddings().weight.shape[0]
    model.resize_token_embeddings(len(tok))

    # Initialize new rows from the mean of the base tokenizations of each new piece.
    emb_in = model.get_input_embeddings().weight.data
    emb_out = model.get_output_embeddings().weight.data
    with torch.no_grad():
        for tok_str in to_add:
            new_id = tok.convert_tokens_to_ids(tok_str)
            piece = tok_str.replace("▁", " ").lstrip()
            if not piece:
                continue
            base_ids = tok.encode(piece, add_special_tokens=False)
            # Drop ids that are themselves the newly added token to avoid self-reference.
            base_ids = [i for i in base_ids if i < old_vocab_size]
            if not base_ids:
                continue
            emb_in[new_id] = emb_in[base_ids].mean(dim=0)
            if emb_out.shape[0] == emb_in.shape[0]:
                emb_out[new_id] = emb_out[base_ids].mean(dim=0)

    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(out_dir)
    model.save_pretrained(out_dir, safe_serialization=True)
    print(f"Saved extended (tokenizer, model) -> {out_dir}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--new-tokens", type=int, default=8000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    work = args.out / "_spm"
    work.mkdir(parents=True, exist_ok=True)
    corpus_txt = work / "corpus.txt"
    if not corpus_txt.exists() or corpus_txt.stat().st_size == 0:
        _dump_corpus(args.corpus, corpus_txt)

    spm_model = work / "be"
    if not spm_model.with_suffix(".model").exists():
        train_spm(corpus_txt, spm_model, vocab_size=args.new_tokens)

    pieces = _load_spm_vocab(spm_model.with_suffix(".model"))
    extend(args.base, pieces, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
