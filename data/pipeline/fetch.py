"""Fetch raw documents from every source in sources.yaml into JSONL shards.

Each output file is a gzipped JSONL with one record per document:
    {"id": str, "source": str, "text": str, "meta": {...}}

Run:
    python -m data.pipeline.fetch --sources data/sources.yaml --out data/raw

Skips sources marked `license_ok: false` unless --include-gated is passed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm


def _open_writer(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return gzip.open(path, "wt", encoding="utf-8")


def _emit(writer, doc_id: str, source: str, text: str, meta: dict[str, Any] | None = None) -> None:
    if not text or not text.strip():
        return
    writer.write(json.dumps({"id": doc_id, "source": source, "text": text, "meta": meta or {}}, ensure_ascii=False) + "\n")


def fetch_hf(entry: dict, out_path: Path) -> int:
    from datasets import load_dataset

    name = entry["name"]
    config = entry.get("config")
    text_field = entry["text_field"]
    max_docs = entry.get("max_docs")

    streaming = max_docs is not None or "fineweb" in name or "c4" in name or "oscar" in name.lower()
    ds = load_dataset(name, config, split="train", streaming=streaming)

    n = 0
    with _open_writer(out_path) as w:
        for row in tqdm(ds, desc=f"fetch:{entry['id']}"):
            if entry.get("kind") == "hf_lang" and "lang" in entry:
                if row.get("language", row.get("lang")) != entry["lang"]:
                    continue
            text = row.get(text_field)
            if isinstance(text, list):
                text = " ".join(map(str, text))
            _emit(w, doc_id=f"{entry['id']}:{n}", source=entry["id"], text=text or "", meta={k: v for k, v in row.items() if k != text_field and isinstance(v, str | int | float | bool)})
            n += 1
            if max_docs and n >= max_docs:
                break
    return n


def fetch_git(entry: dict, out_path: Path) -> int:
    repo = entry["name"]
    target = out_path.parent / f"_clone_{entry['id']}"
    if not target.exists():
        subprocess.check_call(["git", "clone", "--depth", "1", repo, str(target)])
    n = 0
    with _open_writer(out_path) as w:
        for p in target.rglob("*"):
            if p.suffix.lower() not in {".txt", ".conllu", ".md"}:
                continue
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            _emit(w, doc_id=f"{entry['id']}:{p.name}", source=entry["id"], text=text)
            n += 1
    return n


def fetch_url(entry: dict, out_path: Path) -> int:
    import urllib.request

    url = entry["name"]
    tmp = out_path.parent / f"_dl_{entry['id']}"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    if not tmp.exists():
        urllib.request.urlretrieve(url, tmp)
    # url sources are too varied to parse generically — emit as a single doc.
    with _open_writer(out_path) as w:
        text = tmp.read_text(encoding="utf-8", errors="ignore")
        _emit(w, doc_id=f"{entry['id']}:0", source=entry["id"], text=text)
    return 1


FETCHERS = {"hf": fetch_hf, "hf_lang": fetch_hf, "git": fetch_git, "url": fetch_url}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--include-gated", action="store_true", help="Fetch sources with license_ok=false too (only after you've reviewed each).")
    ap.add_argument("--only", nargs="*", help="Restrict to specific source ids.")
    args = ap.parse_args()

    config = yaml.safe_load(args.sources.read_text())
    entries: list[dict] = []
    for group in ("belarusian_primary", "replay"):
        entries.extend(config.get(group, []))

    for entry in entries:
        if args.only and entry["id"] not in args.only:
            continue
        if not entry.get("license_ok") and not args.include_gated:
            print(f"SKIP {entry['id']}: license_ok=false (pass --include-gated to fetch)", file=sys.stderr)
            continue
        kind = entry["kind"]
        if kind not in FETCHERS:
            print(f"SKIP {entry['id']}: unknown kind={kind}", file=sys.stderr)
            continue
        out_path = args.out / entry["stage"] / f"{entry['id']}.jsonl.gz"
        if out_path.exists():
            print(f"OK   {entry['id']}: already fetched -> {out_path}")
            continue
        try:
            n = FETCHERS[kind](entry, out_path)
            print(f"OK   {entry['id']}: {n} docs -> {out_path}")
        except Exception as e:
            print(f"FAIL {entry['id']}: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
