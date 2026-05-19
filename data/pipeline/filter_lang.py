"""Drop documents whose detected language is not Belarusian (for primary
shards) or that look like noise. Uses fastText lid.176.

Run:
    python -m data.pipeline.filter_lang --in data/raw --out data/cleaned/lang
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import urllib.request
from pathlib import Path

LID_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
LID_PATH = Path(os.environ.get("FASTTEXT_LID", "tokenizer/artifacts/lid.176.bin"))

PRIMARY_LANG = "be"
MIN_CHARS = 200
MIN_LANG_CONF = 0.70


def ensure_lid_model() -> None:
    if LID_PATH.exists():
        return
    LID_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading fastText lid.176 to {LID_PATH} ...")
    urllib.request.urlretrieve(LID_URL, LID_PATH)


def detect(model, text: str) -> tuple[str, float]:
    # fastText doesn't accept newlines in predict input.
    label, prob = model.predict(text.replace("\n", " ")[:1000], k=1)
    return label[0].removeprefix("__label__"), float(prob[0])


def process_file(model, in_path: Path, out_path: Path, *, require_lang: str | None) -> tuple[int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kept = total = 0
    with gzip.open(in_path, "rt", encoding="utf-8") as r, gzip.open(out_path, "wt", encoding="utf-8") as w:
        for line in r:
            total += 1
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = doc.get("text", "")
            if len(text) < MIN_CHARS:
                continue
            lang, conf = detect(model, text)
            doc["meta"] = {**doc.get("meta", {}), "lid": lang, "lid_conf": conf}
            if require_lang and (lang != require_lang or conf < MIN_LANG_CONF):
                continue
            w.write(json.dumps(doc, ensure_ascii=False) + "\n")
            kept += 1
    return kept, total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ensure_lid_model()
    import fasttext

    model = fasttext.load_model(str(LID_PATH))

    for stage_dir in args.inp.iterdir():
        if not stage_dir.is_dir():
            continue
        # primary -> require lang=be; replay -> keep whatever LID says but still drop noise.
        require = PRIMARY_LANG if stage_dir.name == "primary" else None
        for src in stage_dir.glob("*.jsonl.gz"):
            out = args.out / stage_dir.name / src.name
            if out.exists():
                continue
            kept, total = process_file(model, src, out, require_lang=require)
            print(f"{src.name}: kept {kept}/{total} ({100 * kept / max(total, 1):.1f}%) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
