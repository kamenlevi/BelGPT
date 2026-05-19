"""SFT dataset loaders for BelGPT.

Loads from two sources:
 1. Local JSONL with messages-format records:
        {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
 2. HuggingFace mixes listed in sft/mixes.yaml (use `--mix tulu_be_v0`).

Templating is delegated to tokenizer.apply_chat_template so each base
model gets its own correct chat format (Qwen, Gemma, Llama, ...).
"""
from __future__ import annotations

import gzip
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class ChatExample:
    messages: list[dict]
    source: str


def _iter_jsonl(path: Path) -> Iterable[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as r:
        for line in r:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def load_local(jsonl: Path) -> list[ChatExample]:
    out = []
    for row in _iter_jsonl(jsonl):
        msgs = row.get("messages")
        if not msgs:
            # support {prompt, response} → 2-turn chat
            prompt, response = row.get("prompt"), row.get("response") or row.get("completion")
            if prompt and response:
                msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
        if msgs:
            out.append(ChatExample(messages=msgs, source=str(jsonl.name)))
    return out


def load_mix(mix_yaml: Path, name: str) -> list[ChatExample]:
    from datasets import load_dataset

    cfg = yaml.safe_load(mix_yaml.read_text())
    spec = next((m for m in cfg["mixes"] if m["name"] == name), None)
    if spec is None:
        raise SystemExit(f"unknown mix '{name}'; available: {[m['name'] for m in cfg['mixes']]}")

    all_examples: list[ChatExample] = []
    for src in spec["sources"]:
        ds = load_dataset(src["name"], src.get("config"), split=src.get("split", "train"))
        for row in ds:
            msgs = row.get(src["field"]) if src["field"] in row else None
            if msgs:
                all_examples.append(ChatExample(messages=msgs, source=src["name"]))
    return all_examples


def render(example: ChatExample, tokenizer) -> str:
    return tokenizer.apply_chat_template(example.messages, tokenize=False, add_generation_prompt=False)
