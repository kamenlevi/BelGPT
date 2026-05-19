# BelGPT pipeline orchestrator.
# Every target prints the underlying command before running it,
# so you can copy-paste into a SLURM batch script.

PYTHON ?= python
BASE_MODEL ?= Qwen/Qwen2.5-7B
DATA_DIR ?= data/shards
CKPT_DIR ?= checkpoints
ITER ?= 1
BRANCHES ?= 4

.PHONY: help install data tokenizer bam branches merge sft dpo eval clean

help:
	@echo "BelGPT pipeline. Targets:"
	@echo "  make install            install python deps (data+train+eval)"
	@echo "  make data               fetch + clean Belarusian data"
	@echo "  make tokenizer          benchmark + (optionally) extend tokenizer"
	@echo "  make bam ITER=1         one BAM iteration: $(BRANCHES) branches -> merge"
	@echo "  make branches ITER=1    train branches only"
	@echo "  make merge ITER=1       merge existing branches"
	@echo "  make sft                supervised fine-tune the merged model"
	@echo "  make dpo                preference optimize the SFT model"
	@echo "  make eval               run BelarusianGLUE + translated benches"
	@echo "  make clean              remove caches (NOT models/data)"

install:
	pip install -e ".[data,train,eval]"

data:
	$(PYTHON) -m data.pipeline.fetch    --sources data/sources.yaml --out data/raw
	$(PYTHON) -m data.pipeline.filter_lang --in data/raw  --out data/cleaned/lang
	$(PYTHON) -m data.pipeline.dedup       --in data/cleaned/lang --out data/cleaned/dedup
	$(PYTHON) -m data.pipeline.train_kenlm --wiki be      --out data/kenlm/be.arpa
	$(PYTHON) -m data.pipeline.ppl_filter  --in data/cleaned/dedup --kenlm data/kenlm/be.arpa --out data/cleaned/ppl
	$(PYTHON) -m data.pipeline.pii_scrub   --in data/cleaned/ppl --out data/cleaned/pii
	$(PYTHON) -m data.pipeline.combine     --in data/cleaned/pii --branches $(BRANCHES) --out $(DATA_DIR)
	$(PYTHON) -m data.pipeline.stats       --in $(DATA_DIR)

tokenizer:
	$(PYTHON) -m tokenizer.benchmark --base $(BASE_MODEL) --sample data/cleaned/pii
	@echo "If tokens/word > 2x baseline, run: python -m tokenizer.extend --base $(BASE_MODEL) --corpus data/cleaned/pii --out tokenizer/artifacts/belgpt-spm"

bam: branches merge

branches:
	$(PYTHON) -m training.bam --phase branches \
		--base $(BASE_MODEL) --data $(DATA_DIR) --iter $(ITER) \
		--branches $(BRANCHES) --out $(CKPT_DIR)/iter$(ITER)

merge:
	$(PYTHON) -m training.bam --phase merge \
		--base $(BASE_MODEL) --iter $(ITER) \
		--branches $(BRANCHES) --in $(CKPT_DIR)/iter$(ITER) --out $(CKPT_DIR)/merged$(ITER)

sft:
	$(PYTHON) -m sft.train --model $(CKPT_DIR)/merged$(ITER) --out $(CKPT_DIR)/sft

dpo:
	$(PYTHON) -m dpo.train --model $(CKPT_DIR)/sft --out $(CKPT_DIR)/dpo

eval:
	$(PYTHON) -m eval.run_be_eval --model $(CKPT_DIR)/dpo --out eval/results

clean:
	rm -rf .ruff_cache .mypy_cache .pytest_cache __pycache__ */__pycache__ */*/__pycache__
