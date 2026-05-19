#!/usr/bin/env bash
# Push a trained checkpoint to HuggingFace Hub.
#
# Requires: `huggingface-cli login` already done in this shell with a
# write token. The repo is created if missing.
#
# Usage:
#   scripts/release_to_hf.sh checkpoints/dpo belgpt/BelGPT-Qwen-2.5-7B-IT-v0.1

set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <local-checkpoint-dir> <hf-repo-id>" >&2
  exit 2
fi

CKPT="$1"
REPO="$2"

if [[ ! -d "$CKPT" ]]; then
  echo "ERROR: $CKPT does not exist" >&2
  exit 2
fi

if ! command -v huggingface-cli >/dev/null; then
  echo "ERROR: huggingface-cli not installed. pip install huggingface_hub[cli]" >&2
  exit 2
fi

# Copy the model card into the checkpoint dir before upload so it shows on HF.
cp model_card.md "$CKPT/README.md"

echo "+ huggingface-cli upload $REPO $CKPT --repo-type model"
huggingface-cli upload "$REPO" "$CKPT" --repo-type model
echo "OK: https://huggingface.co/$REPO"
