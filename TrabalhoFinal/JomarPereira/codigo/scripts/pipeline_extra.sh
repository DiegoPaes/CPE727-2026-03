#!/usr/bin/env bash
# DINO/DINOv2 fine-tuning, added after the main pipeline (same seeds/subsets -> paired with main results).
# Waits for scripts/pipeline.sh to finish; appends to the same pipeline.log.
# Usage: nohup scripts/pipeline_extra.sh >> pipeline.log 2>&1 &   (OOD_ROOT defaults to the repo root)
set -uo pipefail
cd "$(dirname "$0")/.."
export OOD_ROOT=${OOD_ROOT:-$(pwd)} PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
while pgrep -f "scripts/pipeline.sh" >/dev/null; do sleep 30; done
step() { echo "=== $(date -Is) $*"; rm -f $OOD_ROOT/results/*.lock; }

step extra_hpsearch; uv run python -m ood_ssl.experiments.runner configs/extra_hpsearch.jsonl
step extra_select-hp
uv run python -m ood_ssl.experiments.runner select-hp --manifest configs/extra_hpsearch.jsonl --only-missing \
  || { echo "extra select-hp failed"; exit 1; }
step extra_main;     uv run python -m ood_ssl.experiments.runner configs/extra_main.jsonl
step extra_done
