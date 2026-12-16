#!/usr/bin/env bash
# Extra analyses of 2026-12-12 (see manifest.extra2_*): CLS+mean pooling, 5 more DermaMNIST-C seeds at k=5/20,
# SSL4EO-S12 frozen features on EuroSAT, then CKA. Paired with the main results (same seeds/subsets).
# Usage: nohup scripts/pipeline_extra2.sh >> pipeline.log 2>&1 &   (OOD_ROOT defaults to the repo root)
set -uo pipefail
cd "$(dirname "$0")/.."
export OOD_ROOT=${OOD_ROOT:-$(pwd)} PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
step() { echo "=== $(date -Is) $*"; rm -f $OOD_ROOT/results/*.lock; }

step extra2_hpsearch; uv run python -m ood_ssl.experiments.runner configs/extra2_hpsearch.jsonl
step extra2_select-hp
uv run python -m ood_ssl.experiments.runner select-hp --manifest configs/extra2_hpsearch.jsonl --only-missing \
  || { echo "extra2 select-hp failed"; exit 1; }
step extra2_main;     uv run python -m ood_ssl.experiments.runner configs/extra2_main.jsonl
step cka;             uv run python scripts/cka.py
step extra2_done
