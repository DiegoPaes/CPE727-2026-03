#!/usr/bin/env bash
# Whole experiment, in priority order. Resumable: re-running skips finished runs.
# Usage: nohup scripts/pipeline.sh >> pipeline.log 2>&1 &   (OOD_ROOT defaults to the repo root)
set -uo pipefail
cd "$(dirname "$0")/.."
export OOD_ROOT=${OOD_ROOT:-$(pwd)} PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
MAE_HOURS=${MAE_HOURS:-2}
step() { echo "=== $(date -Is) $*"; rm -f $OOD_ROOT/results/*.lock; }  # single runner: stale locks are from killed runs

step throughput;   uv run python scripts/throughput.py | tee $OOD_ROOT/logs/throughput.txt
step hpsearch;     uv run python -m ood_ssl.experiments.runner configs/hpsearch.jsonl
if [ ! -f "${OOD_BEST_HP:-configs/best_hp.json}" ]; then  # frozen once chosen
  step select-hp; uv run python -m ood_ssl.experiments.runner select-hp || { echo "select-hp failed"; exit 1; }
fi
for ds in eurosat dermamnist_c; do
  if [ ! -f $OOD_ROOT/checkpoints/mae_cont__$ds.pt ]; then
    step mae_continue $ds; uv run python -m ood_ssl.models.mae_continue --dataset $ds --hours $MAE_HOURS
  fi
done
step main;         uv run python -m ood_ssl.experiments.runner configs/main.jsonl
step done
