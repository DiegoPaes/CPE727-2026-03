"""Filesystem layout. Everything heavy lives under OOD_ROOT (a RunPod network volume on the pod)."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("OOD_ROOT", Path(__file__).resolve().parents[2]))

DATA = ROOT / "data"                # raw + preprocessed datasets
CACHE = ROOT / "cache"              # HF / torch hub caches
CHECKPOINTS = ROOT / "checkpoints"  # continued-MAE weights
FEATURES = ROOT / "features"        # frozen features: {model}__{dataset}__{split}.npz
RESULTS = ROOT / "results"          # one JSON per run: {run_id}.json
PREDS = RESULTS / "preds"           # test predictions per run: {run_id}.npz
LOGS = ROOT / "logs"

for _p in (DATA, CACHE, CHECKPOINTS, FEATURES, RESULTS, PREDS, LOGS):
    _p.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(CACHE / "hf"))
os.environ.setdefault("TORCH_HOME", str(CACHE / "torch"))
