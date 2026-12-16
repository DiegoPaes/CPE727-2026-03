"""Builds the run manifest (JSONL). Order = priority: earlier lines run first.

    python -m ood_ssl.experiments.manifest hpsearch > configs/hpsearch.jsonl
    python -m ood_ssl.experiments.manifest main     > configs/main.jsonl
"""
from __future__ import annotations

import itertools
import json
import sys

from ..dataloaders.base import K_REGIMES
from .config import DATASETS, FT_BATCH, FT_STEPS, RunConfig

SEEDS = range(5)
FEATURE_MODELS = ("resnet50_sup", "mae_cont", "mae_in1k", "dino_in1k", "dinov2")
# (model, regul) pairs that are fine-tuned. Agreed cut: no DINO/DINOv2 fine-tuning.
FT_CONFIGS = (
    ("resnet18_scratch", False),
    ("resnet50_sup", False),
    ("resnet50_sup", True),
    ("mae_cont", False),
    ("mae_in1k", False),
)

# Small HP grids, declared before experiments. Head lr; backbone lr = lr * lr_backbone_mult.
FT_GRID = {
    "resnet18_scratch": {"lr": [0.03, 0.1, 0.3], "wd": [5e-4, 5e-5], "lr_backbone_mult": [1.0]},
    "resnet50_sup": {"lr": [0.01, 0.03, 0.1], "wd": [1e-4, 1e-5], "lr_backbone_mult": [0.1]},
    "mae_in1k": {"lr": [3e-4, 1e-3, 3e-3], "wd": [0.05, 0.01], "lr_backbone_mult": [0.1]},
}
# Added 2026-12-11 (time allowed it): DINO/DINOv2 fine-tuning, same AdamW grid as MAE.
EXTRA_FT_CONFIGS = (("dino_in1k", False), ("dinov2", False))
FT_GRID["dino_in1k"] = FT_GRID["mae_in1k"]
FT_GRID["dinov2"] = FT_GRID["mae_in1k"]
# mae_cont reuses the mae_in1k HP (it does not exist when the search runs; declared as a limitation).
HP_SOURCE = {"mae_cont": "mae_in1k"}
LP_GRID = {"C": [0.01, 0.1, 1.0, 10.0]}


def _grid(g: dict) -> list[dict]:
    keys = list(g)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(g[k] for k in keys))]


def hpsearch() -> list[RunConfig]:
    runs = []
    for ds in DATASETS:
        for model in ("resnet50_sup", "mae_in1k", "dino_in1k", "dinov2"):
            for hp in _grid(LP_GRID):
                runs.append(RunConfig(ds, model, "lp", 100, 0, phase="hpsearch", hp=hp))
        for model, regul in FT_CONFIGS:
            if model in HP_SOURCE:
                continue
            for hp in _grid(FT_GRID[model]):
                hp = hp | {"steps": FT_STEPS[100], "batch_size": FT_BATCH}
                runs.append(RunConfig(ds, model, "ft", 100, 0, regul=regul, phase="hpsearch", hp=hp))
    return runs


def main_runs() -> list[RunConfig]:
    """hp is left empty; the runner fills it from configs/best_hp.json at run time."""
    runs = []
    # 1) cheap frozen-feature runs first (cover C2, C3 and the LP column of C1/C4)
    for ds, model, k, seed in itertools.product(DATASETS, FEATURE_MODELS, K_REGIMES, SEEDS):
        runs.append(RunConfig(ds, model, "lp", k, seed))
        runs.append(RunConfig(ds, model, "knn", k, seed))
    # 2) fine-tuning; EuroSAT k=500 goes last (first cut if time runs out)
    ft = []
    for ds, (model, regul), k, seed in itertools.product(DATASETS, FT_CONFIGS, K_REGIMES, SEEDS):
        ft.append(RunConfig(ds, model, "ft", k, seed, regul=regul))
    ft.sort(key=lambda r: (r.dataset == "eurosat" and r.k == 500, r.k, r.seed))
    return runs + ft


def extra_hpsearch() -> list[RunConfig]:
    runs = []
    for ds in DATASETS:
        for model, regul in EXTRA_FT_CONFIGS:
            for hp in _grid(FT_GRID[model]):
                hp = hp | {"steps": FT_STEPS[100], "batch_size": FT_BATCH}
                runs.append(RunConfig(ds, model, "ft", 100, 0, regul=regul, phase="hpsearch", hp=hp))
    return runs


def extra_main() -> list[RunConfig]:
    ft = [RunConfig(ds, model, "ft", k, seed, regul=regul)
          for ds, (model, regul), k, seed in itertools.product(DATASETS, EXTRA_FT_CONFIGS, K_REGIMES, SEEDS)]
    ft.sort(key=lambda r: (r.dataset == "eurosat" and r.k == 500, r.k, r.seed))
    return ft


# Added 2026-12-12, after the main results (declared as extra analyses, not part of the pre-registered protocol):
#  a) robustness check of the frozen-feature pooling: DINO/DINOv2 with [CLS ; mean patch] (as in the DINOv2 paper)
#  b) 5 more seeds (5..9) for DermaMNIST-C at k=5 and k=20, where the 5-seed CIs of C1 were wide
#  c) optional SSL4EO-S12 ResNet-50 MoCo (Sentinel-2 RGB), EuroSAT only, frozen features only
CM_MODELS = ("dino_in1k_cm", "dinov2_cm")
EXTRA_SEEDS = range(5, 10)


def extra2_hpsearch() -> list[RunConfig]:
    runs = [RunConfig(ds, model, "lp", 100, 0, phase="hpsearch", hp=hp)
            for ds in DATASETS for model in CM_MODELS for hp in _grid(LP_GRID)]
    runs += [RunConfig("eurosat", "ssl4eo_moco", "lp", 100, 0, phase="hpsearch", hp=hp) for hp in _grid(LP_GRID)]
    return runs


def extra2_main() -> list[RunConfig]:
    runs = []
    for ds, model, k, seed in itertools.product(DATASETS, CM_MODELS, K_REGIMES, SEEDS):
        runs += [RunConfig(ds, model, "lp", k, seed), RunConfig(ds, model, "knn", k, seed)]
    for k, seed in itertools.product(K_REGIMES, SEEDS):
        runs += [RunConfig("eurosat", "ssl4eo_moco", "lp", k, seed), RunConfig("eurosat", "ssl4eo_moco", "knn", k, seed)]
    # extra seeds: every model and mode that already exists in the main + DINO-FT results
    ds = "dermamnist_c"
    for k, seed in itertools.product((5, 20), EXTRA_SEEDS):
        for model in FEATURE_MODELS:
            runs += [RunConfig(ds, model, "lp", k, seed), RunConfig(ds, model, "knn", k, seed)]
        for model, regul in FT_CONFIGS + EXTRA_FT_CONFIGS:
            runs.append(RunConfig(ds, model, "ft", k, seed, regul=regul))
    return runs


if __name__ == "__main__":
    which = sys.argv[1]
    runs = {"hpsearch": hpsearch, "main": main_runs, "extra_hpsearch": extra_hpsearch, "extra_main": extra_main,
            "extra2_hpsearch": extra2_hpsearch, "extra2_main": extra2_main}[which]()
    for r in runs:
        print(json.dumps(r.to_dict()))
    print(f"# {len(runs)} runs", file=sys.stderr)
