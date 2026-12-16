"""Run configuration and the results-file contract.

Every run writes RESULTS/{run_id}.json with this shape (analysis depends on it):
{
  "run_id": str, "config": RunConfig as dict,
  "metrics": {"acc": float, "f1_macro": float, "bal_acc": float, "auc_macro": float},
  "n_labeled": int, "gpu_seconds": float, "images_seen": int,
  "status": "ok", "timestamp": iso str, "env": {"torch": str, "gpu": str}
}
and PREDS/{run_id}.npz with y_true (N,), y_prob (N, C) on the test split.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

# Model registry names (models/backbones.py must accept all of these)
MODELS = (
    "resnet18_scratch",  # Baseline
    "resnet50_sup",      # DeepNN (and DeepNN + Regul. with regul=True)
    "mae_cont",          # AutoEncoder + Classifier: MAE ViT-B/16 continued on the dataset's train pool
    "mae_in1k",          # Control A
    "dino_in1k",         # Control B
    "dinov2",            # generic SSL, ViT-B/14
    # extra analyses (2026-12-12), frozen features only
    "dino_in1k_cm",      # DINO, [CLS ; mean patch] features
    "dinov2_cm",         # DINOv2, [CLS ; mean patch] features
    "ssl4eo_moco",       # SSL4EO-S12 ResNet-50 MoCo, Sentinel-2 RGB (EuroSAT only)
)
DATASETS = ("eurosat", "dermamnist_c")
MODES = ("lp", "ft", "knn")


@dataclass
class RunConfig:
    dataset: str
    model: str
    mode: str                 # lp | ft | knn
    k: int                    # labels per class (5, 20, 100, 500)
    seed: int
    regul: bool = False       # mixup + CutMix + RandAugment (ft only)
    phase: str = "main"       # "hpsearch" (val split, seed 0, k=100) | "main" (test split)
    hp: dict = field(default_factory=dict)  # lr, wd, lr_backbone_mult, steps, batch_size, C (for lp)

    @property
    def run_id(self) -> str:
        tag = f"{self.phase}__{self.dataset}__{self.model}{'+reg' if self.regul else ''}__{self.mode}__k{self.k}__s{self.seed}"
        if self.phase == "hpsearch":
            h = hashlib.sha1(json.dumps(self.hp, sort_keys=True).encode()).hexdigest()[:8]
            tag += f"__{h}"
        return tag

    def to_dict(self) -> dict:
        return asdict(self) | {"run_id": self.run_id}

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        d = {k: v for k, v in d.items() if k != "run_id"}
        return cls(**d)


# Fixed step budget per regime, declared before experiments (no early stopping).
# Revisit ONLY after the throughput measurement, before the main queue starts.
FT_STEPS = {5: 200, 20: 400, 100: 1000, 500: 2000}
FT_BATCH = 64
