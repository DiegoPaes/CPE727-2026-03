"""Linear CKA (Kornblith et al., 2019) between the frozen test-split features of every cached model.

    OOD_ROOT=... python scripts/cka.py   -> RESULTS/../analysis/cka__{dataset}.json and test features for t-SNE
"""
import json

import numpy as np

from ood_ssl import paths

MODELS = ["resnet50_sup", "mae_in1k", "mae_cont", "dino_in1k", "dinov2", "ssl4eo_moco"]


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean(0)
    y = y - y.mean(0)
    hsic = np.linalg.norm(x.T @ y, "fro") ** 2
    return float(hsic / (np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro")))


out_dir = paths.RESULTS.parent / "analysis"
out_dir.mkdir(exist_ok=True)
for ds in ("eurosat", "dermamnist_c"):
    feats = {}
    for m in MODELS:
        f = paths.FEATURES / f"{m}__{ds}.npz"
        if f.exists():
            z = np.load(f)
            feats[m] = z["test"].astype(np.float64)
            y = z["y_test"]
    names = list(feats)
    mat = [[linear_cka(feats[a], feats[b]) for b in names] for a in names]
    (out_dir / f"cka__{ds}.json").write_text(json.dumps({"models": names, "cka": mat}, indent=1))
    np.savez_compressed(out_dir / f"testfeats__{ds}.npz", y=y, **{m: feats[m].astype(np.float16) for m in names})
    print(ds, names)
    for a, row in zip(names, mat):
        print(f"  {a:14s}", " ".join(f"{v:.2f}" for v in row))
