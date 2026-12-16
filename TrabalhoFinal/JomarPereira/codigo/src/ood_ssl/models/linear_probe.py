"""Frozen-feature extraction, logistic-regression probe and kNN. See models/__init__.py."""
from __future__ import annotations

import os
import time

import numpy as np
import torch

from .. import paths
from ..dataloaders.base import FULL, effective_k  # noqa: F401
from ._util import autocast, get_device, num_workers, sync

SPLITS = ("train", "val", "test")


@torch.no_grad()
def extract(backbone, split, batch_size: int = 256, device=None) -> np.ndarray:
    from ..dataloaders.transforms import ArrayDataset, build_transform
    device = device or get_device()
    ds = ArrayDataset(split, transform=build_transform(train=False), indices=np.arange(len(split)))
    nw = num_workers()
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=nw,
                                     pin_memory=device.type == "cuda", persistent_workers=False)
    backbone = backbone.to(device).eval()
    cl = backbone.family == "cnn"
    out = []
    for x, _ in dl:
        x = x.to(device, non_blocking=True)
        if cl:
            x = x.contiguous(memory_format=torch.channels_last)
        with autocast(device):
            f = backbone(x)
        out.append(f.float().cpu())
    return torch.cat(out).numpy().astype(np.float32)


def load_or_extract(model_name: str, dataset: str, bundle) -> dict:
    """{"train","val","test": X (N, D) float32, plus "y_train","y_val","y_test" labels} cached in FEATURES."""
    from .backbones import build_backbone
    f = paths.FEATURES / f"{model_name}__{dataset}.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    bb = build_backbone(model_name, dataset)
    res = {}
    for s in SPLITS:
        sp = getattr(bundle, s)
        res[s] = extract(bb, sp)
        res["y_" + s] = np.asarray(sp.labels)
    tmp = f.with_name(f"{f.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **res)
    tmp.rename(f)
    return res


def _full_probs(p: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((p.shape[0], n_classes), np.float32)
    out[:, classes] = p
    return out


def _n_classes(feats) -> int:
    return int(max(feats[k].max() for k in ("y_train", "y_val", "y_test"))) + 1


def run_linear_probe(cfg, feats, train_idx, split_name):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from ..dataloaders.base import FULL
    t0 = time.time()
    X = feats["train"][train_idx]
    y = feats["y_train"][train_idx]
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=cfg.hp["C"], max_iter=2000,
                             class_weight="balanced" if effective_k(cfg.dataset, cfg.k) == FULL else None)
    clf.fit(sc.transform(X), y)
    p = clf.predict_proba(sc.transform(feats[split_name]))
    return _full_probs(p, clf.classes_, _n_classes(feats)), {
        "gpu_seconds": time.time() - t0, "images_seen": int(len(train_idx))}


def run_knn(cfg, feats, train_idx, split_name):
    from sklearn.neighbors import KNeighborsClassifier
    t0 = time.time()
    y = feats["y_train"][train_idx]
    knn = KNeighborsClassifier(n_neighbors=min(20, len(train_idx)), metric="cosine", weights="distance",
                               algorithm="brute")
    knn.fit(feats["train"][train_idx], y)
    p = knn.predict_proba(feats[split_name])
    return _full_probs(p, knn.classes_, _n_classes(feats)), {
        "gpu_seconds": time.time() - t0, "images_seen": int(len(train_idx))}
