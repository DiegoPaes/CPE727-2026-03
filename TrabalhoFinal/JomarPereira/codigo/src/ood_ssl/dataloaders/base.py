"""Shared data contract. Dataset modules (eurosat.py, dermamnist_c.py) must return a DatasetBundle.

Protocol (proposal, Section 4):
- `train` is the pool. Labeled subsets for each (k, seed) are drawn from it with `sample_kshot`.
  The same (dataset, k, seed) yields the same indices for every model -> paired comparisons.
- `train` images (labels ignored) are also the only unlabeled data the continued MAE may see.
- `val` is the fixed hyperparameter-search set: 100 per class (min(100, n_c) for DermaMNIST-C).
  It is disjoint from `train` and `test`. It is used ONLY in the k=100, seed=0 HP search.
- `test` is touched only for final evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

K_REGIMES = (5, 20, 100, 500)
FULL = -1  # sentinel k: whole train pool (DermaMNIST-C at k=500), class-weighted loss


@dataclass
class Split:
    images: np.ndarray  # uint8, (N, H, W, 3), original resolution (resize happens in transforms)
    labels: np.ndarray  # int64, (N,)

    def __len__(self) -> int:
        return len(self.labels)

    def subset(self, idx: np.ndarray) -> "Split":
        return Split(self.images[idx], self.labels[idx])


@dataclass
class DatasetBundle:
    name: str                 # "eurosat" | "dermamnist_c"
    classes: list[str]
    train: Split
    val: Split
    test: Split
    primary_metric: str       # "f1_macro" (eurosat) | "bal_acc" (dermamnist_c)

    @property
    def num_classes(self) -> int:
        return len(self.classes)


def effective_k(dataset: str, k: int) -> int:
    """DermaMNIST-C at k=500 becomes full training (proposal, Section 4)."""
    return FULL if (dataset == "dermamnist_c" and k == 500) else k


def sample_kshot(labels: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Indices of min(k, n_c) examples per class, deterministic in (k, seed). k=FULL -> all indices."""
    if k == FULL:
        return np.arange(len(labels))
    rng = np.random.default_rng([seed, k])
    idx = []
    for c in np.unique(labels):
        pool = np.flatnonzero(labels == c)
        take = min(k, len(pool))
        idx.append(rng.choice(pool, size=take, replace=False))
    return np.sort(np.concatenate(idx))


def carve_per_class(labels: np.ndarray, n_per_class: int, seed: int) -> np.ndarray:
    """Indices of min(n_per_class, n_c) per class (used to carve fixed val sets)."""
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(labels):
        pool = np.flatnonzero(labels == c)
        idx.append(rng.choice(pool, size=min(n_per_class, len(pool)), replace=False))
    return np.sort(np.concatenate(idx))


def load_dataset(name: str) -> DatasetBundle:
    if name == "eurosat":
        from .eurosat import load_eurosat
        return load_eurosat()
    if name == "dermamnist_c":
        from .dermamnist_c import load_dermamnist_c
        return load_dermamnist_c()
    raise ValueError(name)
