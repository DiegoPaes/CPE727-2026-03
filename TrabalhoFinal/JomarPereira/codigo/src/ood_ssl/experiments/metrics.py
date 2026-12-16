"""Figures of merit (proposal, 'Figuras de mérito')."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """y_prob: (N, C) class probabilities. Returns acc, f1_macro, bal_acc, auc_macro (one-vs-rest)."""
    y_pred = y_prob.argmax(1)
    n_classes = y_prob.shape[1]
    out = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=np.arange(n_classes), zero_division=0)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
    }
    try:
        p = y_prob / y_prob.sum(1, keepdims=True)
        out["auc_macro"] = float(roc_auc_score(y_true, p, multi_class="ovr", average="macro", labels=np.arange(n_classes)))
    except ValueError:
        out["auc_macro"] = float("nan")
    return out
