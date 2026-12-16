import numpy as np

from ood_ssl.dataloaders.base import FULL, effective_k, sample_kshot
from ood_ssl.experiments.manifest import hpsearch, main_runs
from ood_ssl.experiments.metrics import compute_metrics


def test_kshot_deterministic_and_balanced():
    labels = np.repeat(np.arange(7), [3000, 500, 400, 300, 200, 100, 80])
    a = sample_kshot(labels, 100, seed=3)
    assert np.array_equal(a, sample_kshot(labels, 100, seed=3))
    assert not np.array_equal(a, sample_kshot(labels, 100, seed=4))
    counts = np.bincount(labels[a])
    assert counts.tolist() == [100] * 6 + [80]
    assert len(sample_kshot(labels, FULL, 0)) == len(labels)
    assert effective_k("dermamnist_c", 500) == FULL and effective_k("eurosat", 500) == 500


def test_metrics_perfect():
    y = np.array([0, 1, 2, 2])
    m = compute_metrics(y, np.eye(3)[y])
    assert m["acc"] == m["bal_acc"] == m["f1_macro"] == m["auc_macro"] == 1.0


def test_manifest_ids_unique():
    for runs in (hpsearch(), main_runs()):
        ids = [r.run_id for r in runs]
        assert len(ids) == len(set(ids))


def test_dermamnist_k500_is_class_weighted(monkeypatch):
    import sklearn.linear_model as lm
    from ood_ssl.experiments.config import RunConfig
    from ood_ssl.models import linear_probe

    seen = {}
    orig = lm.LogisticRegression

    def spy(*a, **kw):
        seen["cw"] = kw.get("class_weight")
        return orig(*a, **kw)

    monkeypatch.setattr(lm, "LogisticRegression", spy)
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(3), [50, 10, 5])
    feats = {"train": rng.normal(size=(65, 8)).astype("float32"), "y_train": y,
             "val": rng.normal(size=(3, 8)).astype("float32"), "y_val": np.arange(3),
             "test": rng.normal(size=(9, 8)).astype("float32"), "y_test": np.arange(9) % 3}
    cfg = RunConfig("dermamnist_c", "dinov2", "lp", 500, 0, hp={"C": 1.0})
    linear_probe.run_linear_probe(cfg, feats, np.arange(65), "test")
    assert seen["cw"] == "balanced"
    cfg = RunConfig("eurosat", "dinov2", "lp", 500, 0, hp={"C": 1.0})
    linear_probe.run_linear_probe(cfg, feats, np.arange(65), "test")
    assert seen["cw"] is None
