import hashlib

import numpy as np
import pytest
import torch

from ood_ssl.dataloaders.base import Split
from ood_ssl.dataloaders.transforms import ArrayDataset, build_transform


def _hashes(sp: Split) -> set:
    return {hashlib.md5(x.tobytes()).hexdigest() for x in sp.images}


def test_transforms_and_arraydataset_synthetic():
    rng = np.random.default_rng(0)
    sp = Split(rng.integers(0, 256, (6, 32, 32, 3), dtype=np.uint8), np.arange(6) % 3)
    for train in (False, True):
        for ra in (False, True):
            ds = ArrayDataset(sp, build_transform(train, ra), indices=np.array([1, 4]))
            assert len(ds) == 2
            x, y = ds[1]
            assert x.shape == (3, 224, 224) and x.dtype == torch.float32 and y == 1 and isinstance(y, int)
    a = ArrayDataset(sp, build_transform(False))
    assert torch.equal(a[0][0], a[0][0])  # eval transform deterministic


def _check_bundle(b, n_classes, shape):
    assert b.num_classes == n_classes
    for s in (b.train, b.val, b.test):
        assert s.images.dtype == np.uint8 and s.images.shape[1:] == shape
        assert s.labels.dtype == np.int64 and len(s.images) == len(s.labels)
        assert s.labels.min() >= 0 and s.labels.max() < n_classes
    h = [_hashes(s) for s in (b.train, b.val, b.test)]
    # identical images (e.g. exact duplicate files) could in principle repeat; provenance tests are the strict check
    assert len(h[1] & h[2]) == 0
    assert len(h[0] & h[1]) == 0


@pytest.mark.slow
def test_eurosat():
    from ood_ssl.dataloaders.eurosat import eurosat_filenames, load_eurosat
    b = load_eurosat()
    assert b.name == "eurosat" and b.primary_metric == "f1_macro"
    assert b.classes == sorted(b.classes)
    _check_bundle(b, 10, (64, 64, 3))
    assert len(b.train) + len(b.val) + len(b.test) == 27000
    assert len(b.test) == 5400
    assert np.bincount(b.val.labels).tolist() == [100] * 10
    # stratified 20% test: each class 20%
    tot = np.bincount(b.train.labels) + np.bincount(b.val.labels) + np.bincount(b.test.labels)
    assert np.allclose(np.bincount(b.test.labels), 0.2 * tot, atol=1)
    names = eurosat_filenames()
    sets = {k: set(v) for k, v in names.items()}
    assert len(names["train"]) == len(b.train) and sum(len(v) for v in sets.values()) == 27000
    assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])


@pytest.mark.slow
def test_dermamnist_c():
    from ood_ssl.dataloaders.dermamnist_c import dermamnist_c_metadata, load_dermamnist_c
    b = load_dermamnist_c()
    assert b.name == "dermamnist_c" and b.primary_metric == "bal_acc" and b.num_classes == 7
    _check_bundle(b, 7, (224, 224, 3))
    assert len(b.train) == 8215 and len(b.test) == 1227
    assert np.bincount(b.val.labels, minlength=7).tolist() == [19, 22, 50, 5, 22, 100, 7]
    meta = dermamnist_c_metadata()
    for k, s in (("train", b.train), ("val", b.val), ("test", b.test)):
        assert len(meta[k]) == len(s)
    L = {k: set(v.lesion_id) for k, v in meta.items()}
    I = {k: set(v.image_id) for k, v in meta.items()}
    for a, c in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not (L[a] & L[c]), f"lesion leakage {a}/{c}"
        assert not (I[a] & I[c])
