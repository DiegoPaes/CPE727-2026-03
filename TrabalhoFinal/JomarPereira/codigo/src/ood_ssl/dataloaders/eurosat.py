"""EuroSAT RGB (27,000 x 64x64, 10 classes). Stratified 20% test (seed 0); val = 100/class from the rest; train = remainder."""
from __future__ import annotations

import io
import zipfile

import numpy as np
from PIL import Image

from .. import paths
from ._download import fetch
from .base import DatasetBundle, Split, carve_per_class

SEED = 0
TEST_FRAC = 0.2
VAL_PER_CLASS = 100
CACHE_VERSION = 1
# The original DFKI host (madm.dfki.de) is dead; Zenodo is the official mirror, HF torchgeo a byte-identical copy.
ZIP_URLS = [
    "https://zenodo.org/api/records/7711810/files/EuroSAT_RGB.zip/content",
    "https://huggingface.co/datasets/torchgeo/eurosat/resolve/main/EuroSAT.zip",
]
RAW = paths.DATA / "raw"
CACHE = paths.DATA / f"eurosat_v{CACHE_VERSION}.npz"


def _build_cache() -> None:
    from sklearn.model_selection import train_test_split

    zpath = fetch(ZIP_URLS, RAW / "EuroSAT_RGB.zip")
    entries = []
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            parts = n.split("/")
            if n.lower().endswith((".jpg", ".jpeg", ".png", ".tif")) and len(parts) >= 2:
                entries.append((parts[-2], parts[-1], n))
        entries.sort()  # (class, filename): deterministic order
        classes = sorted({e[0] for e in entries})
        names = np.array([f"{e[0]}/{e[1]}" for e in entries])
        labels = np.array([classes.index(e[0]) for e in entries], dtype=np.int64)
        images = np.empty((len(entries), 64, 64, 3), dtype=np.uint8)
        for i, e in enumerate(entries):
            im = Image.open(io.BytesIO(z.read(e[2]))).convert("RGB")
            assert im.size == (64, 64), im.size
            images[i] = np.asarray(im)
    assert len(entries) == 27000 and len(classes) == 10, (len(entries), classes)

    all_idx = np.arange(len(labels))
    rest, test = train_test_split(all_idx, test_size=TEST_FRAC, stratify=labels, random_state=SEED)
    rest, test = np.sort(rest), np.sort(test)
    val = rest[carve_per_class(labels[rest], VAL_PER_CLASS, SEED)]
    train = np.setdiff1d(rest, val)
    split_id = np.zeros(len(labels), dtype=np.int8)  # 0 train, 1 val, 2 test
    split_id[val] = 1
    split_id[test] = 2
    tmp = CACHE.with_name(CACHE.stem + ".tmp.npz")
    np.savez_compressed(tmp, images=images, labels=labels, names=names, split_id=split_id,
                        classes=np.array(classes))
    tmp.replace(CACHE)


def _load_cache() -> dict:
    if not CACHE.exists():
        _build_cache()
    with np.load(CACHE) as f:
        return {k: f[k] for k in f.files}


def load_eurosat() -> DatasetBundle:
    d = _load_cache()
    sp = {name: Split(d["images"][d["split_id"] == i], d["labels"][d["split_id"] == i])
          for i, name in enumerate(("train", "val", "test"))}
    return DatasetBundle("eurosat", [str(c) for c in d["classes"]], sp["train"], sp["val"], sp["test"], "f1_macro")


def eurosat_filenames() -> dict[str, np.ndarray]:
    """Provenance: '<class>/<file>' per sample, per split, aligned with the bundle's arrays."""
    d = _load_cache()
    return {name: d["names"][d["split_id"] == i] for i, name in enumerate(("train", "val", "test"))}
