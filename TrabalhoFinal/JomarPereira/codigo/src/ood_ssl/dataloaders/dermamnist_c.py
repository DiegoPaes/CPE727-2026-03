"""DermaMNIST-C (Abhishek, Jain & Hamarneh 2025): leakage-corrected DermaMNIST at 224x224.

Source: the authors' released `dermamnist_corrected_224.npz` + `DermaMNIST-C.csv` (Zenodo 10.5281/zenodo.12739457,
concept DOI 10.5281/zenodo.11101337). The npz stores images in CSV row order per split, so lesion_id/image_id
provenance is recovered from the CSV. No lesion appears in two splits.
val = min(100, n_c) per class carved (seed 0) from the corrected validation split; train/test = corrected splits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import paths
from ._download import fetch
from .base import DatasetBundle, Split, carve_per_class

ZENODO = "https://zenodo.org/api/records/12739457/files"
NPZ_NAME, NPZ_MD5 = "dermamnist_corrected_224.npz", "84920fb70c83b234c295b6f0d4ae2bc0"
CSV_NAME, CSV_MD5 = "DermaMNIST-C.csv", "1c54bc9f483e97a9d7dbbde076a45900"
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]  # authors' label order (= MedMNIST)
VAL_PER_CLASS = 100
SEED = 0
RAW = paths.DATA / "raw"


def _files():
    npz = fetch([f"{ZENODO}/{NPZ_NAME}/content"], RAW / NPZ_NAME, NPZ_MD5)
    csv = fetch([f"{ZENODO}/{CSV_NAME}/content",
                 "https://raw.githubusercontent.com/kakumarabhishek/Corrected-Skin-Image-Datasets/main/DermaMNIST/"
                 "DermaMNIST_Analysis/CSV_files/combined_metadata_corrected-HAM10000_corrected.csv"],
                RAW / CSV_NAME, CSV_MD5)
    return npz, csv


def _load_raw():
    """-> (splits, meta): 'train'/'val'/'test' Split and per-split DataFrame(lesion_id, image_id) aligned to rows."""
    npz, csv = _files()
    df = pd.read_csv(csv)
    out, meta = {}, {}
    with np.load(npz) as f:
        for s in ("train", "val", "test"):
            imgs, y = f[f"{s}_images"], f[f"{s}_labels"].reshape(-1).astype(np.int64)
            m = df[df.split == s].reset_index(drop=True)
            assert len(m) == len(y), (s, len(m), len(y))
            assert (m.dx.map(CLASSES.index).to_numpy() == y).all(), f"CSV/npz label order mismatch in {s}"
            out[s], meta[s] = Split(imgs, y), m[["lesion_id", "image_id"]]
    # carve val (fixed) from the corrected validation split
    v = carve_per_class(out["val"].labels, VAL_PER_CLASS, SEED)
    out["val"], meta["val"] = out["val"].subset(v), meta["val"].iloc[v].reset_index(drop=True)
    return out, meta


def load_dermamnist_c() -> DatasetBundle:
    sp, _ = _load_raw()
    return DatasetBundle("dermamnist_c", list(CLASSES), sp["train"], sp["val"], sp["test"], "bal_acc")


def dermamnist_c_metadata() -> dict[str, pd.DataFrame]:
    """Provenance per split (lesion_id, image_id), aligned with the bundle's arrays."""
    return _load_raw()[1]
