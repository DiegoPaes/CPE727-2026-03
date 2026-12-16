"""Download + cache both datasets. OOD_ROOT sets the destination (default: repo root):
    uv run python scripts/prepare_data.py [eurosat] [dermamnist_c]
"""
import sys
import time

from ood_ssl import paths
from ood_ssl.dataloaders.base import load_dataset

names = sys.argv[1:] or ["eurosat", "dermamnist_c"]
print("data dir:", paths.DATA)
for n in names:
    t = time.time()
    b = load_dataset(n)
    print(f"[{n}] classes={b.classes}")
    for s in ("train", "val", "test"):
        sp = getattr(b, s)
        print(f"  {s}: n={len(sp)} {sp.images.shape} {sp.images.dtype} per-class="
              f"{[int((sp.labels == c).sum()) for c in range(b.num_classes)]}")
    print(f"  done in {time.time() - t:.0f}s")
