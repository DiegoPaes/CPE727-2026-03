"""One test image per class for each dataset (for the slides): ANALYSIS/samples/{dataset}__{class}.png"""
import numpy as np
from PIL import Image

from ood_ssl import paths
from ood_ssl.dataloaders.base import load_dataset

out = paths.RESULTS.parent / "analysis" / "samples"
out.mkdir(parents=True, exist_ok=True)
for ds in ("eurosat", "dermamnist_c"):
    b = load_dataset(ds)
    sp = b.test
    names = b.classes
    rng = np.random.default_rng(0)
    for c, name in enumerate(names):
        i = rng.choice(np.flatnonzero(np.asarray(sp.labels) == c))
        Image.fromarray(sp.images[i]).save(out / f"{ds}__{c}_{name}.png")
    print(ds, names)
