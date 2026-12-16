"""Tiny end-to-end check on synthetic data (CPU ok): uv run python scripts/smoke_test.py"""
import os
import tempfile
import time

_tmp = tempfile.mkdtemp(prefix="ood_smoke_")
os.environ.setdefault("OOD_ROOT", _tmp)
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))  # reuse downloaded weights
os.environ.setdefault("TORCH_HOME", os.path.expanduser("~/.cache/torch"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ood_ssl import paths  # noqa: E402
from ood_ssl.dataloaders.base import FULL, DatasetBundle, Split, sample_kshot  # noqa: E402
from ood_ssl.experiments.config import MODELS, RunConfig  # noqa: E402
from ood_ssl.experiments.metrics import compute_metrics  # noqa: E402
from ood_ssl.models import linear_probe as lp  # noqa: E402
from ood_ssl.models.backbones import build_backbone  # noqa: E402
from ood_ssl.models.finetune import run_finetune  # noqa: E402
from ood_ssl.models.mae_continue import main as mae_main  # noqa: E402

def main():
    C = 4
    rng = np.random.default_rng(0)


    def split(n):
        y = np.arange(n) % C
        return Split(rng.integers(0, 256, (n, 64, 64, 3), dtype=np.uint8), y.astype(np.int64))


    bundle = DatasetBundle("synth", [str(i) for i in range(C)], split(40), split(16), split(16), "f1_macro")


    def ok(msg):
        print("OK ", msg, flush=True)


    # 3-step MAE continue first (so mae_cont can be built from the checkpoint)
    mae_main("synth", 1.0, batch_size=4, max_steps=3, images=bundle.train.images,
             out_path=paths.CHECKPOINTS / "mae_cont__synth.pt")
    assert paths.CHECKPOINTS.joinpath("mae_cont__synth.pt").exists()
    ok("mae_continue 3 steps")

    for m in MODELS:
        t = time.time()
        bb = build_backbone(m, "synth").eval()
        with torch.no_grad():
            f = bb(torch.randn(2, 3, 224, 224))
        assert f.shape == (2, bb.feat_dim) and bb.family in ("cnn", "vit")
        ok(f"backbone {m}: {tuple(f.shape)} {bb.family} ({time.time() - t:.0f}s)")

    model = "dino_in1k"
    feats = lp.load_or_extract("resnet18_scratch", "synth", bundle)
    assert feats["train"].shape == (40, 512)
    idx = sample_kshot(bundle.train.labels, 5, 0)
    for mode, fn in (("lp", lp.run_linear_probe), ("knn", lp.run_knn)):
        cfg = RunConfig("synth", "resnet18_scratch", mode, 5, 0, hp={"C": 1.0})
        p, info = fn(cfg, feats, idx, "test")
        assert p.shape == (16, C) and np.allclose(p.sum(1), 1, atol=1e-4)
        ok(f"{mode} {compute_metrics(bundle.test.labels, p)} {info}")

    for m, reg, k in (("resnet18_scratch", False, 5), ("resnet50_sup", True, 5), ("mae_cont", True, 5),
                      ("mae_in1k", False, FULL)):
        hp = {"lr": 0.01 if m.startswith("resnet") else 1e-3, "wd": 1e-4, "lr_backbone_mult": 0.1, "steps": 5,
              "batch_size": 8}
        cfg = RunConfig("synth", m, "ft", k, 1, regul=reg, hp=hp)
        tr = sample_kshot(bundle.train.labels, k, 1)
        p, info = run_finetune(cfg, bundle, tr, bundle.test)
        assert p.shape == (16, C) and p.dtype == np.float32 and np.isfinite(p).all()
        ok(f"ft {m} reg={reg} k={k} {compute_metrics(bundle.test.labels, p)} {info}")
    print("SMOKE PASSED")


if __name__ == "__main__":
    main()
