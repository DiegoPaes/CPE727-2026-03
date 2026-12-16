"""GPU throughput probe. Run first on the pod: uv run python scripts/throughput.py
Prints train img/s (batch 64, 224px, bf16, ~30 steps) and feature-extraction img/s, then estimated hours for
configs/main.jsonl (eval/extraction set sizes are rough, override with --n-eval / --n-total)."""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ood_ssl.experiments.config import FT_STEPS
from ood_ssl.models._util import autocast, get_device, sync
from ood_ssl.models.backbones import build_backbone

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--manifest", default=str(Path(__file__).resolve().parents[1] / "configs" / "main.jsonl"))
    ap.add_argument("--n-eval", type=int, default=5000, help="rough test-set size (FT eval pass)")
    ap.add_argument("--n-total", type=int, default=30000, help="rough train+val+test images per dataset (extraction)")
    a = ap.parse_args()

    dev = get_device()
    torch.backends.cudnn.benchmark = True
    # mae_cont has identical architecture to mae_in1k -> reuse its numbers (no checkpoint needed)
    train_ips, ext_ips = {}, {}
    ft_models = ["resnet18_scratch", "resnet50_sup", "mae_in1k"]
    ext_models = ["resnet18_scratch", "resnet50_sup", "mae_in1k", "dino_in1k", "dinov2"]
    for name in dict.fromkeys(ft_models + ext_models):
        bb = build_backbone(name)
        cnn = bb.family == "cnn"
        if name in ft_models:
            model = nn.Sequential(bb, nn.Linear(bb.feat_dim, 10)).to(dev).train()
            if cnn:
                model = model.to(memory_format=torch.channels_last)
            opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9) if cnn else torch.optim.AdamW(model.parameters(), 1e-5)
            x = torch.randn(64, 3, 224, 224, device=dev)
            y = torch.randint(0, 10, (64,), device=dev)
            if cnn:
                x = x.contiguous(memory_format=torch.channels_last)
            for i in range(a.steps + 5):
                if i == 5:
                    sync(dev); t = time.time()
                with autocast(dev):
                    loss = F.cross_entropy(model(x).float(), y)
                opt.zero_grad(); loss.backward(); opt.step()
            sync(dev)
            train_ips[name] = 64 * a.steps / (time.time() - t)
        if name in ext_models:
            bb = bb.to(dev).eval()
            x = torch.randn(256, 3, 224, 224, device=dev)
            if cnn:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.no_grad():
                for i in range(8):
                    if i == 3:
                        sync(dev); t = time.time()
                    with autocast(dev):
                        bb(x)
            sync(dev)
            ext_ips[name] = 256 * 5 / (time.time() - t)
        del bb
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    print(f"{'model':18s} {'train img/s':>12s} {'extract img/s':>14s}")
    for n in dict.fromkeys(ft_models + ext_models):
        print(f"{n:18s} {train_ips.get(n, float('nan')):12.1f} {ext_ips.get(n, float('nan')):14.1f}")

    alias = {"mae_cont": "mae_in1k"}
    hours = defaultdict(float)
    seen_ext = set()
    for line in Path(a.manifest).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        r = json.loads(line)
        m = alias.get(r["model"], r["model"])
        if r["mode"] == "ft":
            steps = FT_STEPS[r["k"]]
            hours[("ft", r["model"] + ("+reg" if r["regul"] else ""))] += (steps * 64 / train_ips[m] + a.n_eval / ext_ips[m]) / 3600
        elif (r["model"], r["dataset"]) not in seen_ext:
            seen_ext.add((r["model"], r["dataset"]))
            hours[("extract", r["model"])] += a.n_total / ext_ips[m] / 3600
    print("\nEstimated GPU hours for the manifest (excl. data loading bottlenecks, HP search, MAE continue):")
    for (kind, n), h in sorted(hours.items()):
        print(f"  {kind:8s} {n:22s} {h:7.2f} h")
    print(f"  TOTAL {sum(hours.values()):.2f} h")


if __name__ == "__main__":
    main()
