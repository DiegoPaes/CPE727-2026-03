"""Fine-tuning with a fixed step budget (no early stopping). See models/__init__.py."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..dataloaders.base import FULL, effective_k
from ._util import autocast, get_device, num_workers, seed_all, sync


def _cycling_indices(n: int, total: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    out: list[int] = []
    while len(out) < total:
        out.extend(rng.permutation(n).tolist())
    return out[:total]


def run_finetune(cfg, bundle, train_idx, eval_split):
    from timm.data import Mixup
    from ..dataloaders.transforms import ArrayDataset, build_transform
    from .backbones import build_backbone

    hp = cfg.hp
    device = get_device()
    seed_all(cfg.seed)
    torch.backends.cudnn.benchmark = True
    C = bundle.num_classes
    steps, bs = int(hp["steps"]), int(hp.get("batch_size", 64))
    train_idx = np.asarray(train_idx)
    n = len(train_idx)

    backbone = build_backbone(cfg.model, cfg.dataset)
    cnn = backbone.family == "cnn"
    head = nn.Linear(backbone.feat_dim, C)  # seeded above -> differs per seed
    model = nn.Sequential(backbone, head).to(device)
    if cnn:
        model = model.to(memory_format=torch.channels_last)

    lr, wd, mult = float(hp["lr"]), float(hp["wd"]), float(hp.get("lr_backbone_mult", 1.0))
    if cnn:
        groups = [{"params": list(backbone.parameters()), "lr": lr * mult},
                  {"params": list(head.parameters()), "lr": lr}]
        opt = torch.optim.SGD(groups, momentum=0.9, nesterov=True, weight_decay=wd)
    else:
        dec, nodec = [], []
        for p in backbone.parameters():
            (dec if p.ndim > 1 else nodec).append(p)
        groups = [{"params": dec, "lr": lr * mult, "weight_decay": wd},
                  {"params": nodec, "lr": lr * mult, "weight_decay": 0.0},
                  {"params": [head.weight], "lr": lr, "weight_decay": wd},
                  {"params": [head.bias], "lr": lr, "weight_decay": 0.0}]
        opt = torch.optim.AdamW(groups)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    labels_all = bundle.train.labels[train_idx]
    weight = None
    if effective_k(cfg.dataset, cfg.k) == FULL:
        cnt = np.bincount(labels_all, minlength=C).astype(np.float64)
        w = np.where(cnt > 0, len(labels_all) / (max((cnt > 0).sum(), 1) * np.maximum(cnt, 1)), 0.0)
        weight = torch.tensor(w, dtype=torch.float32, device=device)

    ds = ArrayDataset(bundle.train, transform=build_transform(train=True, randaugment=bool(cfg.regul)), indices=train_idx)
    sampler = _cycling_indices(n, steps * bs, cfg.seed)
    nw = num_workers()
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, sampler=sampler, num_workers=nw, drop_last=True,
                                     pin_memory=device.type == "cuda", persistent_workers=nw > 0,
                                     prefetch_factor=4 if nw > 0 else None)
    mixup = Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, label_smoothing=0.1, num_classes=C) if cfg.regul else None

    sync(device)
    t0 = time.time()
    model.train()
    seen = 0
    for x, y in dl:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if mixup is not None and x.shape[0] % 2 == 0:
            x, y = mixup(x, y)  # soft targets
        if cnn:
            x = x.contiguous(memory_format=torch.channels_last)
        with autocast(device):
            logits = model(x)
        loss = F.cross_entropy(logits.float(), y, weight=weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not cnn:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        seen += x.shape[0]
    del dl

    model.eval()
    ev = ArrayDataset(eval_split, transform=build_transform(train=False), indices=np.arange(len(eval_split)))
    edl = torch.utils.data.DataLoader(ev, batch_size=256, shuffle=False, num_workers=nw,
                                      pin_memory=device.type == "cuda")
    probs = []
    with torch.no_grad():
        for x, _ in edl:
            x = x.to(device, non_blocking=True)
            if cnn:
                x = x.contiguous(memory_format=torch.channels_last)
            with autocast(device):
                lg = model(x)
            probs.append(F.softmax(lg.float(), 1).cpu())
    sync(device)
    y_prob = torch.cat(probs).numpy().astype(np.float32)
    return y_prob, {"gpu_seconds": time.time() - t0, "images_seen": int(seen)}
