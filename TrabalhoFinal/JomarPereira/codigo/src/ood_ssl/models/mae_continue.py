"""Continue MAE pretraining on a dataset's train images (labels ignored).

    python -m ood_ssl.models.mae_continue --dataset eurosat --hours 2
Writes CHECKPOINTS/mae_cont__{dataset}.pt (timm-format encoder, same converter as mae_in1k),
a resumable CHECKPOINTS/mae_cont__{dataset}.resume.pt, and LOGS/mae_cont__{dataset}.csv.
"""
from __future__ import annotations

import argparse
import csv
import math
import time

import numpy as np
import torch
from PIL import Image

from .. import paths
from ._util import autocast, get_device, num_workers, seed_all, sync
from .backbones import HF_MAE, hf_mae_to_timm_state, mae_ckpt_path

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class _MAEData(torch.utils.data.Dataset):
    def __init__(self, images: np.ndarray):
        import torchvision.transforms as T
        self.images = images
        self.t = T.Compose([T.RandomResizedCrop(224, scale=(0.2, 1.0), interpolation=T.InterpolationMode.BICUBIC),
                            T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.t(Image.fromarray(self.images[i]))


def _lr_at(step, base_lr, warmup, total):
    if step < warmup:
        return base_lr * (step + 1) / warmup
    return base_lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def main(dataset: str, hours: float, batch_size: int = 128, accum: int = 1, max_steps: int | None = None,
         images: np.ndarray | None = None, ckpt_every_s: float = 600.0, seed: int = 0, out_path=None,
         warmup: int = 100) -> None:
    from transformers import ViTMAEForPreTraining
    if images is None:
        from ..dataloaders.base import load_dataset
        images = load_dataset(dataset).train.images
    device = get_device()
    seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = ViTMAEForPreTraining.from_pretrained(HF_MAE, mask_ratio=0.75).to(device).train()
    eff_bs = batch_size * accum
    base_lr = 1.5e-4 * eff_bs / 256
    dec, nodec = [], []
    for n_, p in model.named_parameters():
        if p.requires_grad:
            (nodec if p.ndim <= 1 or "position_embeddings" in n_ or "cls_token" in n_ or "mask_token" in n_ else dec).append(p)
    opt = torch.optim.AdamW([{"params": dec, "weight_decay": 0.05}, {"params": nodec, "weight_decay": 0.0}],
                            lr=base_lr, betas=(0.9, 0.95))

    resume = paths.CHECKPOINTS / f"mae_cont__{dataset}.resume.pt"
    log = paths.LOGS / f"mae_cont__{dataset}.csv"
    step, seen, elapsed, total = 0, 0, 0.0, None
    if resume.exists() and max_steps is None:
        ck = torch.load(resume, map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, seen, elapsed, total = ck["step"], ck["seen"], ck["elapsed"], ck["total"]
        seed_all(seed + step)
        print(f"resumed at step {step}, elapsed {elapsed:.0f}s", flush=True)
    elif log.exists():
        log.unlink()
    if not log.exists():
        log.write_text("step,loss,images_seen,elapsed_s,lr\n")

    nw = num_workers()
    sampler = torch.utils.data.RandomSampler(range(len(images)), replacement=True, num_samples=10**9)
    dl = torch.utils.data.DataLoader(_MAEData(images), batch_size=batch_size, sampler=sampler, num_workers=nw,
                                     drop_last=True, pin_memory=device.type == "cuda",
                                     persistent_workers=nw > 0, prefetch_factor=4 if nw > 0 else None)
    budget = hours * 3600
    if max_steps is not None:
        total = max_steps
    it = iter(dl)
    sync(device)
    t_start, t_ckpt, el0 = time.time(), time.time(), elapsed
    losses = []

    def save_resume():
        tmp = resume.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "seen": seen,
                    "elapsed": elapsed, "total": total}, tmp)
        tmp.rename(resume)

    def flush_log():
        with open(log, "a", newline="") as f:
            if losses:
                csv.writer(f).writerow([step, float(np.mean(losses)), seen, f"{elapsed:.1f}", opt.param_groups[0]["lr"]])
        losses.clear()

    while True:
        if total is not None and step >= total:
            break
        if total is None and elapsed >= budget:
            break
        lr = _lr_at(step, base_lr, warmup, total if total is not None else 10**9)
        for g in opt.param_groups:
            g["lr"] = lr
        for _ in range(accum):
            x = next(it).to(device, non_blocking=True)
            with autocast(device):
                loss = model(pixel_values=x).loss / accum
            loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        seen += eff_bs
        losses.append(loss.item() * accum)
        sync(device)
        elapsed = el0 + time.time() - t_start
        if total is None and step == 50:
            per = (elapsed - el0) / 50
            total = max(warmup + 1, int(budget / per))
            print(f"step time {per:.3f}s -> total_steps {total}", flush=True)
        if step % 20 == 0:
            flush_log()
            print(f"step {step}/{total} loss {np.mean(losses[-20:]) if losses else float('nan'):.4f} "
                  f"elapsed {elapsed:.0f}s", flush=True)
        if time.time() - t_ckpt > ckpt_every_s:
            flush_log()
            save_resume()
            t_ckpt = time.time()
    flush_log()
    if max_steps is None:
        save_resume()
    sd = hf_mae_to_timm_state({k: v.cpu() for k, v in model.vit.state_dict().items()})
    out = out_path or (mae_ckpt_path(dataset) if max_steps is None else paths.LOGS / f'smoke_mae__{dataset}.pt')
    torch.save(sd, out)
    print(f"saved {out} after {step} steps, {seen} images, {elapsed:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=None)
    a = ap.parse_args()
    main(a.dataset, a.hours, a.batch_size, a.accum, a.max_steps)
