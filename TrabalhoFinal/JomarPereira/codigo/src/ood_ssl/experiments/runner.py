"""Resumable run queue. Skips runs whose RESULTS/{run_id}.json exists; safe to kill and restart.

    python -m ood_ssl.experiments.runner configs/hpsearch.jsonl [--dataset eurosat] [--mode lp,knn]
    python -m ood_ssl.experiments.runner select-hp          # writes configs/best_hp.json from hpsearch results
    python -m ood_ssl.experiments.runner configs/main.jsonl [--dataset dermamnist_c]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import socket
import time
import traceback
from pathlib import Path

import numpy as np

from .. import paths
from ..dataloaders.base import effective_k, load_dataset, sample_kshot
from .config import FT_BATCH, FT_STEPS, RunConfig
from .metrics import compute_metrics

# OOD_BEST_HP lets a container keep this file on the mounted volume
BEST_HP = Path(os.environ.get("OOD_BEST_HP", Path(__file__).resolve().parents[3] / "configs" / "best_hp.json"))


def _hp_key(cfg: RunConfig) -> str:
    from .manifest import HP_SOURCE
    model = HP_SOURCE.get(cfg.model, cfg.model) if cfg.mode == "ft" else cfg.model
    if cfg.mode == "lp" and model == "mae_cont":
        model = "mae_in1k"
    return f"{cfg.dataset}__{model}{'+reg' if cfg.regul else ''}__{cfg.mode}"


def resolve_hp(cfg: RunConfig) -> dict:
    if cfg.phase == "hpsearch" or cfg.mode == "knn":
        return cfg.hp
    best = json.loads(BEST_HP.read_text())
    hp = dict(best[_hp_key(cfg)])
    if cfg.mode == "ft":
        hp |= {"steps": FT_STEPS[cfg.k], "batch_size": FT_BATCH}
    return hp


def select_hp(manifest: Path | None = None, only_missing: bool = False) -> None:
    """Best config per (dataset, model, mode) on the val split, by the dataset's primary metric.

    manifest: hpsearch manifest whose runs are considered (default: configs/hpsearch.jsonl), all must be done.
    only_missing: keep every key already in best_hp.json unchanged; only add new keys.
    """
    primary = {"eurosat": "f1_macro", "dermamnist_c": "bal_acc"}
    best: dict[str, tuple[float, dict]] = {}
    manifest = manifest or BEST_HP.parent / "hpsearch.jsonl"
    ids = [json.loads(l)["run_id"] for l in manifest.read_text().splitlines() if l.strip()]
    files = [paths.RESULTS / f"{i}.json" for i in sorted(ids)]
    missing = [f.stem for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"select-hp: {len(missing)}/{len(ids)} hpsearch results missing (e.g. {missing[:2]})")
    for f in files:
        r = json.loads(f.read_text())
        cfg = RunConfig.from_dict(r["config"])
        score = r["metrics"][primary[cfg.dataset]]
        key = _hp_key(cfg)
        if key not in best or score > best[key][0]:
            best[key] = (score, {k: v for k, v in cfg.hp.items() if k not in ("steps", "batch_size")})
    chosen = {k: v[1] for k, v in best.items()}
    if only_missing and BEST_HP.exists():
        frozen = json.loads(BEST_HP.read_text())
        clash = set(frozen) & set(chosen)
        if clash:
            print(f"keeping frozen keys: {sorted(clash)}")
        chosen = chosen | frozen
    BEST_HP.write_text(json.dumps(dict(sorted(chosen.items())), indent=2))
    for k, (s, hp) in sorted(best.items()):
        print(f"{k:50s} {s:.4f} {hp}")


_bundles: dict = {}


def execute(cfg: RunConfig) -> dict:
    if cfg.dataset not in _bundles:
        _bundles[cfg.dataset] = load_dataset(cfg.dataset)
    bundle = _bundles[cfg.dataset]
    cfg.hp = resolve_hp(cfg)
    k = effective_k(cfg.dataset, cfg.k)
    train_idx = sample_kshot(bundle.train.labels, k, cfg.seed)
    split_name = "val" if cfg.phase == "hpsearch" else "test"
    eval_split = bundle.val if split_name == "val" else bundle.test

    if cfg.mode == "ft":
        from ..models.finetune import run_finetune
        y_prob, info = run_finetune(cfg, bundle, train_idx, eval_split)
    else:
        from ..models import linear_probe as lp
        feats = lp.load_or_extract(cfg.model, cfg.dataset, bundle)
        fn = lp.run_linear_probe if cfg.mode == "lp" else lp.run_knn
        assert np.array_equal(feats["y_" + split_name], eval_split.labels), "feature cache misaligned"
        y_prob, info = fn(cfg, feats, train_idx, split_name)

    if not np.isfinite(y_prob).all():
        raise FloatingPointError("non-finite y_prob (diverged run)")

    import torch
    return {
        "run_id": cfg.run_id,
        "config": cfg.to_dict(),
        "metrics": compute_metrics(eval_split.labels, y_prob),
        "n_labeled": int(len(train_idx)),
        "eval_split": split_name,
        "status": "ok",
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "env": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                "host": socket.gethostname()},
        **info,
        "_y_prob": y_prob,
        "_y_true": np.asarray(eval_split.labels),
    }


def run_queue(manifest: Path, datasets: set | None, modes: set | None) -> None:
    lines = [l for l in manifest.read_text().splitlines() if l.strip() and not l.startswith("#")]
    cfgs = [RunConfig.from_dict(json.loads(l)) for l in lines]
    cfgs = [c for c in cfgs if (not datasets or c.dataset in datasets) and (not modes or c.mode in modes)]
    todo = [c for c in cfgs if not (paths.RESULTS / f"{c.run_id}.json").exists()]
    print(f"{len(cfgs)} runs in manifest, {len(todo)} to do", flush=True)
    for i, cfg in enumerate(todo):
        out = paths.RESULTS / f"{cfg.run_id}.json"
        lock = out.with_suffix(".lock")
        if out.exists():
            continue
        try:  # atomic claim, so two pods sharing a volume never run the same config
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            continue
        if out.exists():
            lock.unlink(missing_ok=True)
            continue
        t0 = time.time()
        try:
            res = execute(cfg)
            y_prob = res.pop("_y_prob")
            np.savez_compressed(paths.PREDS / f"{cfg.run_id}.npz", y_prob=y_prob.astype(np.float32), y_true=res.pop("_y_true"))
            res["wall_seconds"] = time.time() - t0
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(res, indent=1))
            tmp.rename(out)
            m = res["metrics"]
            print(f"[{i + 1}/{len(todo)}] {cfg.run_id}  acc={m['acc']:.4f} f1={m['f1_macro']:.4f} "
                  f"bal={m['bal_acc']:.4f}  {res['wall_seconds']:.0f}s", flush=True)
        except Exception:
            err = paths.LOGS / "failed" / f"{cfg.run_id}.txt"
            err.parent.mkdir(exist_ok=True)
            err.write_text(traceback.format_exc())
            print(f"[{i + 1}/{len(todo)}] FAILED {cfg.run_id} -> {err}", flush=True)
        finally:
            lock.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--dataset", default="")
    ap.add_argument("--mode", default="")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--only-missing", action="store_true")
    a = ap.parse_args()
    if a.target == "select-hp":
        select_hp(Path(a.manifest) if a.manifest else None, a.only_missing)
    else:
        run_queue(Path(a.target), set(filter(None, a.dataset.split(","))), set(filter(None, a.mode.split(","))))
