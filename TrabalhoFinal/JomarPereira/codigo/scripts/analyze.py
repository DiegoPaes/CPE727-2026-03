"""Analysis of all runs: tables, paired comparisons C1-C4, per-class recall and figures.

    uv run python scripts/analyze.py [--root ood_results] [--out analysis]

Reads {root}/results/*.json and {root}/results/preds/*.npz; writes CSV/JSON tables and PDF figures to --out.
Every number on the slides and in the report comes from these files.
"""
from __future__ import annotations

import argparse
import logging
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PRIMARY = {"eurosat": "f1_macro", "dermamnist_c": "bal_acc"}
DS_NAME = {"eurosat": "EuroSAT", "dermamnist_c": "DermaMNIST-C"}
KS = [5, 20, 100, 500]
MAIN_SEEDS = range(5)

# Display names (Portuguese, as on the slides) and colours (DEXPI theme + greys)
LABEL = {
    "resnet18_scratch": "ResNet-18 do zero",
    "resnet50_sup": "ResNet-50 sup.",
    "resnet50_sup+reg": "ResNet-50 sup. + Regul.",
    "mae_cont": "MAE continuado",
    "mae_in1k": "MAE IN-1k (Controle A)",
    "dino_in1k": "DINO IN-1k (Controle B)",
    "dinov2": "DINOv2",
    "dino_in1k_cm": "DINO [CLS; média]",
    "dinov2_cm": "DINOv2 [CLS; média]",
    "ssl4eo_moco": "SSL4EO-S12 MoCo",
}
COLOR = {
    "resnet18_scratch": "#9A9A9A",
    "resnet50_sup": "#C94A4A",
    "resnet50_sup+reg": "#9E3636",
    "mae_cont": "#2F8A6E",
    "mae_in1k": "#8CCFB8",
    "dino_in1k": "#2A578B",
    "dinov2": "#8FB8DE",
    "dino_in1k_cm": "#2A578B",
    "dinov2_cm": "#8FB8DE",
    "ssl4eo_moco": "#B8860B",
}

MARK = {"resnet18_scratch": "v", "resnet50_sup": "^", "mae_cont": "o", "mae_in1k": "o", "dino_in1k": "s",
        "dinov2": "D", "ssl4eo_moco": "P"}

# Paired comparisons declared in the proposal (a - b)
COMPARISONS = {
    "C1": ("mae_cont", "mae_in1k", "dados do domínio (MAE continuado − Controle A)"),
    "C2": ("mae_in1k", "dino_in1k", "objetivo, dado fixo (MAE − DINO, ImageNet-1k)"),
    "C3": ("dinov2", "dino_in1k", "escala (DINOv2 − DINO)"),
    "C4": ("best_ssl", "resnet50_sup", "melhor ViT SSL − ResNet-50 supervisionada"),
}
DERMA_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def load(root: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((root / "results").glob("main__*.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        rows.append({
            "run_id": r["run_id"], "dataset": c["dataset"],
            "model": c["model"] + ("+reg" if c["regul"] else ""), "mode": c["mode"], "k": c["k"], "seed": c["seed"],
            **r["metrics"], "gpu_seconds": r.get("gpu_seconds", np.nan), "n_labeled": r["n_labeled"],
        })
    df = pd.DataFrame(rows)
    df["primary"] = [getattr(row, PRIMARY[row.dataset]) for row in df.itertuples()]
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df[df.seed.isin(MAIN_SEEDS)].groupby(["dataset", "mode", "model", "k"])
    out = g.agg(mean=("primary", "mean"), sd=("primary", "std"), n=("primary", "size"),
                auc=("auc_macro", "mean"), acc=("acc", "mean")).reset_index()
    out[["mean", "sd", "auc", "acc"]] *= 100
    return out


def paired(df: pd.DataFrame, ds: str, mode: str, a: str, b: str, k: int, seeds=MAIN_SEEDS) -> dict | None:
    sub = df[(df.dataset == ds) & (df["mode"] == mode) & (df.k == k) & df.seed.isin(seeds)]
    pa = sub[sub.model == a].set_index("seed").primary
    pb = sub[sub.model == b].set_index("seed").primary
    common = pa.index.intersection(pb.index)
    if len(common) < 2:
        return None
    d = (pa[common] - pb[common]).to_numpy() * 100
    m, s, n = d.mean(), d.std(ddof=1), len(d)
    h = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n) if s >= 1e-9 else 0.0
    return {"diff": m, "lo": m - h, "hi": m + h, "n": n, "deterministic": bool(s < 1e-9)}


def best_ssl(summ: pd.DataFrame, ds: str, mode: str) -> str:
    """Best SSL ViT for C4, chosen on the mean over all k (declared rule: best ViT SSL of the mode)."""
    cand = ["mae_cont", "mae_in1k", "dino_in1k", "dinov2"]
    s = summ[(summ.dataset == ds) & (summ["mode"] == mode) & summ.model.isin(cand)]
    return s.groupby("model")["mean"].mean().idxmax()


def bootstrap_test(root: Path, run_a: str, run_b: str, ds: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap over test images of the difference in the primary metric (for deterministic cells)."""
    from sklearn.metrics import balanced_accuracy_score, f1_score
    za, zb = np.load(root / "results" / "preds" / f"{run_a}.npz"), np.load(root / "results" / "preds" / f"{run_b}.npz")
    y = za["y_true"]
    pa, pb = za["y_prob"].argmax(1), zb["y_prob"].argmax(1)
    metric = (lambda t, p: f1_score(t, p, average="macro")) if ds == "eurosat" else balanced_accuracy_score
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        diffs.append(metric(y[i], pa[i]) - metric(y[i], pb[i]))
    diffs = np.array(diffs) * 100
    return {"diff": (metric(y, pa) - metric(y, pb)) * 100, "lo": float(np.percentile(diffs, 2.5)),
            "hi": float(np.percentile(diffs, 97.5))}


def per_class_recall(root: Path, df: pd.DataFrame, ds: str, mode: str, k: int) -> pd.DataFrame:
    from sklearn.metrics import confusion_matrix
    rows = []
    for model in df[(df.dataset == ds) & (df["mode"] == mode) & (df.k == k)].model.unique():
        recs, cms = [], []
        for s in MAIN_SEEDS:
            rid = df[(df.dataset == ds) & (df["mode"] == mode) & (df.k == k) & (df.model == model) & (df.seed == s)].run_id
            if rid.empty:
                continue
            z = np.load(root / "results" / "preds" / f"{rid.iloc[0]}.npz")
            cm = confusion_matrix(z["y_true"], z["y_prob"].argmax(1), labels=range(z["y_prob"].shape[1]))
            cms.append(cm)
            recs.append(np.diag(cm) / cm.sum(1))
        if recs:
            r = np.mean(recs, 0) * 100
            rows.append({"model": model, **{c: v for c, v in zip(DERMA_CLASSES, r)}, "support": cms[0].sum(1).tolist()})
    return pd.DataFrame(rows)


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean(0)
    y = y - y.mean(0)
    return float(np.linalg.norm(x.T @ y) ** 2 / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def _top_share(x: np.ndarray) -> float:
    ev = np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2
    return ev[0] / ev.sum()


# ---------------------------------------------------------------------------------------------- figures
def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
        "xtick.color": "#444444", "ytick.color": "#444444", "axes.labelcolor": "#222222",
        "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.6, "pdf.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def fig_curves(summ: pd.DataFrame, out: Path, mode: str, models: list[str], fname: str, ylims=None):
    import matplotlib.pyplot as plt
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.3))
    for ax, ds in zip(axes, ["eurosat", "dermamnist_c"]):
        for m in models:
            s = summ[(summ.dataset == ds) & (summ["mode"] == mode) & (summ.model == m)].sort_values("k")
            if s.empty:
                continue
            x = np.arange(len(s))
            ax.plot(x, s["mean"], marker=MARK.get(m.split("+")[0].replace("_cm", ""), "o"), ms=3.5, lw=1.4, color=COLOR[m], label=LABEL[m],
                    ls="--" if m.endswith("_cm") or m == "resnet18_scratch" else "-")
            ax.fill_between(x, s["mean"] - s["sd"], s["mean"] + s["sd"], color=COLOR[m], alpha=0.15, lw=0)
        ax.set_xticks(range(4), ["5", "20", "100", "500" if ds == "eurosat" else "todos"])
        ax.set_xlabel("rótulos por classe")
        ax.set_ylabel("F1-macro (%)" if ds == "eurosat" else "acurácia balanceada (%)")
        ax.set_title(DS_NAME[ds], color="#1F3F66", loc="left", fontweight="bold")
        if ylims:
            ax.set_ylim(*ylims[ds])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=min(len(models), 4), frameon=False, bbox_to_anchor=(0.5, -0.02),
               columnspacing=1.2, handlelength=2.2)
    fig.savefig(out / fname)
    plt.close(fig)


def fig_forest(cmp: pd.DataFrame, out: Path, which: str, fname: str):
    import matplotlib.pyplot as plt
    _style()
    s = cmp[cmp.comparison == which]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 1.9))
    for ax, ds in zip(axes, ["eurosat", "dermamnist_c"]):
        for j, (mode, col, off) in enumerate([("lp", "#2A578B", -0.12), ("ft", "#2F8A6E", 0.12)]):
            t = s[(s.dataset == ds) & (s["mode"] == mode)].set_index("k").reindex(KS)
            y = np.arange(4) + off
            ax.errorbar(t["diff"], y, xerr=[t["diff"] - t.lo, t.hi - t["diff"]], fmt="o", ms=3.5, color=col,
                        capsize=2, lw=1.1, label={"lp": "linear probe", "ft": "fine-tuning"}[mode])
        ax.axvline(0, color="#666666", lw=0.8)
        ax.set_yticks(range(4), ["k=5", "k=20", "k=100", "k=500" if ds == "eurosat" else "todos"])
        ax.set_ylim(3.5, -0.5)
        ax.set_xlabel("diferença (p.p.), IC 95%")
        ax.set_title(DS_NAME[ds], color="#1F3F66", loc="left", fontweight="bold")
        ax.grid(axis="y", visible=False)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.savefig(out / fname)
    plt.close(fig)


def fig_mae_loss(root: Path, out: Path):
    import matplotlib.pyplot as plt
    _style()
    fig, ax = plt.subplots(figsize=(3.0, 1.9))
    for ds, col in [("eurosat", "#2A578B"), ("dermamnist_c", "#C94A4A")]:
        f = root / "logs" / f"mae_cont__{ds}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        step = d.columns[0]
        loss = [c for c in d.columns if "loss" in c][0]
        ax.plot(d[step], d[loss].rolling(20, min_periods=1).mean(), color=col, lw=1.2, label=DS_NAME[ds])
    ax.set_xlabel("passo")
    ax.set_ylabel("perda de reconstrução")
    ax.legend(frameon=False)
    fig.savefig(out / "mae_loss.pdf")
    plt.close(fig)


def fig_confusion(root: Path, df: pd.DataFrame, out: Path, model: str, mode: str = "ft"):
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    _style()
    cms = []
    for s in MAIN_SEEDS:
        rid = df[(df.dataset == "dermamnist_c") & (df["mode"] == mode) & (df.k == 500) & (df.model == model) & (df.seed == s)].run_id
        z = np.load(root / "results" / "preds" / f"{rid.iloc[0]}.npz")
        cm = confusion_matrix(z["y_true"], z["y_prob"].argmax(1), labels=range(7))
        cms.append(cm / cm.sum(1, keepdims=True))
    cm = np.mean(cms, 0) * 100
    fig, ax = plt.subplots(figsize=(2.6, 2.3))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if cm[i, j] > 55 else "#222222")
    ax.set_xticks(range(7), DERMA_CLASSES, rotation=45)
    ax.set_yticks(range(7), DERMA_CLASSES)
    ax.set_xlabel("previsto")
    ax.set_ylabel("verdadeiro")
    ax.grid(False)
    fig.savefig(out / f"confusao_{model}.pdf")
    plt.close(fig)


def main():
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="ood_results")
    ap.add_argument("--out", default="analysis")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(exist_ok=True)

    df = load(root)
    df.to_csv(out / "runs.csv", index=False)
    summ = summary(df)
    summ.to_csv(out / "summary.csv", index=False)

    # C1-C4, paired over seeds 0-4; DermaMNIST-C k=5/20 also over seeds 0-9 when the extra seeds exist
    rows = []
    for ds in ["eurosat", "dermamnist_c"]:
        for mode in ["lp", "ft"]:
            for name, (a_, b_, desc) in COMPARISONS.items():
                a_m = best_ssl(summ, ds, mode) if a_ == "best_ssl" else a_
                for k in KS:
                    r = paired(df, ds, mode, a_m, b_, k)
                    if r is None:
                        continue
                    row = {"comparison": name, "desc": desc, "dataset": ds, "mode": mode, "k": k, "a": a_m, "b": b_, **r}
                    if r["deterministic"]:  # LP on the full DermaMNIST-C set: same subset for every seed
                        ra = df[(df.dataset == ds) & (df["mode"] == mode) & (df.k == k) & (df.model == a_m) & (df.seed == 0)].run_id.iloc[0]
                        rb = df[(df.dataset == ds) & (df["mode"] == mode) & (df.k == k) & (df.model == b_) & (df.seed == 0)].run_id.iloc[0]
                        bt = bootstrap_test(root, ra, rb, ds)
                        row |= {"lo": bt["lo"], "hi": bt["hi"], "ci": "bootstrap"}
                    else:
                        row["ci"] = "t (sementes)"
                    if ds == "dermamnist_c" and k in (5, 20):
                        r10 = paired(df, ds, mode, a_m, b_, k, seeds=range(10))
                        if r10 and r10["n"] == 10:
                            row |= {"diff10": r10["diff"], "lo10": r10["lo"], "hi10": r10["hi"]}
                    rows.append(row)
    cmp = pd.DataFrame(rows)
    cmp.to_csv(out / "comparisons.csv", index=False)

    # Extra analyses: pooling robustness and SSL4EO vs the reference models
    extra = []
    for ds in ["eurosat", "dermamnist_c"]:
        for mode in ["lp", "knn"]:
            for a_, b_ in [("dino_in1k_cm", "dino_in1k"), ("dinov2_cm", "dinov2"), ("dinov2_cm", "dino_in1k_cm"),
                           ("ssl4eo_moco", "mae_cont"), ("ssl4eo_moco", "resnet50_sup")]:
                for k in KS:
                    r = paired(df, ds, mode, a_, b_, k)
                    if r:
                        extra.append({"dataset": ds, "mode": mode, "a": a_, "b": b_, "k": k, **r})
    pd.DataFrame(extra).to_csv(out / "extra_comparisons.csv", index=False)

    # CKA between frozen test features (from scripts/cka.py on the pod): raw and after per-dimension standardisation
    # (the linear probe standardises; MAE mean-pooled features have one direction with ~90% of the variance, which
    # dominates raw linear CKA)
    for ds in ["eurosat", "dermamnist_c"]:
        f = root / "analysis" / f"testfeats__{ds}.npz"
        if f.exists():
            z = np.load(f)
            names = [n for n in z.files if n != "y"]
            X = {n: z[n].astype(np.float64) for n in names}
            S = {n: (v - v.mean(0)) / (v.std(0) + 1e-6) for n, v in X.items()}
            out_ = {"models": names,
                    "cka_raw": [[linear_cka(X[a], X[b]) for b in names] for a in names],
                    "cka_std": [[linear_cka(S[a], S[b]) for b in names] for a in names],
                    "top_pc_share": {n: float(_top_share(X[n])) for n in names}}
            (out / f"cka__{ds}.json").write_text(json.dumps(out_, indent=1))

    rec = per_class_recall(root, df, "dermamnist_c", "ft", 500)
    rec.to_csv(out / "derma_recall_ft_full.csv", index=False)
    rec_lp = per_class_recall(root, df, "dermamnist_c", "lp", 500)
    rec_lp.to_csv(out / "derma_recall_lp_full.csv", index=False)

    # Crossover: smallest k at which the best supervised FT is within the CI of the best SSL FT
    gpu = df.groupby(["dataset", "mode", "model"]).gpu_seconds.sum().div(3600).round(2).reset_index()
    gpu.to_csv(out / "gpu_hours.csv", index=False)

    base = ["resnet18_scratch", "resnet50_sup", "mae_in1k", "mae_cont", "dino_in1k", "dinov2"]
    fig_curves(summ, out, "lp", ["resnet50_sup", "mae_in1k", "mae_cont", "dino_in1k", "dinov2"], "curvas_lp.pdf")
    fig_curves(summ, out, "ft", base + ["resnet50_sup+reg"], "curvas_ft.pdf")
    fig_curves(summ, out, "knn", ["resnet50_sup", "mae_in1k", "mae_cont", "dino_in1k", "dinov2"], "curvas_knn.pdf")
    if (summ.model == "dinov2_cm").any():
        fig_curves(summ, out, "lp", ["dino_in1k", "dinov2", "dino_in1k_cm", "dinov2_cm", "mae_cont"], "curvas_lp_pooling.pdf")
    for c in ["C1", "C2", "C3", "C4"]:
        fig_forest(cmp, out, c, f"forest_{c}.pdf")
    fig_mae_loss(root, out)
    for m in ["mae_cont", "dinov2", "resnet50_sup"]:
        fig_confusion(root, df, out, m)

    # Console report
    pd.set_option("display.width", 200, "display.max_rows", 400)
    piv = summ.assign(v=summ["mean"].round(1).astype(str) + "±" + summ.sd.round(1).astype(str)) \
        .pivot_table(index=["dataset", "mode", "model"], columns="k", values="v", aggfunc="first")
    print(piv.to_string())
    print(cmp[["comparison", "dataset", "mode", "k", "a", "diff", "lo", "hi", "ci"]].round(1).to_string(index=False))
    print(rec.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
