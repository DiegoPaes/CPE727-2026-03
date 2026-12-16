"""Generates the tables and number macros of the report from ../analysis/*.csv and ../ood_results.

    uv run python report/gen_tables.py      -> report/gen/*.tex

Numbers in the text are macros: \\nm{key} (see gen/numeros.tex). A key that does not exist yet (extra
analyses still running) prints "(em andamento)". Decimal comma throughout.
"""
from __future__ import annotations

import ast
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
AN = REPO / "analysis"
ROOT = REPO / "ood_results"
GEN = HERE / "gen"
GEN.mkdir(exist_ok=True)
sys.path.insert(0, str(REPO / "src"))

KS = [5, 20, 100, 500]
DS = ["eurosat", "dermamnist_c"]
DSN = {"eurosat": "EuroSAT", "dermamnist_c": "DermaMNIST-C"}
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NAME = {
    "resnet18_scratch": "ResNet-18 do zero", "resnet50_sup": "ResNet-50 sup.", "resnet50_sup+reg": "ResNet-50 sup. + Regul.",
    "mae_in1k": "MAE IN-1k (Controle A)", "mae_cont": "MAE continuado", "dino_in1k": "DINO IN-1k (Controle B)",
    "dinov2": "DINOv2", "dino_in1k_cm": "DINO [CLS; média]", "dinov2_cm": "DINOv2 [CLS; média]",
    "ssl4eo_moco": "SSL4EO-S12 MoCo",
}
ORDER = ["resnet18_scratch", "resnet50_sup", "resnet50_sup+reg", "mae_in1k", "mae_cont", "dino_in1k", "dinov2",
         "dino_in1k_cm", "dinov2_cm", "ssl4eo_moco"]
MODE = {"lp": "linear probe", "knn": "kNN (20 vizinhos, cosseno)", "ft": "fine-tuning"}


def c(v: float, nd: int = 1) -> str:
    return f"{v:.{nd}f}".replace("-", "$-$").replace(".", "{,}")


def cs(v: float, nd: int = 1) -> str:
    return ("+" if v >= 0 else "") + c(v, nd)


def thou(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def kname(ds, k):
    return "todos" if ds == "dermamnist_c" and k == 500 else str(k)


summ = pd.read_csv(AN / "summary.csv")
cmp = pd.read_csv(AN / "comparisons.csv")
runs = pd.read_csv(AN / "runs.csv")
try:
    extra = pd.read_csv(AN / "extra_comparisons.csv")
except pd.errors.EmptyDataError:
    extra = pd.DataFrame()
M: dict[str, str] = {}


# ------------------------------------------------------------------------------------------------ macros
def macros():
    for r in summ.itertuples():
        key = f"{r.dataset}-{r.mode}-{r.model}-{r.k}"
        M[key] = c(r.mean)
        M[key + "-sd"] = c(r.sd)
        M[key + "-auc"] = c(r.auc)
        M[key + "-acc"] = c(r.acc)
    for r in cmp.itertuples():
        key = f"{r.comparison}-{r.dataset}-{r.mode}-{r.k}"
        M[key] = cs(r.diff)
        M[key + "-ci"] = f"[{c(r.lo)}; {c(r.hi)}]"
        M[key + "-full"] = f"{cs(r.diff)} p.p.\\ (IC 95\\%: [{c(r.lo)}; {c(r.hi)}]" + (", bootstrap" if r.ci == "bootstrap" else "") + ")"
        M[key + "-a"] = NAME[r.a]
        if "diff10" in cmp.columns and not pd.isna(getattr(r, "diff10", np.nan)):
            M[key + "-full10"] = f"{cs(r.diff10)} p.p.\\ (IC 95\\%: [{c(r.lo10)}; {c(r.hi10)}])"
    for mode, f in [("ft", "derma_recall_ft_full.csv"), ("lp", "derma_recall_lp_full.csv")]:
        r = pd.read_csv(AN / f)
        for row in r.itertuples():
            for cl in CLASSES:
                M[f"rec-{mode}-{row.model}-{cl}"] = c(getattr(row, cl), 0)
    # differences inside one model, used in the text (k=100 -> full set, LP on DermaMNIST-C)
    for m in ["dino_in1k", "mae_cont", "dinov2", "mae_in1k", "resnet50_sup"]:
        a = summ[(summ.dataset == "dermamnist_c") & (summ["mode"] == "lp") & (summ.model == m)].set_index("k")["mean"]
        M[f"lpdrop-{m}"] = cs(a[500] - a[100])
    # continued MAE: steps, images, minutes, loss change (mean of the first vs. last 100 logged points = 2.000 steps)
    for ds in DS:
        rows = list(csv.DictReader(open(ROOT / "logs" / f"mae_cont__{ds}.csv")))
        first = np.mean([float(x["loss"]) for x in rows[:100]])
        last = np.mean([float(x["loss"]) for x in rows[-100:]])
        M[f"mae-{ds}-steps"] = thou(int(rows[-1]["step"]))
        M[f"mae-{ds}-imgs"] = c(int(rows[-1]["images_seen"]) / 1e6, 2)
        M[f"mae-{ds}-min"] = c(float(rows[-1]["elapsed_s"]) / 60, 0)
        M[f"mae-{ds}-loss0"] = c(first, 4)
        M[f"mae-{ds}-loss1"] = c(last, 4)
        M[f"mae-{ds}-drop"] = c((last - first) / first * 100, 0)
    # cost
    ft = runs[runs["mode"] == "ft"]
    M["gpu-ft"] = c(ft.gpu_seconds.sum() / 3600)
    M["n-ft"] = thou(len(ft))
    M["n-main"] = thou(len(runs))
    hp = [json.loads(p.read_text()) for p in (ROOT / "results").glob("hpsearch__*.json")]
    M["n-hp"] = thou(sum(1 for f in (REPO / "configs").glob("*hpsearch.jsonl") for l in f.read_text().splitlines()
                         if l.strip() and not l.startswith("#")))
    M["gpu-hp"] = c(sum(h.get("gpu_seconds", 0) for h in hp) / 3600)
    mae_s = sum(float(list(csv.DictReader(open(ROOT / "logs" / f"mae_cont__{ds}.csv")))[-1]["elapsed_s"]) for ds in DS)
    M["gpu-mae"] = c(mae_s / 3600)
    n_plan = sum(1 for f in (REPO / "configs").glob("*.jsonl") for l in f.read_text().splitlines()
                 if l.strip() and not l.startswith("#"))
    M["n-plan"] = thou(n_plan)
    # extras: pooling and SSL4EO (paired), CKA
    if not extra.empty:
        for r in extra.itertuples():
            key = f"x-{r.a}-{r.b}-{r.dataset}-{r.mode}-{r.k}"
            M[key] = cs(r.diff)
            M[key + "-full"] = (f"{cs(r.diff)} p.p.\\ (determinístico)" if r.deterministic else
                                f"{cs(r.diff)} p.p.\\ (IC 95\\%: [{c(r.lo)}; {c(r.hi)}])")
    for ds in DS:
        f = AN / f"cka__{ds}.json"
        if f.exists():
            z = json.loads(f.read_text())
            for i, a in enumerate(z["models"]):
                for j, b in enumerate(z["models"]):
                    M[f"cka-{ds}-{a}-{b}"] = c(z["cka_std"][i][j], 2)
                    M[f"ckaraw-{ds}-{a}-{b}"] = c(z["cka_raw"][i][j], 2)
                M[f"toppc-{ds}-{a}"] = c(100 * z["top_pc_share"][a], 0)

    out = ["% generated by gen_tables.py: do not edit"]
    for k, v in M.items():
        out.append(f"\\expandafter\\def\\csname n@{k}\\endcsname{{{v}}}")
    has_extra = (not extra.empty) and (extra.a == "dinov2_cm").any()
    has_geo = (summ.model == "ssl4eo_moco").any()
    has10 = "diff10" in cmp.columns and cmp.diff10.notna().any()
    has_cka = (AN / "cka__eurosat.json").exists()
    for name, flag in [("extras", has_extra), ("geo", has_geo), ("dez", has10), ("cka", has_cka)]:
        out.append(f"\\global\\{name}{'true' if flag else 'false'}")
    (GEN / "numeros.tex").write_text("\n".join(out) + "\n")


# ------------------------------------------------------------------------------------------------ tables
def table_full(ds):
    lines = []
    for mode in ["lp", "knn", "ft"]:
        s = summ[(summ.dataset == ds) & (summ["mode"] == mode)]
        ms = [m for m in ORDER if m in set(s.model)]
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{MODE[mode]}}}}}\\\\")
        best = {k: s[s.k == k]["mean"].max() for k in KS}
        for m in ms:
            cells = []
            for k in KS:
                r = s[(s.model == m) & (s.k == k)]
                if r.empty:
                    cells.append("--")
                    continue
                r = r.iloc[0]
                t = f"{c(r['mean'])} $\\pm$ {c(r.sd)}"
                cells.append(f"\\textbf{{{t}}}" if abs(r["mean"] - best[k]) < 1e-9 else t)
            lines.append(f"\\quad {NAME[m]} & " + " & ".join(cells) + "\\\\")
        if mode != "ft":
            lines.append("\\addlinespace")
    head = ("\\begin{tabular}{lrrrr}\\toprule\n"
            f"modelo & $k$=5 & $k$=20 & $k$=100 & {'todos' if ds == 'dermamnist_c' else '$k$=500'}\\\\\\midrule\n")
    (GEN / f"tab_full_{ds}.tex").write_text(head + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\n")


def table_secondary():
    """EuroSAT accuracy and DermaMNIST-C AUC-macro (means), LP and FT."""
    lines = []
    for ds, col, lab in [("eurosat", "acc", "EuroSAT, acurácia (\\%)"), ("dermamnist_c", "auc", "DermaMNIST-C, AUC-macro (\\%)")]:
        lines.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{lab}}}}}\\\\")
        for m in ORDER[:7]:
            cells = []
            for mode in ["lp", "ft"]:
                for k in KS:
                    r = summ[(summ.dataset == ds) & (summ["mode"] == mode) & (summ.model == m) & (summ.k == k)]
                    cells.append(c(r.iloc[0][col]) if not r.empty else "--")
            lines.append(f"\\quad {NAME[m]} & " + " & ".join(cells) + "\\\\")
        lines.append("\\addlinespace")
    head = ("\\begin{tabular}{lrrrrrrrr}\\toprule\n"
            " & \\multicolumn{4}{c}{linear probe} & \\multicolumn{4}{c}{fine-tuning}\\\\\n"
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
            "modelo & 5 & 20 & 100 & 500/todos & 5 & 20 & 100 & 500/todos\\\\\\midrule\n")
    (GEN / "tab_secundarias.tex").write_text(head + "\n".join(lines[:-1]) + "\n\\bottomrule\\end{tabular}\n")


def table_comparisons():
    lines = []
    desc = {"C1": "MAE cont. $-$ MAE IN-1k", "C2": "MAE IN-1k $-$ DINO IN-1k", "C3": "DINOv2 $-$ DINO IN-1k",
            "C4": "melhor ViT SSL $-$ ResNet-50"}
    for which in ["C1", "C2", "C3", "C4"]:
        for i, k in enumerate(KS):
            cells = []
            for ds in DS:
                for mode in ["lp", "ft"]:
                    r = cmp[(cmp.comparison == which) & (cmp.dataset == ds) & (cmp["mode"] == mode) & (cmp.k == k)]
                    if r.empty:
                        cells.append("--")
                        continue
                    r = r.iloc[0]
                    t = f"{cs(r['diff'])} [{c(r.lo)}; {c(r.hi)}]" + ("$^\\dagger$" if r.ci == "bootstrap" else "")
                    sig = r.lo > 0 or r.hi < 0
                    cells.append(f"\\textbf{{{t}}}" if sig else t)
            first = f"\\multirow{{4}}{{*}}{{\\shortstack[l]{{\\textbf{{{which}}}\\\\{{\\scriptsize {desc[which]}}}}}}}" if i == 0 else ""
            lines.append(f"{first} & {'500/todos' if k == 500 else k} & " + " & ".join(cells) + "\\\\")
        if which != "C4":
            lines.append("\\midrule")
    head = ("\\begin{tabular}{llrrrr}\\toprule\n"
            " & & \\multicolumn{2}{c}{EuroSAT (F1-macro)} & \\multicolumn{2}{c}{DermaMNIST-C (acur.\\ bal.)}\\\\\n"
            "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
            "comparação & $k$ & LP & FT & LP & FT\\\\\\midrule\n")
    (GEN / "tab_comparacoes.tex").write_text(head + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\n")
    # which model is "best SSL ViT" per cell (C4)
    b = cmp[cmp.comparison == "C4"].groupby(["dataset", "mode"]).a.first()
    txt = "; ".join(f"{DSN[ds]}, {'LP' if mode == 'lp' else 'FT'}: {NAME[a]}" for (ds, mode), a in b.items())
    (GEN / "c4_melhor.tex").write_text(txt + "\n")


def table_recall():
    lines = []
    for mode, f in [("ft", "derma_recall_ft_full.csv"), ("lp", "derma_recall_lp_full.csv")]:
        r = pd.read_csv(AN / f)
        sup = ast.literal_eval(r.support.iloc[0])
        if mode == "ft":
            lines.append("imagens no teste & " + " & ".join(str(n) for n in sup) + "\\\\\\midrule")
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{MODE[mode]}}}}}\\\\")
        for m in ORDER:
            row = r[r.model == m]
            if row.empty:
                continue
            row = row.iloc[0]
            lines.append(f"\\quad {NAME[m]} & " + " & ".join(c(row[cl], 0) for cl in CLASSES) + "\\\\")
        if mode == "ft":
            lines.append("\\addlinespace")
    head = "\\begin{tabular}{lrrrrrrr}\\toprule\nclasse & " + " & ".join(CLASSES) + "\\\\\\midrule\n"
    (GEN / "tab_recall.tex").write_text(head + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\n")


def table_hp():
    from ood_ssl.experiments.manifest import FT_GRID, LP_GRID
    best = json.loads((ROOT / "logs" / "best_hp_all.json").read_text())

    def fmt(v):
        s = f"{v:g}"
        if "e" in s:
            m, e = s.split("e")
            return f"{m}\\cdot10^{{{int(e)}}}"
        return s.replace(".", "{,}")

    def mark(v, grid):
        t = f"${fmt(v)}$"
        return f"\\underline{{{t}}}" if len(grid) > 2 and v in (min(grid), max(grid)) else t

    rows = []
    for key in ["resnet18_scratch__ft", "resnet50_sup__ft", "resnet50_sup+reg__ft", "mae_in1k__ft", "dino_in1k__ft",
                "dinov2__ft", "resnet50_sup__lp", "mae_in1k__lp", "dino_in1k__lp", "dinov2__lp", "dino_in1k_cm__lp",
                "dinov2_cm__lp", "ssl4eo_moco__lp"]:
        model, mode = key.rsplit("__", 1)
        base = model.replace("+reg", "")
        g = FT_GRID[base] if mode == "ft" else LP_GRID
        if mode == "ft":
            grid = f"lr $\\in\\{{{'; '.join(fmt(v) for v in g['lr'])}\\}}$, wd $\\in\\{{{'; '.join(fmt(v) for v in g['wd'])}\\}}$"
        else:
            grid = f"$C\\in\\{{{'; '.join(fmt(v) for v in g['C'])}\\}}$"
        cells = []
        for ds in DS:
            b = best.get(f"{ds}__{key}")
            if b is None:
                cells.append("--")
            elif mode == "ft":
                cells.append(f"lr {mark(b['lr'], g['lr'])}, wd {mark(b['wd'], g['wd'])}")
            else:
                cells.append(f"$C$ = {mark(b['C'], g['C'])}")
        if all(x == "--" for x in cells):
            continue
        name = NAME[model] + (" (e MAE cont.)" if model == "mae_in1k" else "")
        rows.append(f"{name} & {mode.upper()} & {grid} & " + " & ".join(cells) + "\\\\")
    (GEN / "tab_hp.tex").write_text(
        "\\begin{tabular}{llp{6.2cm}ll}\\toprule\nmodelo & modo & grade & EuroSAT & DermaMNIST-C\\\\\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")


def table_extra():
    """Post hoc analyses: pooling (CLS vs [CLS; mean]) and SSL4EO, paired differences on the LP and kNN."""
    if extra.empty:
        (GEN / "tab_extra.tex").write_text("\\textit{(em andamento)}\n")
        return
    pairs = [("dino_in1k_cm", "dino_in1k"), ("dinov2_cm", "dinov2"), ("dinov2_cm", "dino_in1k_cm"),
             ("ssl4eo_moco", "mae_cont"), ("ssl4eo_moco", "resnet50_sup")]
    lines = []
    for a, b in pairs:
        for ds in DS:
            for mode in ["lp", "knn"]:
                s = extra[(extra.a == a) & (extra.b == b) & (extra.dataset == ds) & (extra["mode"] == mode)]
                if s.empty:
                    continue
                cells = []
                for k in KS:
                    r = s[s.k == k]
                    if r.empty:
                        cells.append("--")
                        continue
                    r = r.iloc[0]
                    if r.deterministic:
                        cells.append(f"{cs(r['diff'])}$^\\ddagger$")
                        continue
                    t = f"{cs(r['diff'])} [{c(r.lo)}; {c(r.hi)}]"
                    cells.append(f"\\textbf{{{t}}}" if (r.lo > 0 or r.hi < 0) else t)
                lines.append(f"{NAME[a]} $-$ {NAME[b]} & {DSN[ds]} & {mode.upper()} & " + " & ".join(cells) + "\\\\")
    (GEN / "tab_extra.tex").write_text(
        "\\begin{tabular}{lllrrrr}\\toprule\ncomparação & conjunto & modo & $k$=5 & $k$=20 & $k$=100 & 500/todos\\\\\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\n")


def table_ten_seeds():
    if not ("diff10" in cmp.columns and cmp.diff10.notna().any()):
        (GEN / "tab_dez.tex").write_text("\\textit{(em andamento)}\n")
        return
    lines = []
    for which in ["C1", "C2", "C3", "C4"]:
        for mode in ["lp", "ft"]:
            for k in [5, 20]:
                r = cmp[(cmp.comparison == which) & (cmp.dataset == "dermamnist_c") & (cmp["mode"] == mode) & (cmp.k == k)]
                if r.empty or pd.isna(r.iloc[0].diff10):
                    continue
                r = r.iloc[0]
                t5 = f"{cs(r['diff'])} [{c(r.lo)}; {c(r.hi)}]"
                t10 = f"{cs(r.diff10)} [{c(r.lo10)}; {c(r.hi10)}]"
                t5 = f"\\textbf{{{t5}}}" if (r.lo > 0 or r.hi < 0) else t5
                t10 = f"\\textbf{{{t10}}}" if (r.lo10 > 0 or r.hi10 < 0) else t10
                lines.append(f"{which} & {mode.upper()} & {k} & {t5} & {t10}\\\\")
    (GEN / "tab_dez.tex").write_text(
        "\\begin{tabular}{lllrr}\\toprule\ncomparação & modo & $k$ & 5 sementes & 10 sementes\\\\\\midrule\n"
        + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\n")


def table_cka():
    out = []
    for ds in DS:
        f = AN / f"cka__{ds}.json"
        if not f.exists():
            continue
        z = json.loads(f.read_text())
        n = z["models"]
        ab = {"resnet50_sup": "R50", "mae_in1k": "MAE", "mae_cont": "MAE cont.", "dino_in1k": "DINO", "dinov2": "DINOv2",
              "ssl4eo_moco": "SSL4EO"}
        lines = [f"\\multicolumn{{{len(n) + 1}}}{{l}}{{\\textit{{{DSN[ds]}}}}}\\\\",
                 " & " + " & ".join(ab.get(m, m) for m in n) + "\\\\\\midrule"]
        for i, a in enumerate(n):
            lines.append(ab.get(a, a) + " & " + " & ".join(c(z["cka_std"][i][j], 2) if j <= i else ""
                                                          for j in range(len(n))) + "\\\\")
        out.append(f"\\begin{{tabular}}{{l{'r' * len(n)}}}\\toprule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}")
    (GEN / "tab_cka.tex").write_text("\n\\hspace{0.6em}\n".join(out) + "\n" if out else "\\textit{(em andamento)}\n")


if __name__ == "__main__":
    macros()
    for ds in DS:
        table_full(ds)
    table_secondary()
    table_comparisons()
    table_recall()
    table_hp()
    table_extra()
    table_ten_seeds()
    table_cka()
    print("ok", len(M), "macros;", sorted(p.name for p in GEN.glob("*.tex")))
