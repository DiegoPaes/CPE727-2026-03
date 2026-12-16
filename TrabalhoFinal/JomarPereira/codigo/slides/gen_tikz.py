"""Generates the TikZ charts and tables of the slides from ../analysis/*.csv (written by scripts/analyze.py).

    uv run python slides/gen_tikz.py      -> slides/gen/*.tex

Each chart is drawn in local coordinates (cm), origin at its lower-left corner; main.tex places it with
\\begin{scope}[shift={(x,y)}] \\input{gen/...} \\end{scope}. Numbers use the decimal comma.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AN = HERE.parent / "analysis"
GEN = HERE / "gen"
GEN.mkdir(exist_ok=True)

KS = [5, 20, 100, 500]
COL = {  # xcolor names defined in main.tex
    "resnet18_scratch": "cScratch", "resnet50_sup": "cSup", "resnet50_sup+reg": "cReg",
    "mae_cont": "cMaeC", "mae_in1k": "cMaeA", "dino_in1k": "cDino", "dinov2": "cDinov2",
    "dino_in1k_cm": "cDino", "dinov2_cm": "cDinov2", "ssl4eo_moco": "cGeo",
}
SHORT = {
    "resnet18_scratch": "ResNet-18 do zero", "resnet50_sup": "ResNet-50 sup.", "resnet50_sup+reg": "ResNet-50 + Regul.",
    "mae_cont": "MAE continuado", "mae_in1k": "MAE IN-1k", "dino_in1k": "DINO IN-1k", "dinov2": "DINOv2",
    "dino_in1k_cm": "DINO [CLS;\\,média]", "dinov2_cm": "DINOv2 [CLS;\\,média]", "ssl4eo_moco": "SSL4EO MoCo",
}
DASHED = {"resnet18_scratch", "mae_in1k", "dino_in1k_cm", "dinov2_cm"}


def c(v: float, nd: int = 1) -> str:
    """Decimal comma, sign kept: 3.25 -> 3{,}3."""
    s = f"{v:.{nd}f}".replace("-", "$-$")
    return s.replace(".", "{,}")


def cs(v: float, nd: int = 1) -> str:
    """Signed: +3{,}3 / $-$1{,}2."""
    return ("+" if v >= 0 else "") + c(v, nd)


summ = pd.read_csv(AN / "summary.csv")
cmp = pd.read_csv(AN / "comparisons.csv")
extra = pd.read_csv(AN / "extra_comparisons.csv") if (AN / "extra_comparisons.csv").stat().st_size > 5 else pd.DataFrame()


def series(ds, mode, model):
    s = summ[(summ.dataset == ds) & (summ["mode"] == mode) & (summ.model == model)].set_index("k").reindex(KS)
    return s["mean"].to_numpy(), s["sd"].to_numpy()


# ------------------------------------------------------------------------------------------------ curves
def curves(ds, mode, models, w, h, ylo, yhi, yticks, label_right=True, fname=None, highlight=()):
    """Label-efficiency chart: x = k (categorical, 4 points), y = primary metric (%), mean +- sd band."""
    L = []
    X = [0.25 + i * (w - 0.5 - (1.55 if label_right else 0)) / 3 for i in range(4)]
    Y = lambda v: (v - ylo) / (yhi - ylo) * h
    L.append(f"\\draw[gray!50, line width=0.3pt] (0, {h:.3f}) -- (0, 0) -- ({X[-1] + 0.25:.3f}, 0);")
    for t in yticks:
        L.append(f"\\draw[gray!18, line width=0.3pt] (0, {Y(t):.3f}) -- ({X[-1] + 0.25:.3f}, {Y(t):.3f});")
        L.append(f"\\node[eixo, anchor=east, inner sep=1pt] at (0, {Y(t):.3f}) {{{t}}};")
    for x, k in zip(X, KS):
        lab = "todos" if (ds == "dermamnist_c" and k == 500) else str(k)
        L.append(f"\\node[eixo, anchor=north, inner sep=1.5pt] at ({x:.3f}, 0) {{{lab}}};")
    ends = []
    for m in models:
        mu, sd = series(ds, mode, m)
        if np.isnan(mu).all():
            continue
        col = COL[m]
        band_up = " -- ".join(f"({x:.3f}, {Y(min(yhi, a + b)):.3f})" for x, a, b in zip(X, mu, sd))
        band_dn = " -- ".join(f"({x:.3f}, {Y(max(ylo, a - b)):.3f})" for x, a, b in reversed(list(zip(X, mu, sd))))
        L.append(f"\\fill[{col}, opacity=0.13] {band_up} -- {band_dn} -- cycle;")
        style = "dashed, " if m in DASHED else ""
        lw = "1.1pt" if m in highlight or not highlight else "0.7pt"
        pts = " -- ".join(f"({x:.3f}, {Y(a):.3f})" for x, a in zip(X, mu))
        L.append(f"\\draw[{col}, {style}line width={lw}, line join=round] {pts};")
        for x, a in zip(X, mu):
            L.append(f"\\fill[{col}] ({x:.3f}, {Y(a):.3f}) circle (1.15pt);")
        ends.append([Y(mu[-1]), m, mu[-1]])
    if label_right:  # end labels, nudged apart and kept inside [0, h + 0.15]
        ends.sort()
        gap = 0.165
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        top = h + 0.15
        if ends and ends[-1][0] > top:
            ends[-1][0] = top
            for i in range(len(ends) - 2, -1, -1):
                ends[i][0] = min(ends[i][0], ends[i + 1][0] - gap)
        for y, m, v in ends:
            L.append(f"\\node[anchor=west, inner sep=0pt, font=\\fontsize{{4.6}}{{5}}\\selectfont, text={COL[m]}] "
                     f"at ({X[-1] + 0.12:.3f}, {y:.3f}) {{\\textbf{{{c(v)}}} {SHORT[m]}}};")
    out = "\n".join(L) + "\n"
    if fname:
        (GEN / fname).write_text(out)
    return out


# ------------------------------------------------------------------------------------------------ forest
def forest(which, ds, w, h, xlo, xhi, xticks, fname, src=None, a=None, b=None, modes=("lp", "ft")):
    """Paired differences a - b (p.p.) with 95% CI; rows = k, two marks per row (LP above, FT below)."""
    src = cmp if src is None else src
    L = []
    X = lambda v: (min(max(v, xlo), xhi) - xlo) / (xhi - xlo) * w
    rows = len(KS)
    dy = h / rows
    L.append(f"\\draw[gray!50, line width=0.3pt] (0, 0) -- ({w:.3f}, 0);")
    for t in xticks:
        L.append(f"\\draw[gray!18, line width=0.3pt] ({X(t):.3f}, 0) -- ({X(t):.3f}, {h:.3f});")
        L.append(f"\\node[eixo, anchor=north, inner sep=1.5pt] at ({X(t):.3f}, 0) {{{c(t, 0) if t else '0'}}};")
    L.append(f"\\draw[gray!70, line width=0.5pt] ({X(0):.3f}, 0) -- ({X(0):.3f}, {h:.3f});")
    for i, k in enumerate(KS):
        yc = h - (i + 0.5) * dy
        lab = "todos" if (ds == "dermamnist_c" and k == 500) else f"k={k}"
        L.append(f"\\node[eixo, anchor=east, inner sep=2pt] at (0, {yc:.3f}) {{{lab}}};")
        for j, mode in enumerate(modes):
            if which is not None:
                r = src[(src.comparison == which) & (src.dataset == ds) & (src["mode"] == mode) & (src.k == k)]
            else:
                r = src[(src.a == a) & (src.b == b) & (src.dataset == ds) & (src["mode"] == mode) & (src.k == k)]
            if r.empty:
                continue
            r = r.iloc[0]
            y = yc + (0.13 if j == 0 else -0.13) * (1 if len(modes) == 2 else 0)
            col = {"lp": "cLP", "ft": "cFT", "knn": "cKNN"}[mode]
            sig = (r.lo > 0) or (r.hi < 0)
            L.append(f"\\draw[{col}, line width=0.8pt] ({X(r.lo):.3f}, {y:.3f}) -- ({X(r.hi):.3f}, {y:.3f});")
            for e in (r.lo, r.hi):
                L.append(f"\\draw[{col}, line width=0.6pt] ({X(e):.3f}, {y - 0.05:.3f}) -- ({X(e):.3f}, {y + 0.05:.3f});")
            fill = col if sig else "white"
            L.append(f"\\filldraw[draw={col}, fill={fill}, line width=0.6pt] ({X(r['diff']):.3f}, {y:.3f}) circle (1.5pt);")
            # label: right of the CI if it fits (a little past the axis end is fine), else left of it if it
            # clears the k labels, else above the marker
            est = 0.08 * len(cs(r["diff"]).replace("$-$", "-").replace("{,}", ",")) + 0.05
            right = X(max(r.hi, r['diff'])) + 0.04
            left = X(min(r.lo, r['diff'])) - 0.04
            if right + est <= w + 0.15:
                pos = f"anchor=west] at ({right:.3f}, {y:.3f})"
            elif left - est >= 0.05:
                pos = f"anchor=east] at ({left:.3f}, {y:.3f})"
            else:
                pos = f"anchor=south] at ({X(r['diff']):.3f}, {y + 0.04:.3f})"
            L.append(f"\\node[inner sep=1pt, font=\\tiny{'' if not sig else '\\bfseries'}, text={col}, {pos} "
                     f"{{{cs(r['diff'])}}};")
    (GEN / fname).write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------------------------------------ tables
def table_full(ds, fname):
    """Backup: mean +- sd per model x k, LP / kNN / FT."""
    order = ["resnet18_scratch", "resnet50_sup", "resnet50_sup+reg", "mae_in1k", "mae_cont", "dino_in1k", "dinov2",
             "dino_in1k_cm", "dinov2_cm", "ssl4eo_moco"]
    lines = []
    for mode, name in [("lp", "linear probe"), ("knn", "kNN (k=20, cosseno)"), ("ft", "fine-tuning")]:
        s = summ[(summ.dataset == ds) & (summ["mode"] == mode)]
        ms = [m for m in order if m in set(s.model)]
        if not ms:
            continue
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\textcolor{{dexpiBlueDark}}{{\\bfseries {name}}}}}\\\\")
        best = {k: s[s.k == k]["mean"].max() for k in KS}
        for m in ms:
            cells = []
            for k in KS:
                r = s[(s.model == m) & (s.k == k)]
                if r.empty:
                    cells.append("--")
                    continue
                r = r.iloc[0]
                txt = f"{c(r['mean'])} $\\pm$ {c(r.sd)}"
                cells.append(f"\\textbf{{{txt}}}" if abs(r["mean"] - best[k]) < 1e-9 else txt)
            lines.append(f"\\textcolor{{{COL[m]}}}{{$\\bullet$}} {SHORT[m]} & " + " & ".join(cells) + "\\\\")
    last = "todos" if ds == "dermamnist_c" else "500"
    head = ("\\begin{tabular}{lrrrr}\\toprule\n modelo & k=5 & k=20 & k=100 & " + last + "\\\\\\midrule\n")
    (GEN / fname).write_text(head + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\n")


def recall_table(fname, src="derma_recall_ft_full.csv"):
    r = pd.read_csv(AN / src)
    classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    support = eval(r.support.iloc[0])
    order = ["resnet18_scratch", "resnet50_sup", "resnet50_sup+reg", "mae_in1k", "mae_cont", "dino_in1k", "dinov2"]
    lines = ["\\begin{tabular}{l" + "r" * 7 + "}\\toprule",
             "classe & " + " & ".join(classes) + "\\\\",
             "{\\color{gray}imagens no teste} & " + " & ".join(f"{{\\color{{gray}}{n}}}" for n in support) + "\\\\\\midrule"]
    for m in order:
        row = r[r.model == m]
        if row.empty:
            continue
        row = row.iloc[0]
        cells = []
        for cl in classes:
            v = row[cl]
            shade = int(min(60, max(0, (v - 40) * 1.0)))
            cells.append(f"\\cellcolor{{dexpiBlue!{shade}}}{{{'\\color{white}' if shade > 40 else ''}{c(v, 0)}}}")
        lines.append(f"\\textcolor{{{COL[m]}}}{{$\\bullet$}} {SHORT[m]} & " + " & ".join(cells) + "\\\\")
    lines.append("\\bottomrule\\end{tabular}")
    (GEN / fname).write_text("\n".join(lines) + "\n")


def numbers(fname):
    """Macros with the headline numbers quoted in the text of the slides: \\num{name}."""
    d = {}

    def get(which, ds, mode, k, col="diff"):
        r = cmp[(cmp.comparison == which) & (cmp.dataset == ds) & (cmp["mode"] == mode) & (cmp.k == k)]
        return r.iloc[0][col]

    for which in ["C1", "C2", "C3", "C4"]:
        for ds, dn in [("eurosat", "eu"), ("dermamnist_c", "de")]:
            for mode in ["lp", "ft"]:
                for k in KS:
                    try:
                        d[f"{which}-{dn}-{mode}-{k}"] = cs(get(which, ds, mode, k))
                        d[f"{which}-{dn}-{mode}-{k}-ci"] = f"[{c(get(which, ds, mode, k, 'lo'))}; {c(get(which, ds, mode, k, 'hi'))}]"
                        if "diff10" in cmp.columns and not np.isnan(get(which, ds, mode, k, "diff10")):
                            d[f"{which}-{dn}-{mode}-{k}-10"] = cs(get(which, ds, mode, k, "diff10"))
                            d[f"{which}-{dn}-{mode}-{k}-10ci"] = (f"[{c(get(which, ds, mode, k, 'lo10'))}; "
                                                                 f"{c(get(which, ds, mode, k, 'hi10'))}]")
                    except IndexError:
                        pass
    for ds, dn in [("eurosat", "eu"), ("dermamnist_c", "de")]:
        for mode in ["lp", "ft", "knn"]:
            for m in summ.model.unique():
                for k in KS:
                    r = summ[(summ.dataset == ds) & (summ["mode"] == mode) & (summ.model == m) & (summ.k == k)]
                    if not r.empty:
                        key = f"{dn}-{mode}-{m}-{k}"
                        d[key] = c(r.iloc[0]["mean"])
    out = ["% generated by gen_tikz.py"]
    for k, v in d.items():
        out.append(f"\\expandafter\\def\\csname n@{k}\\endcsname{{{v}}}")
    (GEN / fname).write_text("\n".join(out) + "\n")


# ------------------------------------------------------------------------------------------------ extras
ROOT = HERE.parent / "ood_results"


def hp_table(fname):
    import json
    import sys
    sys.path.insert(0, str(HERE.parent / "src"))
    from ood_ssl.experiments.manifest import FT_GRID, LP_GRID
    best = json.loads((ROOT / "logs" / "best_hp.json").read_text())
    extra = ROOT / "logs" / "best_hp_all.json"
    if extra.exists():
        best |= json.loads(extra.read_text())

    def fmt(v):
        return (f"{v:g}".replace(".", "{,}").replace("e-0", "e-")).replace("e-", "\\text{e-}")

    def mark(v, grid):
        t = f"${fmt(v)}$"
        return f"\\textcolor{{dexpiRed}}{{{t}}}" if v in (min(grid), max(grid)) and len(grid) > 1 else t

    rows = []
    for key in ["resnet18_scratch__ft", "resnet50_sup__ft", "resnet50_sup+reg__ft", "mae_in1k__ft", "dino_in1k__ft",
                "dinov2__ft", "resnet50_sup__lp", "mae_in1k__lp", "dino_in1k__lp", "dinov2__lp", "dino_in1k_cm__lp",
                "dinov2_cm__lp", "ssl4eo_moco__lp"]:
        model, mode = key.rsplit("__", 1)
        base = model.replace("+reg", "")
        if mode == "ft":
            g = FT_GRID[base]
            grid = f"lr $\\in\\{{{', '.join(fmt(v) for v in g['lr'])}\\}}$, wd $\\in\\{{{', '.join(fmt(v) for v in g['wd'])}\\}}$"
        else:
            g = LP_GRID
            grid = f"$C\\in\\{{{', '.join(fmt(v) for v in g['C'])}\\}}$"
        cells = []
        for ds in ["eurosat", "dermamnist_c"]:
            b = best.get(f"{ds}__{key}")
            if b is None:
                cells.append("--")
            elif mode == "ft":
                cells.append(f"lr {mark(b['lr'], g['lr'])}, wd {mark(b['wd'], g['wd'])}")
            else:
                cells.append(f"$C$ = {mark(b['C'], g['C'])}")
        name = SHORT.get(model, model) + (" (MAE cont.\\ herda)" if model == "mae_in1k" and mode == "ft" else "")
        rows.append(f"{name} & {mode.upper()} & {grid} & " + " & ".join(cells) + "\\\\")
    head = ("{\\tiny\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{llp{5.2cm}ll}\\toprule\n"
            "modelo & modo & grade & EuroSAT & DermaMNIST-C\\\\\\midrule\n")
    (GEN / fname).write_text(head + "\n".join(rows) + "\n\\bottomrule\\end{tabular}}\n"
                             "\\par\\vspace{3pt}{\\tiny FT: lote 64; lr do backbone = 0,1 $\\times$ lr da cabeça "
                             "(1,0 na ResNet-18); SGD com momento (ResNet) ou AdamW (ViT), cosseno.}\n")


def pool_texts():
    have = not extra.empty and ((extra.a == "dinov2_cm") & (extra["mode"] == "lp")).any()
    if not have:
        (GEN / "c3_pool.tex").write_text("")
        (GEN / "pool_texto.tex").write_text("(análise extra em andamento)")
        return

    def d(a, b, ds, k, mode="lp"):
        r = extra[(extra.a == a) & (extra.b == b) & (extra.dataset == ds) & (extra["mode"] == mode) & (extra.k == k)].iloc[0]
        return r

    r5 = d("dinov2_cm", "dinov2", "eurosat", 5)
    gap_cm = d("dinov2_cm", "dino_in1k_cm", "eurosat", 5)
    (GEN / "c3_pool.tex").write_text(
        f"Com [CLS; média], o DINOv2 ganha {cs(r5['diff'])} p.p.\\ em $k$=5, mas fica {c(abs(gap_cm["diff"]))} p.p.\\ "
        f"atrás do DINO com o mesmo pooling (backup B4).")
    lines = []
    for ds in ["eurosat", "dermamnist_c"]:
        parts = []
        for a, b in [("dinov2_cm", "dinov2"), ("dino_in1k_cm", "dino_in1k"), ("dinov2_cm", "dino_in1k_cm")]:
            vals = ", ".join(f"{cs(d(a, b, ds, k)['diff'])}" for k in KS)
            parts.append(f"{SHORT[a]} $-$ {SHORT[b]}: {vals}")
        lines.append(f"\\textbf{{{'EuroSAT' if ds == 'eurosat' else 'DermaMNIST-C'}}} ($k$ = 5, 20, 100, "
                     f"{'500' if ds == 'eurosat' else 'todos'}; p.p.): " + "; ".join(parts) + ".")
    (GEN / "pool_texto.tex").write_text("\\\\[3pt]\n".join(lines) + "\n")
    # one block per dataset, sized for its own panel in B4
    for ds in ["eurosat", "dermamnist_c"]:
        rows = []
        for a, b in [("dinov2_cm", "dinov2"), ("dino_in1k_cm", "dino_in1k"), ("dinov2_cm", "dino_in1k_cm")]:
            vals = ", ".join(f"{cs(d(a, b, ds, k)['diff'])}" for k in KS)
            rows.append(f"$\\bullet$ {SHORT[a]} $-$ {SHORT[b]}: {vals}")
        head = f"Diferenças ($k$ = 5, 20, 100, {'500' if ds == 'eurosat' else 'todos'}; p.p.):"
        (GEN / f"pool_texto_{ds}.tex").write_text(head + "\\\\[2pt]\n" + "\\\\[1pt]\n".join(rows) + "\n")


def b5(fname):
    import json
    L = ["\\begin{tikzpicture}[font=\\scriptsize]"]
    L.append("\\draw[painel=dexpiBlue] (0, 0) rectangle (7.1, 5.75);")
    L.append("\\node[nome=dexpiBlue] at (0.12, 5.64) {CKA linear entre modelos (teste)};")
    x0 = 0.15
    for j, ds in enumerate(["eurosat", "dermamnist_c"]):
        f = AN / f"cka__{ds}.json"
        L.append(f"\\node[rotulo=dexpiBlueDark] at ({x0 + j * 3.5:.2f}, 4.95) {{{'EuroSAT' if ds == 'eurosat' else 'DermaMNIST-C'}}};")
        if not f.exists():
            L.append(f"\\node[txt] at ({x0 + j * 3.5:.2f}, 4.7) {{(em andamento)}};")
            continue
        z = json.loads(f.read_text())
        names = [n for n in z["models"] if n in COL]
        idx = [z["models"].index(n) for n in names]
        cell = 0.42
        ox, oy = x0 + j * 3.5 + 0.85, 4.55
        ab = {"resnet50_sup": "R50", "mae_in1k": "MAE", "mae_cont": "MAEc", "dino_in1k": "DINO", "dinov2": "v2",
              "ssl4eo_moco": "S4EO"}
        for a, ia in enumerate(idx):
            L.append(f"\\node[eixo, anchor=east, inner sep=1pt] at ({ox:.2f}, {oy - (a + 0.5) * cell:.2f}) {{{ab[names[a]]}}};")
            L.append(f"\\node[eixo, anchor=south, inner sep=1pt, font=\\fontsize{{4}}{{5}}\\selectfont] at ({ox + (a + 0.5) * cell:.2f}, {oy:.2f}) {{{ab[names[a]]}}};")
            for b, ib in enumerate(idx):
                v = z["cka_std"][ia][ib]
                shade = int(v * 70)
                txtc = "white" if shade > 45 else "black"
                L.append(f"\\fill[dexpiBlue!{shade}] ({ox + b * cell:.2f}, {oy - (a + 1) * cell:.2f}) rectangle ++({cell:.2f}, {cell:.2f});")
                L.append(f"\\node[font=\\fontsize{{4.5}}{{5}}\\selectfont, text={txtc}, inner sep=0pt] at "
                         f"({ox + (b + 0.5) * cell:.2f}, {oy - (a + 0.5) * cell:.2f}) {{{c(v, 2)}}};")
    L.append("\\node[ideia, text width=6.8cm] at (0.12, 1.55) {\\input{gen/cka_texto.tex}};")
    L.append("\\draw[painel=dexpiGreenDark] (7.3, 0) rectangle (14.4, 5.75);")
    L.append("\\node[nome=dexpiGreenDark] at (7.42, 5.64) {kNN e SSL4EO-S12 (EuroSAT)};")
    L.append("\\node[anchor=north west, inner sep=0pt] at (7.45, 5.1) {\\input{gen/knn_geo.tex}};")
    L.append("\\end{tikzpicture}")
    (GEN / fname).write_text("\n".join(L) + "\n")
    # kNN and SSL4EO table: kNN and LP per model on EuroSAT
    rows = []
    for m in ["resnet50_sup", "mae_in1k", "mae_cont", "dino_in1k", "dinov2", "ssl4eo_moco"]:
        cells = []
        for mode in ["knn", "lp"]:
            for k in [5, 100, 500]:
                r = summ[(summ.dataset == "eurosat") & (summ["mode"] == mode) & (summ.model == m) & (summ.k == k)]
                cells.append(c(r.iloc[0]["mean"]) if not r.empty else "--")
        rows.append(f"\\textcolor{{{COL[m]}}}{{$\\bullet$}} {SHORT[m]} & " + " & ".join(cells) + "\\\\")
    (GEN / "knn_geo.tex").write_text(
        "{\\tiny\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{lrrrrrr}\\toprule\n"
        " & \\multicolumn{3}{c}{kNN} & \\multicolumn{3}{c}{linear probe}\\\\\n"
        "modelo & 5 & 100 & 500 & 5 & 100 & 500\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}}\n")
    # CKA text
    f = AN / "cka__eurosat.json"
    if f.exists():
        z = json.loads(f.read_text())
        n = z["models"]
        g = lambda a, b, key="cka_std": z[key][n.index(a)][n.index(b)]
        txt = (f"Features padronizadas por dimensão (como no linear probe). O MAE continuado se afasta do ponto de partida "
               f"(CKA com o MAE IN-1k: {c(g('mae_cont', 'mae_in1k'), 2)} no EuroSAT; sem padronizar, "
               f"{c(g('mae_cont', 'mae_in1k', 'cka_raw'), 2)}, porque uma direção concentra "
               f"{c(100 * z['top_pc_share']['mae_in1k'], 0)}\\% da variância das features do MAE). "
               f"DINO e DINOv2: {c(g('dino_in1k', 'dinov2'), 2)}.")
    else:
        txt = "(CKA em andamento)"
    (GEN / "cka_texto.tex").write_text(txt + "\n")


def b6(fname):
    have = "diff10" in cmp.columns and cmp.diff10.notna().any()
    if not have:
        (GEN / fname).write_text("(sementes extras em andamento)\n")
        return
    rows = []
    for which in ["C1", "C2", "C3", "C4"]:
        for mode in ["lp", "ft"]:
            for k in [5, 20]:
                r = cmp[(cmp.comparison == which) & (cmp.dataset == "dermamnist_c") & (cmp["mode"] == mode) & (cmp.k == k)]
                if r.empty:
                    continue
                r = r.iloc[0]
                sig5 = r.lo > 0 or r.hi < 0
                sig10 = r.lo10 > 0 or r.hi10 < 0
                b5_ = f"{cs(r['diff'])} [{c(r.lo)}; {c(r.hi)}]"
                b10 = f"{cs(r.diff10)} [{c(r.lo10)}; {c(r.hi10)}]"
                rows.append(f"{which} & {mode.upper()} & {k} & {'\\textbf{' + b5_ + '}' if sig5 else b5_} & "
                            f"{'\\textbf{' + b10 + '}' if sig10 else b10}\\\\")
    (GEN / fname).write_text("{\\scriptsize\\begin{tabular}{lllrr}\\toprule\n"
                             "comparação & modo & $k$ & 5 sementes & 10 sementes\\\\\\midrule\n" + "\n".join(rows) +
                             "\n\\bottomrule\\end{tabular}}\\par\\vspace{4pt}{\\tiny Diferença (p.p.) e IC 95\\%; em negrito, IC que não cruza o zero.}\n")


if __name__ == "__main__":
    main_models = ["resnet50_sup", "mae_in1k", "mae_cont", "dino_in1k", "dinov2"]
    for ds, (lo, hi, ticks), (lo2, hi2, ticks2) in [
        ("eurosat", (65, 100, [70, 80, 90, 100]), (45, 100, [50, 60, 70, 80, 90, 100])),
        ("dermamnist_c", (30, 80, [30, 40, 50, 60, 70, 80]), (25, 90, [30, 50, 70, 90])),
    ]:
        curves(ds, "lp", main_models, 6.3, 1.75, lo, hi, ticks, fname=f"curvas_lp_{ds}.tex")
        curves(ds, "ft", ["resnet18_scratch", "resnet50_sup", "resnet50_sup+reg", "mae_in1k", "mae_cont", "dino_in1k", "dinov2"],
               6.3, 1.75, lo2, hi2, ticks2, fname=f"curvas_ft_{ds}.tex")
        curves(ds, "lp", ["dino_in1k", "dinov2", "dino_in1k_cm", "dinov2_cm", "mae_cont"], 6.3, 1.75, lo, hi, ticks,
               fname=f"curvas_pool_{ds}.tex")
        curves(ds, "ft", ["resnet50_sup", "resnet50_sup+reg", "mae_cont", "dino_in1k"], 4.9, 1.65, lo2, hi2, ticks2,
               fname=f"curvas_c4_{ds}.tex", highlight=("resnet50_sup", "resnet50_sup+reg"))
        table_full(ds, f"tabela_{ds}.tex")
    forest("C1", "eurosat", 4.1, 2.2, -5, 20, [-5, 0, 5, 10, 15, 20], "forest_C1_eurosat.tex")
    forest("C1", "dermamnist_c", 2.75, 2.2, -5, 15, [-5, 0, 5, 10, 15], "forest_C1_dermamnist_c.tex")
    forest("C2", "eurosat", 2.6, 1.9, -16, 4, [-15, -10, -5, 0], "forest_C2_eurosat.tex")
    forest("C2", "dermamnist_c", 2.6, 1.9, -16, 6, [-15, -10, -5, 0, 5], "forest_C2_dermamnist_c.tex")
    forest("C3", "eurosat", 2.6, 1.9, -12, 6, [-10, -5, 0, 5], "forest_C3_eurosat.tex")
    forest("C3", "dermamnist_c", 2.6, 1.9, -15, 14, [-10, 0, 10], "forest_C3_dermamnist_c.tex")
    forest("C4", "eurosat", 3.6, 1.9, -2, 20, [0, 5, 10, 15, 20], "forest_C4_eurosat.tex")
    forest("C4", "dermamnist_c", 3.6, 1.9, -2, 22, [0, 5, 10, 15, 20], "forest_C4_dermamnist_c.tex")
    if not extra.empty:
        for ds in ["eurosat", "dermamnist_c"]:
            forest(None, ds, 3.6, 1.9, -6, 14, [-5, 0, 5, 10], f"forest_pool_{ds}.tex", src=extra,
                   a="dinov2_cm", b="dinov2", modes=("lp", "knn"))
    recall_table("recall_ft.tex")
    recall_table("recall_lp.tex", "derma_recall_lp_full.csv")
    numbers("numeros.tex")
    hp_table("hp.tex")
    pool_texts()
    b5("b5.tex")
    b6("b6.tex")
    print("ok", sorted(p.name for p in GEN.glob("*.tex")))
