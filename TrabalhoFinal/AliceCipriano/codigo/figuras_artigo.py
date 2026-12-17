"""Reúne em saida_simulacao_phi/figuras_artigo/ as figuras do artigo, com os nomes usados no LaTeX.

Rode depois dos dois notebooks: a maioria das figuras é copiada das saídas deles,
e as curvas da Fig. 2 usam o cache saida_simulacao_phi/resultados/d2_e1.pkl.
"""
import os
import pickle
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import conformal_phi as cp

SAIDA = "saida_simulacao_phi"
OUT = os.path.join(SAIDA, "figuras_artigo")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(1)

# figuras que saem prontas dos notebooks
COPIAS = {
    "d10/embeddings.png": "d10_embeddings.png",
    "d10/exp1_rejeicoes.png": "d10_rejeicoes.png",
    "d10/exp2_validade.png": "d10_validade.png",
    "d10/exp3_poder_comparativo.png": "d10_exp3_poder.png",
    "mnist/embeddings.png": "mnist_embeddings.png",
    "mnist/exemplos.png": "mnist_exemplos.png",
    "mnist/poder.png": "mnist_poder.png",
    "mnist/treino.png": "mnist_treino.png",
}
for origem, destino in COPIAS.items():
    caminho = os.path.join(SAIDA, origem)
    if os.path.exists(caminho):
        shutil.copy(caminho, os.path.join(OUT, destino))
    else:
        print(f"faltando {caminho}: rode o notebook correspondente")

# Fig. 2: curvas P, R e A com Phi = identidade em d = 2 (quatro cenários)
pasta_res = "resultados_quick" if os.environ.get("QUICK", "0") == "1" else "resultados"
cache = os.path.join(SAIDA, pasta_res, "d2_e1.pkl")
if os.path.exists(cache):
    s = pickle.load(open(cache, "rb"))
    chaves = [k for k in s["res"]["identidade"] if k.startswith(("perfeito", "perda", "colapso", "cópia exata"))]
    s2 = dict(s)
    s2["res"] = {"identidade": {k: s["res"]["identidade"][k] for k in chaves}}
    cp.fig_cenarios(s2, "identidade", outdir=OUT, mostrar=False)
    os.replace(os.path.join(OUT, "exp1_cenarios_identidade.png"), os.path.join(OUT, "curvas_d2_identidade.png"))
else:
    print(f"faltando {cache}: rode simulation_conformal_phi.ipynb")

# Fig. 3: geradores da mistura gaussiana com d = 2
world = cp.World(d=2, K=3)
rng = np.random.default_rng(2026)
T = world.sample(rng, 500)
fig, axes = plt.subplots(2, 4, figsize=(10, 5.2), sharex=True, sharey=True)
for ax, (nome, g) in zip(axes.ravel(), cp.make_generators(world).items()):
    S = g(rng, T, 200)
    ax.scatter(T[:, 0], T[:, 1], s=4, c="0.7", label="$T$ (real)")
    ax.scatter(S[:, 0], S[:, 1], s=5, c="tab:orange", label="$S$ (sintético)")
    ax.set_title(nome, fontsize=10)
    ax.set_aspect("equal")
axes[0, 0].legend(fontsize=7, loc="lower left", markerscale=2)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "geradores_d2.png"), dpi=150)

# Fig. 6 (em cima): perda de validação das redes na mistura gaussiana, mesmas sementes dos notebooks
fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
for d, K, ls in ((2, 3, "-"), (10, 13, "--")):
    w = cp.World(d=d, K=K)
    cfg = cp.Cfg(nT=500, m=200, k=200, e=200, gamma=0.05, delta=0.0, nE=2000)
    phis = cp.phis_padrao()
    for ax, pn in zip(axes, ["Deep SVDD", "AE(2)", "DAE(2)"]):
        cp.AjustePhi(phis[pn], w, cfg, [2026, 1], refit_each_rep=False).preparar()
        h = phis[pn].info_["hist_val"]
        ax.plot(np.arange(1, len(h) + 1), h, ls, color="k", label=f"$d={d}$ ({len(h)} épocas)")
        ax.set_title(pn, fontsize=10)
        ax.set_yscale("log")
        ax.set_xlabel("época")
for ax in axes:
    ax.legend(fontsize=8)
axes[0].set_ylabel("perda na validação")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "treino_gauss.png"), dpi=150)

print("figuras em", OUT)
