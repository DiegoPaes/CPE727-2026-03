"""Figura da arquitetura do MLP usada nos slides (entradas = data/features.py).

Rodar, na pasta Dissertação:  python -m scripts.figura_mlp
Saída: apresentacoes/selecao_universo_liquidez2_beamer/img/mlp_arquitetura.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from data.features import FEATURES
from tese import config

ESCURO, CLARO, AZUL, CINZA = "#1f2661", "#f4f6fd", "#2a78d6", "#555555"
SAIDA = config.RAIZ / "apresentacoes" / "selecao_universo_liquidez2_beamer" / "img" / "mlp_arquitetura.png"


def main():
    fig, ax = plt.subplots(figsize=(9.4, 6.2))
    entradas = [(2.3, 15 - i) for i in range(len(FEATURES))]
    ocultas = [(5.6, y) for y in (13.5, 10.5, 7.5, 4.5, 1.5)]      # 5 dos 32 neurônios
    saida = (9.0, 7.5)

    def no(centro, preenchimento, texto="", largura=0.75, altura=0.7, tamanho=8):
        ax.add_patch(Ellipse(centro, largura, altura, facecolor=preenchimento, edgecolor=ESCURO,
                             linewidth=1.6, zorder=3))
        ax.text(*centro, texto, color="white", ha="center", va="center", fontsize=tamanho,
                fontweight="bold", zorder=4)

    for a in entradas:
        for b in ocultas:
            ax.plot(*zip(a, b), color="#999999", linewidth=0.5, alpha=0.3, zorder=1)
    for b in ocultas:
        ax.plot(*zip(b, saida), color="#cccccc", linewidth=1.4, zorder=1)

    for nome, centro in zip(FEATURES, entradas):
        no(centro, CLARO)
        ax.text(1.75, centro[1], nome, ha="right", va="center", family="monospace",
                fontsize=10, color=CINZA)
    for centro in ocultas:
        no(centro, AZUL, "ReLU", largura=0.95, altura=0.95)
    no(saida, ESCURO, "Y", largura=0.9, altura=1.1, tamanho=13)
    ax.text(5.6, 14.9, "⋮", ha="center", va="center", fontsize=18, color="#888888")
    ax.text(9.65, 7.5, "prêmio de risco\nprevisto (t+1)", va="center", fontsize=10, color=CINZA)

    for x, texto in [(2.3, f"CAMADA DE ENTRADA\n{len(FEATURES)} features (X)"),
                     (5.6, "CAMADA OCULTA\n32 neurônios, ativação ReLU"),
                     (9.0, "SAÍDA\n1 neurônio, linear")]:
        ax.text(x, -1.3, texto, ha="center", va="center", fontsize=10, color=ESCURO, fontweight="bold")

    ax.set_xlim(-0.2, 11.0)
    ax.set_ylim(-2.2, 15.8)
    ax.axis("off")
    fig.savefig(SAIDA, dpi=200, bbox_inches="tight")
    print(SAIDA)


if __name__ == "__main__":
    main()
