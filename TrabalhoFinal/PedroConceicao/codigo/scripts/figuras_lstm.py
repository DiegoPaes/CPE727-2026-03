"""Gera as figuras ilustrativas da LSTM usadas na apresentação.

Rodar, na pasta Dissertação:
    python scripts/figuras_lstm.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

PASTA = Path(__file__).resolve().parents[1] / "apresentacoes" / "selecao_universo_liquidez2_beamer" / "img"

# cores do tema DEXPI
AZUL, AZUL_CLARO, AZUL_FUNDO = "#2A578B", "#CDE3F1", "#E6F2FA"
VERDE, VERDE_CLARO = "#2F8A6E", "#DDF3EC"
VERMELHO, VERMELHO_CLARO = "#9E3636", "#F6DADA"


def caixa(ax, x, y, largura, altura, texto, borda=AZUL, fundo=AZUL_CLARO, tamanho=11):
    ax.add_patch(FancyBboxPatch((x - largura / 2, y - altura / 2), largura, altura,
                                boxstyle="round,pad=0,rounding_size=0.12",
                                linewidth=1.4, edgecolor=borda, facecolor=fundo, zorder=3))
    ax.text(x, y, texto, ha="center", va="center", fontsize=tamanho, zorder=4)


def operacao(ax, x, y, simbolo):
    ax.add_patch(Circle((x, y), 0.23, linewidth=1.4, edgecolor=AZUL, facecolor="white", zorder=3))
    ax.text(x, y, simbolo, ha="center", va="center", fontsize=13, zorder=4)


def seta(ax, inicio, fim, cor="#333333", espessura=1.3):
    ax.add_patch(FancyArrowPatch(inicio, fim, arrowstyle="-|>", mutation_scale=11,
                                 linewidth=espessura, color=cor, shrinkA=0, shrinkB=0, zorder=2))


def linha(ax, xs, ys, cor="#333333", espessura=1.3):
    ax.plot(xs, ys, color=cor, linewidth=espessura, zorder=1)


def tela(largura, altura, limites_x, limites_y):
    fig, ax = plt.subplots(figsize=(largura, altura))
    ax.set_xlim(*limites_x)
    ax.set_ylim(*limites_y)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def celula():
    """Uma célula: memória em cima, três portas no meio, entradas embaixo."""
    fig, ax = tela(6.0, 3.6, (0, 10), (0, 6.0))
    ax.add_patch(FancyBboxPatch((1.25, 1.35), 7.4, 4.35, boxstyle="round,pad=0,rounding_size=0.3",
                                linewidth=1.5, edgecolor=AZUL, facecolor=AZUL_FUNDO, zorder=0))
    topo, meio, barra = 5.0, 2.55, 1.7

    # memória da célula
    seta(ax, (0.1, topo), (2.27, topo), AZUL, 2.4)
    operacao(ax, 2.5, topo, r"$\times$")
    seta(ax, (2.73, topo), (4.87, topo), AZUL, 2.4)
    operacao(ax, 5.1, topo, "+")
    seta(ax, (5.33, topo), (9.9, topo), AZUL, 2.4)
    ax.text(0.1, topo + 0.22, r"$c_{s-1}$", fontsize=12, color=AZUL)
    ax.text(9.9, topo + 0.22, r"$c_s$", fontsize=12, color=AZUL, ha="right")

    # portas
    caixa(ax, 2.5, meio, 1.05, 0.68, r"$\sigma$", VERMELHO, VERMELHO_CLARO, 14)
    caixa(ax, 4.0, meio, 1.05, 0.68, r"$\sigma$", VERDE, VERDE_CLARO, 14)
    caixa(ax, 5.5, meio, 1.05, 0.68, "tanh", VERDE, VERDE_CLARO, 12)
    caixa(ax, 7.0, meio, 1.05, 0.68, r"$\sigma$", AZUL, AZUL_CLARO, 14)
    ax.text(2.32, 3.72, "esquecer\n$f_s$", fontsize=9.5, color=VERMELHO, ha="right", va="center")
    ax.text(3.9, 3.72, "gravar\n$i_s$", fontsize=9.5, color=VERDE, ha="right", va="center")
    ax.text(5.62, 3.35, r"$\tilde c_s$", fontsize=11, color=VERDE, va="center")
    ax.text(7.35, 3.02, "expor $o_s$", fontsize=9.5, color=AZUL, ha="left", va="center")

    # entradas: h_{s-1} e x_s chegam às quatro caixas
    linha(ax, [0.1, 7.0], [barra, barra])
    linha(ax, [0.8, 0.8], [0.45, barra])
    for x in (2.5, 4.0, 5.5, 7.0):
        seta(ax, (x, barra), (x, meio - 0.34))
    ax.text(0.1, barra + 0.2, r"$h_{s-1}$", fontsize=12)
    ax.text(0.8, 0.1, r"$x_s$", fontsize=12, ha="center")

    # porta de esquecimento
    seta(ax, (2.5, meio + 0.34), (2.5, topo - 0.23))
    # porta de entrada x candidato -> soma na memória
    operacao(ax, 5.1, 3.95, r"$\times$")
    linha(ax, [4.0, 4.0], [meio + 0.34, 3.95])
    seta(ax, (4.0, 3.95), (4.87, 3.95))
    linha(ax, [5.5, 5.5], [meio + 0.34, 3.3])
    seta(ax, (5.5, 3.3), (5.24, 3.77))
    seta(ax, (5.1, 4.18), (5.1, topo - 0.23))
    # saída: tanh(c_s) x o_s
    operacao(ax, 8.05, 3.55, r"$\times$")
    caixa(ax, 8.05, 4.35, 0.95, 0.52, "tanh", AZUL, "white", 10.5)
    seta(ax, (8.05, topo), (8.05, 4.61))
    seta(ax, (8.05, 4.09), (8.05, 3.78))
    linha(ax, [7.0, 7.0], [meio + 0.34, 3.0])
    linha(ax, [7.0, 7.35], [3.0, 3.55])
    seta(ax, (7.35, 3.55), (7.82, 3.55))
    linha(ax, [8.28, 9.2], [3.55, 3.55])
    seta(ax, (9.2, 3.55), (9.9, 3.55))
    ax.text(9.9, 3.77, r"$h_s$", fontsize=12, ha="right")

    fig.savefig(PASTA / "lstm_celula.png", dpi=300)
    plt.close(fig)


def janela():
    """A mesma célula aplicada a cada período da janela mensal (L = 6)."""
    fig, ax = tela(4.4, 3.9, (0, 8.8), (0, 7.8))
    colunas = [0.9, 2.9, 6.1]
    entradas = [r"$x_{t-5}$", r"$x_{t-4}$", r"$x_t$"]
    estados = [r"$h_{t-5}$", r"$h_{t-4}$", r"$h_t$"]
    for x, entrada, estado in zip(colunas, entradas, estados):
        caixa(ax, x, 1.0, 1.3, 0.8, entrada, tamanho=11)
        caixa(ax, x, 3.1, 1.3, 1.0, "LSTM", AZUL, AZUL_FUNDO, 11)
        seta(ax, (x, 1.4), (x, 2.6))
        ax.text(x + 0.12, 3.95, estado, fontsize=10, va="center")
    seta(ax, (1.55, 3.1), (2.25, 3.1), AZUL, 2.0)
    linha(ax, [3.55, 4.0], [3.1, 3.1], AZUL, 2.0)
    ax.text(4.5, 3.1, r"$\cdots$", fontsize=16, ha="center", va="center")
    ax.text(4.5, 1.0, r"$\cdots$", fontsize=16, ha="center", va="center")
    seta(ax, (5.0, 3.1), (5.45, 3.1), AZUL, 2.0)

    seta(ax, (6.1, 3.6), (6.1, 5.1))
    caixa(ax, 6.1, 5.6, 2.1, 1.0, "camada\nlinear", AZUL, "white", 10.5)
    seta(ax, (6.1, 6.1), (6.1, 6.8))
    ax.text(6.1, 7.2, r"$\hat Y$  (retorno de $t{+}1$)", fontsize=11, ha="center", va="center",
            color=AZUL, fontweight="bold")
    ax.text(0.2, 0.15, "passado", fontsize=10, color="#555555")
    seta(ax, (1.8, 0.27), (5.0, 0.27), "#555555", 1.0)
    ax.text(6.1, 0.15, "presente ($t$)", fontsize=10, color="#555555", ha="center")
    ax.text(0.2, 6.6, "os mesmos pesos\nem todos os passos", fontsize=10, color="#555555")

    fig.savefig(PASTA / "lstm_janela.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    celula()
    janela()
    print("figuras salvas em", PASTA)
