"""Curvas de treino e validação por época, usadas na apresentação.

MENSAL: reproduz o PRIMEIRO passo da janela expansiva (mesmos cortes de training/janela_expansiva.py):
conhecido = tudo até t-1; validação = os 8 meses mais recentes do conhecido; treino = o restante.
DIÁRIO: o número de épocas é escolhido na validação anterior ao teste (epocas_na_validacao), e é essa
validação que a figura mostra; lote de 1024 na LSTM/BiLSTM e de 256 nos demais.
Treina árvore suave, floresta suave, LSTM e BiLSTM com a parada antecipada pela perda de validação
(os modelos cujo número de épocas vem da validação). MLP e SVR não entram: a parada deles usa a perda
de treino e a escolha é feita pelo Optuna, e os wrappers não guardam a perda por época.

A perda é o MSE na escala padronizada do alvo (média e desvio do treino), igual à usada no treino.

Rodar, na pasta Dissertação:
    python scripts/figura_curvas_aprendizado.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "src")]

from data.features import FEATURES, carregar_painel_completo  # noqa: E402
from models.baseline_models.comum import treinar_torch  # noqa: E402
from models.baseline_models.decision_tree import DecisionTree  # noqa: E402
from models.baseline_models.linear_regression import ALVO  # noqa: E402
from models.baseline_models.random_forest import RandomForest  # noqa: E402
from models.modelos_interessantes.lstm import (BiLSTMRegressor, LSTMRegressor,  # noqa: E402
                                              mascaras_temporais, preparar_mensal, treinar)
from tese.dados.split import cortes_temporais, preparar_dados_modelo  # noqa: E402
from training.janela_expansiva import criar_rede, dados_do_horizonte, mascaras_do_passo  # noqa: E402
from training.setorial import CONJUNTOS, SEMENTE, recortar, xy  # noqa: E402

PASTA_IMG = RAIZ / "apresentacoes" / "selecao_universo_liquidez2_beamer" / "img"
AZUL, LARANJA, CINZA = "#2a78d6", "#eb6834", "#52514e"


def curvas_tabulares() -> dict:
    dados = preparar_dados_modelo(carregar_painel_completo(), FEATURES)
    _, fim_validacao = cortes_temporais(dados)
    t = min(m for m in dados["year_month"].unique() if m > fim_validacao)
    m = mascaras_do_passo(dados["year_month"], t)
    partes = {c: dados[m[c]] for c in CONJUNTOS}

    X, y = xy(partes["treino"])
    xm, xs, ym, ys = X.mean(axis=0), X.std(axis=0), y.mean(), y.std()
    xs[xs == 0] = 1
    d = SimpleNamespace(
        Xp={c: ((xy(partes[c])[0] - xm) / xs).astype(np.float32) for c in CONJUNTOS},
        yp={c: ((xy(partes[c])[1] - ym) / ys).astype(np.float32) for c in CONJUNTOS},
        y_media=ym, y_desvio=ys)
    print(f"passo t = {t}: treino {len(partes['treino'])}, validação {len(partes['validacao'])}")

    saida = {}
    for nome, criar in {
        "Árvore suave": lambda: DecisionTree(len(FEATURES), depth=4),
        "Floresta suave": lambda: RandomForest(len(FEATURES), n_trees=10, depth=4, max_features=0.5),
    }.items():
        _, historico, _ = treinar_torch(d, criar, semente=SEMENTE)
        saida[nome] = historico
    return saida


def curvas_sequenciais() -> dict:
    d = preparar_mensal(6, ALVO)
    tudo = SimpleNamespace(
        features=d.features,
        partes=pd.concat([d.partes[c] for c in CONJUNTOS], ignore_index=True),
        y=np.concatenate([d.y[c] for c in CONJUNTOS]),
        X=np.concatenate([d.Xp[c] for c in CONJUNTOS]))
    base = SimpleNamespace(features=tudo.features,
                           Xp={c: tudo.X for c in CONJUNTOS},
                           y={c: tudo.y for c in CONJUNTOS},
                           partes={c: tudo.partes for c in CONJUNTOS})
    t = min(d.partes["teste"]["mes"].unique())
    d_passo = recortar(base, mascaras_do_passo(tudo.partes["mes"], t))

    saida = {}
    for nome, classe in {"LSTM": LSTMRegressor, "BiLSTM": BiLSTMRegressor}.items():
        _, historico, _ = treinar(d_passo, lambda c=classe: c(len(d.features), hidden_dim=32),
                                  batch_size=256, semente=SEMENTE)
        saida[nome] = historico
    return saida


def curvas_diarias() -> dict:
    X, info = dados_do_horizonte("diario")
    m = mascaras_temporais(info)
    y = info["alvo"].to_numpy()
    print(f"diário: treino {m['treino'].sum()}, validação {m['validacao'].sum()}")
    nomes = {"arvore": "Árvore suave", "floresta": "Floresta suave", "lstm": "LSTM", "bilstm": "BiLSTM"}

    saida = {}
    for modelo, nome in nomes.items():
        sequencial_ = modelo in ("lstm", "bilstm")
        entrada = X if sequencial_ else np.ascontiguousarray(X[:, -1, :])
        eixos = tuple(range(entrada.ndim - 1))
        xm, xs = entrada[m["treino"]].mean(axis=eixos), entrada[m["treino"]].std(axis=eixos)
        xs[xs == 0] = 1
        ym, ys = y[m["treino"]].mean(), y[m["treino"]].std()
        d = SimpleNamespace(Xp={c: ((entrada[m[c]] - xm) / xs).astype(np.float32) for c in CONJUNTOS},
                            yp={c: ((y[m[c]] - ym) / ys).astype(np.float32) for c in CONJUNTOS},
                            y_media=ym, y_desvio=ys)
        ajuste = treinar if sequencial_ else treinar_torch
        argumentos = {"batch_size": 1024} if sequencial_ else {}
        _, historico, _ = ajuste(d, lambda mod=modelo: criar_rede(mod), semente=SEMENTE, **argumentos)
        saida[nome] = historico
    return saida


def figura(mensal: dict, diario: dict):
    fig, eixos = plt.subplots(2, 4, figsize=(15, 6.6))
    for linha, (horizonte, curvas) in enumerate([("mensal", mensal), ("diário", diario)]):
        for ax, (nome, h) in zip(eixos[linha], curvas.items()):
            epocas = np.arange(1, len(h["val_loss"]) + 1)
            melhor = int(np.argmin(h["val_loss"])) + 1
            ax.plot(epocas, h["train_loss"], color=AZUL, lw=1.8, label="treino")
            ax.plot(epocas, h["val_loss"], color=LARANJA, lw=1.8, label="validação")
            ax.axvline(melhor, color=CINZA, ls=":", lw=1.3, label=f"melhor época ({melhor})")
            ax.set_title(f"{nome} · {horizonte}")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(axis="y", color="#e6e5e0", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(fontsize=8, frameon=False)
        eixos[linha, 0].set_ylabel("perda (MSE, alvo padronizado)")
    for ax in eixos[1]:
        ax.set_xlabel("época")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    mensal = {**curvas_tabulares(), **curvas_sequenciais()}
    diario = curvas_diarias()
    for rotulo, curvas in (("mensal", mensal), ("diário", diario)):
        for nome, h in curvas.items():
            i = int(np.argmin(h["val_loss"]))
            print(f"{rotulo} {nome}: {len(h['val_loss'])} épocas rodadas, melhor {i + 1}; "
                  f"treino {h['train_loss'][i]:.4f}, validação {h['val_loss'][i]:.4f}")
    caminho = PASTA_IMG / "curvas_epocas.png"
    figura(mensal, diario).savefig(caminho, dpi=170, bbox_inches="tight")
    print("salvo em", caminho)
