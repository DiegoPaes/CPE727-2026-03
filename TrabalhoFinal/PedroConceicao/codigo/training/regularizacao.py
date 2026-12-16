"""Experimento: regularização e modelos mais simples (modelo GERAL, treino único).

  linear      : OLS x Ridge x Lasso x Elastic Net
  MLP         : NN1-NN5 (referência), redes menores, menos épocas e os dois juntos
  árvore/floresta : profundidades menores
  LSTM/BiLSTM : menos unidades (mensal)

Tudo é escolhido pelo MSE de VALIDAÇÃO. O teste só é calculado, não escolhe nada.
Os escolhidos são repetidos com 10 sementes para medir o quanto variam por sorte.

Rodar, na pasta Dissertação:
    python -m training.regularizacao
Resultados: resultados/regularizacao.csv e resultados/regularizacao_sementes.csv

É um experimento à parte: Ridge, Lasso e Elastic Net NÃO fazem parte dos modelos
do projeto. Os CSVs gravados são de quando havia 8 features; rodar de novo usa
as features atuais (data/features.py) e sobrescreve.
"""

import warnings
from types import SimpleNamespace

import numpy as np
import optuna
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning

from data.features import FEATURES
from models.baseline_models.comum import treinar_torch
from models.baseline_models.decision_tree import DecisionTree
from models.baseline_models.linear_regression import ALVO, metricas
from models.baseline_models.random_forest import RandomForest
from models.baseline_models.regularizadas import GRADES, ajustar
from models.modelos_interessantes.lstm import BiLSTMRegressor, LSTMRegressor, preparar_mensal, treinar
from tese import config
from training.registro import versao_do_codigo
from training.setorial import (ARQUITETURAS_NN, CONJUNTOS, GERAL, SEMENTE, calibrar, espaco_mlp,
                               grupos_mensais, rank_ic, xy)

REDES_PEQUENAS = {"(2)": (2,), "(4)": (4,), "(8)": (8,), "(8,4)": (8, 4)}
EPOCAS_CURTAS = [5, 10, 25, 50, 100]   # o MLP de referência usa até 2000
SEMENTES = range(10)
N_FEATURES = len(FEATURES)


def espaco_mlp_curto(trial, camadas):
    """O mesmo espaço do MLP de referência, com o número de épocas limitado."""
    modelo = espaco_mlp(trial, camadas)
    modelo.max_iter = trial.suggest_categorical("max_iter", EPOCAS_CURTAS)
    return modelo


def avaliar(familia, variante, candidato, datas, y, previsoes, detalhe="") -> dict:
    """datas, y, previsoes: dicionários por conjunto."""
    saida = {"familia": familia, "variante": variante, "candidato": candidato, "detalhe": detalhe}
    for c in CONJUNTOS:
        m = metricas(y[c], previsoes[c])
        saida.update({f"{c}_MSE": m["MSE"], f"{c}_R2": m["R2"], f"{c}_R2_zero": m["R2_zero"],
                      f"{c}_rank_IC": rank_ic(datas[c], y[c], previsoes[c])})
    # quanto a previsão distingue as ações: desvio entre ativos em cada data, depois a média
    quadro = pd.DataFrame({"data": np.asarray(datas["teste"]), "p": previsoes["teste"]})
    saida["teste_dispersao"] = float(quadro.groupby("data")["p"].std().mean())
    return saida


# ------------------------------------------------------------------ tabulares
def referencias(partes, datas, y):
    media = y["treino"].mean()
    return [avaliar("referência", nome, nome, datas, y, {c: np.full(len(y[c]), v) for c in CONJUNTOS})
            for nome, v in [("prever zero", 0.0), ("prever a média do treino", media)]]


def lineares(partes, datas, y):
    X = {c: xy(partes[c])[0] for c in CONJUNTOS}
    linhas = []
    for nome in GRADES:
        modelo, detalhe = ajustar(nome, X["treino"], y["treino"], X["validacao"], y["validacao"])
        linhas.append(avaliar("linear", nome, nome, datas, y,
                              {c: modelo.predict(X[c]) for c in CONJUNTOS}, detalhe))
    return linhas


def mlps(partes, datas, y, tentativas=50):
    variantes = {
        "NN1-NN5 (referência)": (espaco_mlp, ARQUITETURAS_NN),
        "redes menores": (espaco_mlp, REDES_PEQUENAS),
        "menos épocas": (espaco_mlp_curto, ARQUITETURAS_NN),
        "menores e menos épocas": (espaco_mlp_curto, REDES_PEQUENAS),
    }
    tarefas = [(v, a) for v, (_, arqs) in variantes.items() for a in arqs]
    busca = dict(zip(tarefas, Parallel(n_jobs=-1)(
        delayed(calibrar)(variantes[v][0], variantes[v][1][a], partes, tentativas) for v, a in tarefas)))

    linhas, escolhidos = [], {}
    for (v, a), (modelo, params, mse) in busca.items():
        linhas.append(avaliar("MLP", v, a, datas, y, {c: modelo.predict(xy(partes[c])[0]) for c in CONJUNTOS},
                              str(params)))
    for v, (espaco, arqs) in variantes.items():
        a = min(arqs, key=lambda a: busca[(v, a)][2])
        escolhidos[v] = (espaco, arqs[a], busca[(v, a)][1], a)
    return linhas, escolhidos


def sementes_mlp(partes, datas, y, escolhidos):
    X_tr, y_tr = xy(partes["treino"])
    linhas = []
    for v, (espaco, camadas, params, a) in escolhidos.items():
        for s in SEMENTES:
            modelo = espaco(optuna.trial.FixedTrial(params), camadas)
            modelo.semente = s
            modelo.fit(X_tr, y_tr)
            linhas.append({**avaliar("MLP", v, a, datas, y,
                                     {c: modelo.predict(xy(partes[c])[0]) for c in CONJUNTOS}), "semente": s})
    return linhas


def arvores(partes, datas, y):
    X = {c: xy(partes[c])[0] for c in CONJUNTOS}
    xm, xs = X["treino"].mean(axis=0), X["treino"].std(axis=0)
    ym, ys = y["treino"].mean(), y["treino"].std()
    d = SimpleNamespace(Xp={c: ((X[c] - xm) / xs).astype(np.float32) for c in CONJUNTOS},
                        yp={c: ((y[c] - ym) / ys).astype(np.float32) for c in CONJUNTOS},
                        y_media=ym, y_desvio=ys)
    familias = {
        "árvore": lambda p: DecisionTree(N_FEATURES, depth=p),
        "floresta": lambda p: RandomForest(N_FEATURES, n_trees=10, depth=p, max_features=0.5),
    }
    linhas, repeticoes = [], []
    for familia, criar in familias.items():
        def rodar(p, s):
            _, _, previsoes = treinar_torch(d, lambda: criar(p), semente=s)
            return avaliar(familia, "profundidade", str(p), datas, y, previsoes)

        candidatos = [rodar(p, SEMENTE) for p in (1, 2, 3, 4)]
        linhas += candidatos
        melhor = min(candidatos, key=lambda r: r["validacao_MSE"])["candidato"]
        for p, variante in [("4", "referência"), (melhor, "escolhido")]:
            repeticoes += [{**rodar(int(p), s), "variante": variante, "semente": s} for s in SEMENTES]
    return linhas, repeticoes


def sequenciais():
    d = preparar_mensal(6, ALVO)
    datas = {c: d.partes[c]["data"] for c in CONJUNTOS}
    linhas, repeticoes = [], []
    for familia, classe in [("LSTM mensal", LSTMRegressor), ("BiLSTM mensal", BiLSTMRegressor)]:
        def rodar(h, s):
            _, _, previsoes = treinar(d, lambda: classe(len(d.features), hidden_dim=h), semente=s)
            return avaliar(familia, "unidades", str(h), datas, d.y, previsoes)

        candidatos = [rodar(h, SEMENTE) for h in (2, 4, 8, 16, 32)]
        linhas += candidatos
        melhor = min(candidatos, key=lambda r: r["validacao_MSE"])["candidato"]
        for h, variante in [("32", "referência"), (melhor, "escolhido")]:
            repeticoes += [{**rodar(int(h), s), "variante": variante, "semente": s} for s in SEMENTES]
    return linhas, repeticoes


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    partes = grupos_mensais()[GERAL]
    datas = {c: partes[c]["year_month"] for c in CONJUNTOS}
    y = {c: partes[c][ALVO].to_numpy() for c in CONJUNTOS}

    linhas = referencias(partes, datas, y) + lineares(partes, datas, y)
    linhas_mlp, escolhidos = mlps(partes, datas, y)
    repeticoes = sementes_mlp(partes, datas, y, escolhidos)
    linhas_arvore, rep_arvore = arvores(partes, datas, y)
    linhas_seq, rep_seq = sequenciais()
    linhas += linhas_mlp + linhas_arvore + linhas_seq
    repeticoes += rep_arvore + rep_seq

    tabela = pd.DataFrame(linhas)
    # em cada família e variante, o escolhido é o de menor MSE de validação
    grupos = tabela.groupby(["familia", "variante"])["validacao_MSE"]
    tabela["escolhido"] = tabela.index.isin(grupos.idxmin())
    tabela["codigo"] = versao_do_codigo()
    config.PASTA_RESULTADOS.mkdir(exist_ok=True)
    tabela.to_csv(config.PASTA_RESULTADOS / "regularizacao.csv", index=False)
    sementes = pd.DataFrame(repeticoes)
    sementes.to_csv(config.PASTA_RESULTADOS / "regularizacao_sementes.csv", index=False)

    colunas = ["familia", "variante", "candidato", "validacao_R2", "teste_R2", "validacao_rank_IC",
               "teste_rank_IC", "teste_dispersao"]
    pd.set_option("display.width", 200)
    print(tabela[tabela["escolhido"]][colunas].round(4).to_string(index=False))
    print()
    print(tabela[(tabela["familia"] == "linear") & tabela["escolhido"]][["variante", "detalhe"]].to_string(index=False))
    print("\n10 sementes (média, mínimo, máximo)")
    print(sementes.groupby(["familia", "variante"], sort=False)[["validacao_R2", "teste_R2"]]
          .agg(["mean", "min", "max"]).round(4).to_string())


if __name__ == "__main__":
    main()
