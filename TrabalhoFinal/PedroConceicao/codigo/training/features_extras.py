"""Experimento: 8 features x 15 features, com média de 10 sementes nas redes.

Modelo GERAL, treino único. As duas versões usam EXATAMENTE as mesmas linhas
(as que têm as 15 features). Escolhas pelo MSE de validação.

  linear          : OLS, Ridge, Lasso, Elastic Net
  MLP             : NN1-NN5 calibradas com Optuna; a escolhida é refeita com
                    10 sementes e as previsões são somadas na média
  árvore/floresta : média de 10 sementes
  LSTM/BiLSTM     : média de 10 sementes (só com as 8 features)

Rodar, na pasta Dissertação:
    python -m training.features_extras
Resultado: resultados/features_extras.csv
"""

import warnings
from types import SimpleNamespace

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning

from data.features import FEATURES_EXTRAS, adicionar_features_extras
from models.baseline_models.comum import treinar_torch
from models.baseline_models.decision_tree import DecisionTree
from models.baseline_models.linear_regression import ALVO
from models.baseline_models.random_forest import RandomForest
from models.baseline_models.regularizadas import GRADES, ajustar
from models.modelos_interessantes.lstm import BiLSTMRegressor, LSTMRegressor, preparar_mensal, treinar
from tese import config
from tese.dados.carregar import carregar_painel
from tese.dados.painel import FEATURES_PRECO_VOLUME
from tese.dados.split import cortes_temporais, dividir_por_data, preparar_dados_modelo
from training.registro import versao_do_codigo
from training.regularizacao import avaliar, referencias
from training.setorial import ARQUITETURAS_NN, CONJUNTOS, SEMENTE, calibrar, espaco_mlp, xy

SEMENTES = range(10)


def carregar():
    """Painel com as 15 features, já dividido em treino/validação/teste."""
    dados = preparar_dados_modelo(adicionar_features_extras(carregar_painel()),
                                  FEATURES_PRECO_VOLUME + FEATURES_EXTRAS)
    return dict(zip(CONJUNTOS, dividir_por_data(dados, *cortes_temporais(dados))))


def media_sementes(prever_com_semente) -> dict:
    """Média, por conjunto, das previsões de cada semente."""
    todas = [prever_com_semente(s) for s in SEMENTES]
    return {c: np.mean([p[c] for p in todas], axis=0) for c in CONJUNTOS}


def tabulares(partes, features, datas, y, tentativas=50):
    X = {c: xy(partes[c], features)[0] for c in CONJUNTOS}
    nome = str(len(features))
    linhas = []

    for modelo_linear in GRADES:
        modelo, detalhe = ajustar(modelo_linear, X["treino"], y["treino"], X["validacao"], y["validacao"])
        linhas.append(avaliar(modelo_linear, nome, "", datas, y,
                              {c: modelo.predict(X[c]) for c in CONJUNTOS}, detalhe))

    busca = dict(zip(ARQUITETURAS_NN, Parallel(n_jobs=-1)(
        delayed(calibrar)(espaco_mlp, camadas, partes, tentativas, features)
        for camadas in ARQUITETURAS_NN.values())))
    arquitetura = min(busca, key=lambda a: busca[a][2])
    params = busca[arquitetura][1]

    def mlp(semente):
        modelo = espaco_mlp(optuna.trial.FixedTrial(params), ARQUITETURAS_NN[arquitetura])
        modelo.semente = semente
        modelo.fit(X["treino"], y["treino"])
        return {c: modelo.predict(X[c]) for c in CONJUNTOS}

    linhas.append(avaliar("MLP (semente 42)", nome, "", datas, y,
                          {c: busca[arquitetura][0].predict(X[c]) for c in CONJUNTOS}, arquitetura))
    linhas.append(avaliar("MLP (10 sementes)", nome, "", datas, y, media_sementes(mlp), arquitetura))

    xm, xs = X["treino"].mean(axis=0), X["treino"].std(axis=0)
    ym, ys = y["treino"].mean(), y["treino"].std()
    d = SimpleNamespace(Xp={c: ((X[c] - xm) / xs).astype(np.float32) for c in CONJUNTOS},
                        yp={c: ((y[c] - ym) / ys).astype(np.float32) for c in CONJUNTOS},
                        y_media=ym, y_desvio=ys)
    n = len(features)
    for familia, criar in [("Árvore suave (10 sementes)", lambda: DecisionTree(n, depth=4)),
                           ("Floresta suave (10 sementes)",
                            lambda: RandomForest(n, n_trees=10, depth=4, max_features=0.5))]:
        linhas.append(avaliar(familia, nome, "", datas, y,
                              media_sementes(lambda s: treinar_torch(d, criar, semente=s)[2])))
    return linhas


def sequenciais():
    d = preparar_mensal(6, ALVO, FEATURES_PRECO_VOLUME)
    datas = {c: d.partes[c]["data"] for c in CONJUNTOS}
    linhas = []
    for familia, classe in [("LSTM (10 sementes)", LSTMRegressor), ("BiLSTM (10 sementes)", BiLSTMRegressor)]:
        previsoes = media_sementes(
            lambda s: treinar(d, lambda: classe(len(d.features), hidden_dim=32), semente=s)[2])
        linhas.append(avaliar(familia, "8", "", datas, d.y, previsoes))
    return linhas


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    partes = carregar()
    for c in CONJUNTOS:
        print(f"{c:10s} {partes[c]['year_month'].min()} a {partes[c]['year_month'].max()} | {len(partes[c])} linhas")
    datas = {c: partes[c]["year_month"] for c in CONJUNTOS}
    y = {c: partes[c][ALVO].to_numpy() for c in CONJUNTOS}

    linhas = [{**r, "variante": "-"} for r in referencias(partes, datas, y)]
    for features in (FEATURES_PRECO_VOLUME, FEATURES_PRECO_VOLUME + FEATURES_EXTRAS):
        linhas += tabulares(partes, features, datas, y)
    linhas += sequenciais()

    tabela = pd.DataFrame(linhas).drop(columns="candidato").rename(
        columns={"familia": "modelo", "variante": "n_features"})
    tabela["codigo"] = versao_do_codigo()
    config.PASTA_RESULTADOS.mkdir(exist_ok=True)
    tabela.to_csv(config.PASTA_RESULTADOS / "features_extras.csv", index=False)

    pd.set_option("display.width", 200)
    print(tabela[["modelo", "n_features", "validacao_R2", "teste_R2", "validacao_rank_IC",
                  "teste_rank_IC"]].round(4).to_string(index=False))
    print(tabela.loc[tabela["detalhe"] != "", ["modelo", "n_features", "detalhe"]].to_string(index=False))
    correlacoes = pd.concat(partes.values())[FEATURES_PRECO_VOLUME + FEATURES_EXTRAS].corr().abs()
    pares = correlacoes.where(np.triu(np.ones(correlacoes.shape, dtype=bool), 1)).stack()
    print("\ncorrelações acima de 0,7:")
    print(pares[pares > 0.7].round(2).to_string())


if __name__ == "__main__":
    main()
