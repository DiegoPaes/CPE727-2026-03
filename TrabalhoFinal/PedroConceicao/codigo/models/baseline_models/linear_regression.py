"""Regressão linear múltipla (mínimos quadrados), como na apresentação.

    Y = b0 + b1*X1 + ... + b16*X16 + erro

- Y: prêmio de risco do mês t+1 = retorno SIMPLES do ativo - CDI do mês.
- X: as 16 features conhecidas no mês t (ver data/features.py).
- Um único modelo para todos os ativos elegíveis (modelo geral).
- Divisão por data: 80% dos meses para treino, 10% validação, 10% teste.
- Sem padronização e sem hiperparâmetros (o OLS não precisa).

Rodar, na pasta Dissertação:  python -m models.baseline_models.linear_regression
"""

import numpy as np
import pandas as pd
import torch

from data.features import FEATURES, carregar_painel_completo
from tese.dados.split import cortes_temporais, dividir_por_data, preparar_dados_modelo

ALVO = "premio_risco_futuro"


class LinearRegression:
    """beta = argmin soma (Y - X beta)^2."""

    def fit(self, X: np.ndarray, y: np.ndarray):
        A = torch.from_numpy(np.column_stack([np.ones(len(X)), X])).double()  # 1s = intercepto b0
        alvo = torch.from_numpy(np.array(y, dtype=float))[:, None]
        # mesmo resultado de (A'A)^-1 A'y, sem inverter a matriz; "gelsd" aceita
        # coluna constante (ex.: zerotrade dentro de um setor)
        self.beta = torch.linalg.lstsq(A, alvo, driver="gelsd").solution[:, 0].numpy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.beta[0] + X @ self.beta[1:]


def metricas(real: np.ndarray, previsto: np.ndarray) -> dict:
    erro2 = (real - previsto) ** 2
    mse = erro2.mean()
    return {
        # R2 usual: compara o modelo com a média do próprio conjunto avaliado
        "R2": 1 - erro2.sum() / ((real - real.mean()) ** 2).sum(),
        # R2 fora da amostra (Gu, Kelly e Xiu): compara com a previsão zero
        "R2_zero": 1 - erro2.sum() / (real ** 2).sum(),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
    }


def montar_dados(ultimo_mes: str | None = None) -> pd.DataFrame:
    """Painel só com linhas elegíveis e completas (o alvo já vem em retorno simples).

    ultimo_mes: último mês em que o retorno previsto pode acontecer
    (ex.: "2026-07"). None usa todos os dados.
    """
    dados = preparar_dados_modelo(carregar_painel_completo(), FEATURES)
    if ultimo_mes is not None:
        dados = dados[dados["year_month"] + 1 <= pd.Period(ultimo_mes, freq="M")]
    return dados


def rodar(ultimo_mes: str | None = None):
    """Treina no conjunto de treino e avalia em treino, validação e teste."""
    dados = montar_dados(ultimo_mes)
    partes = dividir_por_data(dados, *cortes_temporais(dados))
    nomes = ["treino", "validacao", "teste"]

    treino = partes[0]
    modelo = LinearRegression().fit(treino[FEATURES].to_numpy(), treino[ALVO].to_numpy())

    linhas = {}
    for nome, parte in zip(nomes, partes):
        previsto = modelo.predict(parte[FEATURES].to_numpy())
        linhas[nome] = {
            "inicio": parte["year_month"].min(),   # mês das features
            "fim": parte["year_month"].max(),
            "linhas": len(parte),
            **metricas(parte[ALVO].to_numpy(), previsto),
        }
    resultados = pd.DataFrame.from_dict(linhas, orient="index")
    coeficientes = pd.Series(modelo.beta, index=["intercepto", *FEATURES], name="beta")
    return modelo, resultados, coeficientes


if __name__ == "__main__":
    for titulo, ultimo_mes in [("TODOS OS DADOS", None), ("PERÍODO DA APRESENTAÇÃO (até 07/2026)", "2026-07")]:
        _, resultados, coeficientes = rodar(ultimo_mes)
        print(f"\n=== {titulo} ===")
        print(resultados.to_string(float_format="{:.5f}".format))
        print()
        print(coeficientes.round(5).to_string())
