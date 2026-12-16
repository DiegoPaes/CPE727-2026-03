"""O que os notebooks desta pasta têm em comum: dados, métricas e treino.

Assim todos os modelos usam exatamente os mesmos cortes e as mesmas contas.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.dataset import ReturnDataset
from data.features import FEATURES
from models.baseline_models.linear_regression import ALVO, metricas, montar_dados
from tese.dados.split import cortes_temporais, dividir_por_data
from training.torch_trainer import train


def carregar_dados(ultimo_mes: str | None = None) -> SimpleNamespace:
    """Divide o painel por data em treino/validação/teste (80/10/10).

    partes : DataFrame de cada conjunto
    X, y   : valores originais
    Xp, yp : padronizados com média e desvio SÓ do treino (para o PyTorch)
    """
    dados = montar_dados(ultimo_mes)
    partes = dict(zip(["treino", "validacao", "teste"],
                      dividir_por_data(dados, *cortes_temporais(dados))))

    X = {n: p[FEATURES].to_numpy() for n, p in partes.items()}
    y = {n: p[ALVO].to_numpy() for n, p in partes.items()}

    x_media, x_desvio = X["treino"].mean(axis=0), X["treino"].std(axis=0)
    x_desvio[x_desvio == 0] = 1      # variável constante no treino não é dividida por zero
    y_media, y_desvio = y["treino"].mean(), y["treino"].std()
    Xp = {n: ((v - x_media) / x_desvio).astype(np.float32) for n, v in X.items()}
    yp = {n: ((v - y_media) / y_desvio).astype(np.float32) for n, v in y.items()}

    for n, p in partes.items():
        print(f"{n:10s} features de {p['year_month'].min()} a {p['year_month'].max()} | {len(p)} linhas")

    return SimpleNamespace(partes=partes, X=X, y=y, Xp=Xp, yp=yp,
                           y_media=y_media, y_desvio=y_desvio,
                           features=FEATURES)


def avaliar(d: SimpleNamespace, previsoes: dict) -> pd.DataFrame:
    """Métricas de cada conjunto, na escala original do prêmio de risco."""
    linhas = {}
    for conjunto, previsto in previsoes.items():
        parte = d.partes[conjunto].assign(previsto=previsto)
        # Rank IC: correlação de Spearman dentro de cada mês, depois a média
        ic = parte.groupby("year_month").apply(
            lambda g: g["previsto"].corr(g[ALVO], method="spearman"), include_groups=False)
        linhas[conjunto] = {**metricas(d.y[conjunto], previsto), "rank_IC": ic.mean()}
    return pd.DataFrame.from_dict(linhas, orient="index").round(5)


def treinar_torch(d: SimpleNamespace, criar_modelo, semente: int = 42):
    """Treina com Adam e early stopping na validação; o teste não participa.

    Devolve (modelo, historico, previsoes na escala original).
    """
    torch.manual_seed(semente)
    treino = DataLoader(ReturnDataset(d.Xp["treino"], d.yp["treino"]), batch_size=256, shuffle=True)
    validacao = DataLoader(ReturnDataset(d.Xp["validacao"], d.yp["validacao"]), batch_size=1024)

    modelo, historico = train(criar_modelo(), treino, validacao,
                              epochs=200, patience=10, lr=1e-3, verbose=False)
    modelo.eval()
    with torch.no_grad():
        previsoes = {n: modelo(torch.from_numpy(v)).numpy() * d.y_desvio + d.y_media
                     for n, v in d.Xp.items()}
    return modelo, historico, previsoes
