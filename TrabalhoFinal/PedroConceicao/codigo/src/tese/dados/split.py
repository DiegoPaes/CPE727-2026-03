"""Preparação final do painel para os modelos: filtro de elegíveis e
divisão temporal treino / validação / teste.

Usado por TODOS os experimentos (comparação setorial, tuning, importância
de features, carteiras) -- por isso fica em dados/, e não dentro de um
experimento específico.

Regra central: as datas de corte são calculadas UMA VEZ sobre o painel
geral e reaproveitadas em todos os grupos setoriais, pra que "geral" e
"setorial" sejam comparados nos mesmos meses de teste.
"""

import pandas as pd


def preparar_dados_modelo(precos_mensais: pd.DataFrame, features_cols: list) -> pd.DataFrame:
    """Restringe aos ativos elegíveis e remove linhas com feature ou alvo faltando."""
    return (
        precos_mensais[precos_mensais["elegivel"]]
        .dropna(subset=features_cols + ["premio_risco_futuro"])
        .sort_values(["ticker", "year_month"])
        .copy()
    )


def cortes_temporais(dados_modelo: pd.DataFrame, train_frac: float = 0.8, val_frac: float = 0.9):
    """Datas de corte (por posição no calendário, não por linha) pra treino/
    validação/teste, calculadas sobre o conjunto de meses do painel passado."""
    meses_unicos = sorted(dados_modelo["year_month"].unique())
    n = len(meses_unicos)
    train_end = meses_unicos[int(n * train_frac)]
    val_end = meses_unicos[int(n * val_frac)]
    return train_end, val_end


def dividir_por_data(dados_modelo: pd.DataFrame, train_end, val_end):
    treino = dados_modelo[dados_modelo["year_month"] <= train_end]
    validacao = dados_modelo[(dados_modelo["year_month"] > train_end) & (dados_modelo["year_month"] <= val_end)]
    teste = dados_modelo[dados_modelo["year_month"] > val_end]
    return treino, validacao, teste
