"""Testes da função de avaliação com dados sintéticos (não precisam da pasta data/)."""

import numpy as np
import pandas as pd
import pytest

from training.avaliacao import avaliar_previsao, calcular_metricas


def _dados(n_datas=12, n_ativos=30, semente=0):
    rng = np.random.default_rng(semente)
    datas = np.repeat(pd.period_range("2024-01", periods=n_datas, freq="M"), n_ativos)
    return datas, rng.normal(0.01, 0.1, n_datas * n_ativos)


def test_previsao_perfeita():
    datas, y = _dados()
    m = calcular_metricas(y, y, datas)
    assert m["R2"] == pytest.approx(1) and m["R2_zero"] == pytest.approx(1)
    assert m["rank_IC"] == pytest.approx(1) and m["inclinacao"] == pytest.approx(1)
    assert m["vies"] == pytest.approx(0)


def test_media_do_conjunto_da_r2_zero_e_previsao_zero_da_r2_zero_oos():
    _, y = _dados()
    assert calcular_metricas(y, np.full_like(y, y.mean()))["R2"] == pytest.approx(0)
    assert calcular_metricas(y, np.zeros_like(y))["R2_zero"] == pytest.approx(0)


def test_r2_negativo_quando_a_previsao_e_deslocada():
    _, y = _dados()
    m = calcular_metricas(y, y + 0.5, y_media_treino=0.0)
    assert m["R2"] < 0 and m["R2_media_treino"] < 0 and m["vies"] == pytest.approx(0.5)


def test_recusa_nan_e_tamanhos_diferentes():
    _, y = _dados()
    with pytest.raises(ValueError):
        calcular_metricas(y, np.append(y[:-1], np.nan))
    with pytest.raises(ValueError):
        calcular_metricas(y, y[:-1])


def test_avaliar_sem_grafico_devolve_a_linha():
    datas, y = _dados()
    linha = avaliar_previsao(y, 0.3 * y, "teste", datas=datas, plotar=False)
    assert linha.name == "teste" and linha["n"] == len(y)
    assert linha["inclinacao"] == pytest.approx(1 / 0.3)
