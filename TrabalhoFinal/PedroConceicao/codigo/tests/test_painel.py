"""Testes do painel mensal com dados sintéticos (não precisam da pasta data/).

Rodar da pasta Tese:  pytest
"""

import numpy as np
import pandas as pd

from tese.dados.painel import FEATURES_PRECO_VOLUME, construir_painel


def _dados_sinteticos(n_tickers=10, inicio="2019-01-01", fim="2021-12-31", semente=0):
    """Preços diários aleatórios para alguns tickers e um CDI constante."""
    rng = np.random.default_rng(semente)
    datas = pd.bdate_range(inicio, fim)
    linhas = []
    for i in range(n_tickers):
        retornos = rng.normal(0, 0.02, len(datas))
        precos = 10 * np.exp(np.cumsum(retornos))
        volume = rng.integers(1_000, 100_000, len(datas)) * (i + 1)
        linhas.append(pd.DataFrame({"ticker": f"TCK{i}", "date": datas, "close": precos, "volume": volume}))
    df_precos = pd.concat(linhas, ignore_index=True)
    df_cdi = pd.DataFrame({"date": datas, "cdi_daily": 0.0004})
    return df_precos, df_cdi


def _painel(**kwargs):
    df_precos, df_cdi = _dados_sinteticos()
    return construir_painel(df_precos, df_cdi, corte_amostra="2019-01-01", fim_amostra="2021-12-31", **kwargs)


def test_alvo_e_o_premio_do_mes_seguinte():
    """Sem vazamento: premio_risco_futuro do mês t é o premio_risco do mês t+1."""
    painel = _painel().sort_values(["ticker", "year_month"])
    esperado = painel.groupby("ticker")["premio_risco"].shift(-1)
    pd.testing.assert_series_equal(painel["premio_risco_futuro"], esperado, check_names=False)


def test_retorno_simples_e_momentum_acumulado():
    df_precos, df_cdi = _dados_sinteticos(n_tickers=1)
    painel = construir_painel(df_precos, df_cdi, corte_amostra="2019-01-01", fim_amostra="2021-12-31")
    fechamento = df_precos.groupby(df_precos["date"].dt.to_period("M"))["close"].last()
    linha = painel.iloc[12]
    t = linha["year_month"]
    assert np.isclose(linha["retorno_mensal"], fechamento[t] / fechamento[t - 1] - 1)
    # momentum_6m: acumulado de t-5 a t-1
    assert np.isclose(linha["momentum_6m"], fechamento[t - 1] / fechamento[t - 6] - 1)
    dias = (df_cdi["date"].dt.to_period("M") == t).sum()
    assert np.isclose(linha["cdi_mensal"], 1.0004 ** dias - 1)


def test_mes_sem_dados_nao_junta_meses_vizinhos():
    df_precos, df_cdi = _dados_sinteticos()
    buraco = (df_precos["ticker"] == "TCK0") & (df_precos["date"].dt.to_period("M") == pd.Period("2020-03", "M"))
    painel = construir_painel(df_precos[~buraco], df_cdi, corte_amostra="2019-01-01", fim_amostra="2021-12-31")
    ativo = painel[painel["ticker"] == "TCK0"].set_index("year_month")
    assert pd.Period("2020-03", "M") not in ativo.index
    assert np.isnan(ativo.loc[pd.Period("2020-04", "M"), "retorno_mensal"])
    assert np.isnan(ativo.loc[pd.Period("2020-02", "M"), "premio_risco_futuro"])


def test_uma_linha_por_ticker_e_mes():
    painel = _painel()
    assert not painel.duplicated(["ticker", "year_month"]).any()


def test_todas_as_features_existem():
    painel = _painel()
    for coluna in FEATURES_PRECO_VOLUME + ["elegivel", "premio_risco_futuro"]:
        assert coluna in painel.columns


def test_fim_amostra_corta_os_meses():
    """Dado novo depois do FIM_AMOSTRA não pode entrar no painel."""
    df_precos, df_cdi = _dados_sinteticos(fim="2022-06-30")
    painel = construir_painel(df_precos, df_cdi, corte_amostra="2019-01-01", fim_amostra="2021-12-31")
    assert painel["year_month"].max() == pd.Period("2021-12", freq="M")


def test_elegibilidade_respeita_o_corte_de_volume():
    """Com corte de 70%, no máximo ~30% dos ativos são elegíveis em cada mês."""
    painel = _painel(corte_volume_pct=0.70)
    fracao = painel.groupby("year_month")["elegivel"].mean()
    assert (fracao <= 0.31).all()
