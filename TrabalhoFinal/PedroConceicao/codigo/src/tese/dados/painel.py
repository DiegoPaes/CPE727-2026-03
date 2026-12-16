"""Construção do painel mensal (ticker x mês) usado nos modelos de regressão:
elegibilidade de liquidez, prêmio de risco (alvo) e as features de preço/volume.

Consolida em uma função só a lógica que foi validada célula a célula no
notebook notebooks/exploracao/analise_regressao_linear.ipynb -- ver esse
notebook pra contexto de cada etapa.
"""

import numpy as np
import pandas as pd

from ..config import FIM_AMOSTRA, INICIO_AMOSTRA
from .universo import LiquidityFilter

# As 8 features de preço/volume usadas nos modelos (momentum/reversão +
# risco/volume) -- ver slides 3 e 4 de apresentacoes/selecao_universo_liquidez.pptx
# pro significado de cada uma.
FEATURES_PRECO_VOLUME = [
    "reversao_1m", "momentum_3m", "momentum_6m", "momentum_12m",
    "chmom", "maxret", "retvol", "dolvol",
]


def construir_painel(
    df_precos_diario: pd.DataFrame,
    df_cdi: pd.DataFrame,
    df_setores: pd.DataFrame = None,
    corte_amostra: str = INICIO_AMOSTRA,
    fim_amostra: str = FIM_AMOSTRA,
    corte_volume_pct: float = 0.70,
    presenca_minima: float = 0.90,
) -> pd.DataFrame:
    """Monta o painel mensal ticker x year_month com elegibilidade de
    liquidez, prêmio de risco (alvo, já deslocado pra t+1 -- premio_risco_futuro)
    e as 8 features de preço/volume.

    Todos os retornos são SIMPLES (não logarítmicos). O prêmio de risco é o
    retorno do ativo menos o CDI capitalizado no mês.

    Parâmetros
    ----------
    df_precos_diario : colunas ticker, date, close, volume (dado diário cru,
        ex.: yahoo_dataset.parquet).
    df_cdi : colunas date, cdi_daily.
    df_setores : colunas ticker, sector (opcional -- saída de
        scripts/buscar_setores.py). Se None, a coluna 'sector' não é adicionada.
    corte_amostra : início da amostra (str ou Timestamp) -- default 2019-06-01
        por causa das anomalias de cobertura encontradas antes dessa data.
    fim_amostra : último dia usado (inclusive). Fixo em config.py pra que um
        download novo, com mais meses, não mude os resultados.
    corte_volume_pct, presenca_minima : parâmetros do LiquidityFilter.

    Retorna
    -------
    precos_mensais : DataFrame com uma linha por ticker/mês.
    """
    df = df_precos_diario.dropna(subset=["close"]).copy()
    df = df[df["close"] > 0].copy()  # remove preços corrompidos (ex.: MMAQ3/MMAQ4)
    df["VOLUME R$"] = df["volume"] * df["close"]
    df = df[(df["date"] >= corte_amostra) & (df["date"] <= fim_amostra)].copy()
    df["year_month"] = df["date"].dt.to_period("M")

    # --- painel mensal + retorno ---
    precos_mensais = (
        df.sort_values("date")
          .groupby(["ticker", "year_month"])
          .last()[["date", "close"]]
          .reset_index()
          .sort_values(["ticker", "year_month"])
    )

    # grade com todos os meses entre o primeiro e o último de cada ticker: assim
    # shift(k) significa sempre k meses, mesmo quando o ativo fica sem dados.
    # Os meses inseridos ficam vazios e são removidos no fim.
    limites = precos_mensais.groupby("ticker")["year_month"].agg(["min", "max"])
    grade = pd.MultiIndex.from_tuples(
        [(ticker, mes)
         for ticker, primeiro, ultimo in limites.itertuples()
         for mes in pd.period_range(primeiro, ultimo, freq="M")],
        names=["ticker", "year_month"],
    )
    precos_mensais = precos_mensais.set_index(["ticker", "year_month"]).reindex(grade).reset_index()

    # retorno simples: P_t / P_{t-1} - 1
    precos_mensais["retorno_mensal"] = (
        precos_mensais["close"] / precos_mensais.groupby("ticker")["close"].shift(1) - 1
    )

    # --- elegibilidade ---
    filtro = LiquidityFilter(corte_volume_pct=corte_volume_pct, presenca_minima=presenca_minima)
    agg = filtro.agregar(df, coluna_volume="VOLUME R$")
    elegibilidade = filtro.elegiveis(agg)
    precos_mensais = precos_mensais.merge(elegibilidade, on=["ticker", "year_month"], how="left")
    precos_mensais["elegivel"] = precos_mensais["elegivel"].fillna(False)

    # --- CDI / prêmio de risco (alvo) ---
    df_cdi = df_cdi.copy()
    df_cdi["year_month"] = df_cdi["date"].dt.to_period("M")
    cdi_mensal = df_cdi.groupby("year_month")["cdi_daily"].apply(lambda s: (1 + s).prod() - 1)
    cdi_mensal.name = "cdi_mensal"
    precos_mensais = precos_mensais.merge(cdi_mensal, on="year_month", how="left")
    precos_mensais["premio_risco"] = precos_mensais["retorno_mensal"] - precos_mensais["cdi_mensal"]

    # --- momentum / reversão ---
    precos_mensais["reversao_1m"] = precos_mensais["retorno_mensal"]
    # momentum: retorno acumulado, prod(1 + r) - 1, pulando o mês mais recente
    for coluna, meses in [("momentum_3m", 2), ("momentum_6m", 5), ("momentum_12m", 11)]:
        precos_mensais[coluna] = precos_mensais.groupby("ticker")["retorno_mensal"].transform(
            lambda s: (1 + s.shift(1)).rolling(meses).apply(np.prod, raw=True) - 1
        )
    precos_mensais["chmom"] = (
        precos_mensais.groupby("ticker")["momentum_6m"].transform(lambda s: s - s.shift(6))
    )

    # --- maxret / retvol / dolvol ---
    df = df.sort_values(["ticker", "date"])
    df["retorno_diario"] = df["close"] / df.groupby("ticker")["close"].shift(1) - 1
    # depois de um mês inteiro sem dados, a variação não é um retorno diário
    mes = df["date"].dt.year * 12 + df["date"].dt.month
    df.loc[mes - mes.groupby(df["ticker"]).shift(1) > 1, "retorno_diario"] = np.nan

    maxret_mensal = df.groupby(["ticker", "year_month"])["retorno_diario"].max().rename("maxret")
    retvol_mensal = df.groupby(["ticker", "year_month"])["retorno_diario"].std().rename("retvol")

    precos_mensais = precos_mensais.merge(maxret_mensal, on=["ticker", "year_month"], how="left")
    precos_mensais = precos_mensais.merge(retvol_mensal, on=["ticker", "year_month"], how="left")

    # 0 -> NaN antes do log (ativos sem volume no mês; ver notebook pra detalhe)
    agg["dolvol"] = np.log(agg["volume_medio_diario"].replace(0, np.nan))
    precos_mensais = precos_mensais.merge(
        agg[["ticker", "year_month", "dolvol"]],
        on=["ticker", "year_month"],
        how="left",
    )

    # --- alvo futuro (evita vazamento: feature em t prevê retorno de t+1) ---
    precos_mensais = precos_mensais.sort_values(["ticker", "year_month"])
    precos_mensais["premio_risco_futuro"] = (
        precos_mensais.groupby("ticker")["premio_risco"].shift(-1)
    )
    precos_mensais["retorno_bruto_futuro"] = (
        precos_mensais.groupby("ticker")["retorno_mensal"].shift(-1)
    )

    # remove os meses inseridos pela grade (sem nenhum pregão)
    precos_mensais = precos_mensais[precos_mensais["date"].notna()].reset_index(drop=True)

    # --- setor (opcional) ---
    if df_setores is not None:
        precos_mensais = precos_mensais.merge(
            df_setores[["ticker", "sector"]], on="ticker", how="left"
        )

    return precos_mensais
