"""Filtro de liquidez: decide, mês a mês, quais ativos entram no universo
(top de volume financeiro do mês + presença mínima nos pregões)."""

import pandas as pd


class LiquidityFilter:

    def __init__(self, corte_volume_pct: float = 0.75, presenca_minima: float = 0.90):
        self.corte_volume_pct = corte_volume_pct
        self.presenca_minima = presenca_minima

    @staticmethod
    def calendario_pregoes(df: pd.DataFrame) -> pd.Series:
        """Nº de pregões por year_month, a partir das datas únicas do painel inteiro."""
        year_month = df["date"].dt.to_period("M").rename("year_month")
        return df.groupby(year_month)["date"].nunique()

    def agregar(self, df: pd.DataFrame, coluna_volume: str = "VOLUME R$") -> pd.DataFrame:
        """Por ticker/mês: volume financeiro médio diário, dias negociados e presença."""
        df = df.copy()
        df["year_month"] = df["date"].dt.to_period("M")

        pregoes_por_mes = self.calendario_pregoes(df)

        agg = df.groupby(["ticker", "year_month"]).agg(
            volume_medio_diario=(coluna_volume, "mean"),
            dias_negociados=("date", "nunique"),
        ).reset_index()

        agg = agg.merge(pregoes_por_mes.rename("pregoes_no_mes"), on="year_month")
        agg["presenca"] = agg["dias_negociados"] / agg["pregoes_no_mes"]

        return agg


    def elegiveis(self, agg: pd.DataFrame) -> pd.DataFrame:
        """Marca elegibilidade por ticker/mês: top (1 - corte_volume_pct) de
        volume dentro do próprio mês + presença mínima.

        Usa groupby(...).transform() em vez de groupby(...).apply() com uma
        função por grupo: a partir do pandas 2.2 o apply() passou a excluir
        a própria coluna de agrupamento do que é entregue à função (e ela
        também some do resultado) -- em pandas 3.0 isso virou erro, não só
        aviso. O transform() evita esse problema porque opera direto sobre a
        coluna 'volume_medio_diario', sem passar o grupo inteiro adiante.
        """
        limite_por_mes = agg.groupby("year_month")["volume_medio_diario"].transform(
            lambda s: s.quantile(self.corte_volume_pct)
        )
        resultado = agg.copy()
        resultado["elegivel"] = (
            (resultado["volume_medio_diario"] >= limite_por_mes)
            & (resultado["presenca"] >= self.presenca_minima)
        )
        return resultado[["ticker", "year_month", "elegivel"]]


    def aplicar(self, df: pd.DataFrame, coluna_volume: str = "VOLUME R$") -> pd.DataFrame:
        """Orquestra tudo e devolve o df original já filtrado, só com
        ticker/mês elegíveis."""
        agg = self.agregar(df, coluna_volume=coluna_volume)
        tabela_elegibilidade = self.elegiveis(agg)

        df = df.copy()
        df["year_month"] = df["date"].dt.to_period("M")

        df_filtrado = df.merge(tabela_elegibilidade, on=["ticker", "year_month"])
        df_filtrado = df_filtrado[df_filtrado["elegivel"]].drop(columns="elegivel")

        return df_filtrado

