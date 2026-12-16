import os
from typing import List, Optional

import numpy as np
import pandas as pd

from ..config import PASTA_PROCESSED, PASTA_RAW
from .fetchers import B3DataFetcher, CorporateEventsFetcher


class DataCleaner:
    @staticmethod
    def process_monthly_prices(df_raw: pd.DataFrame) -> pd.DataFrame:
        """Limpa o dataframe bruto, ajusta tipos e extrai o fechamento mensal."""
        df = df_raw.copy()

        # Converte datas e valores
        df['DT_PREG'] = pd.to_datetime(df['DT_PREG'])
        df['VL_FECH'] = pd.to_numeric(df['VL_FECH'].str.replace(',', '.'), errors='coerce')

        # Ordena por ativo e data
        df = df.sort_values(['CD_CVM', 'DT_PREG'])

        # Resample para o último dia útil do mês por empresa
        df_monthly = (
            df.groupby(['CD_CVM', pd.Grouper(key='DT_PREG', freq='M')])
            .last()
            .reset_index()
        )
        return df_monthly

    @staticmethod
    def apply_retroactive_adjustments(df_prices: pd.DataFrame, df_events: pd.DataFrame) -> pd.DataFrame:
        """
        Calcula fatores de ajuste cumulativos do presente para o passado (retroativo),
        garantindo que a série histórica fique contínua, sem saltos artificiais de preço
        nas datas de dividendo/JCP/desdobramento.
        """
        adjusted_dfs = []

        for ticker, group in df_prices.groupby("ticker"):
            group = group.sort_values("date").reset_index(drop=True)
            ticker_events = df_events[df_events["ticker"] == ticker].sort_values("ex_date")

            # Fator de ajuste diário, inicializado em 1.0
            cum_factor = np.ones(len(group))

            for _, event in ticker_events.iterrows():
                ex_date = event["ex_date"]
                event_type = event["event_type"]

                # Encontra o índice correspondente à data-ex
                ex_mask = group["date"] >= ex_date
                if not ex_mask.any():
                    continue

                ex_idx = group[ex_mask].index[0]

                if ex_idx == 0:
                    continue  # Evento ocorre antes do início da série

                # Fechamento do dia anterior à data-ex
                pre_ex_close = group.loc[ex_idx - 1, "close"]

                if event_type in ["DIVIDEND", "JCP"]:
                    cash_val = event["value"]
                    # Fator = (P_fechamento_anterior - Dividendo) / P_fechamento_anterior
                    if pre_ex_close > 0:
                        factor = (pre_ex_close - cash_val) / pre_ex_close
                    else:
                        factor = 1.0
                elif event_type in ["SPLIT", "DESDOBRAMENTO", "AGRUPAMENTO"]:
                    # Fator do desdobramento (ex: 2 para split 1:2 -> preços históricos divididos por 2)
                    factor = event["split_ratio"]
                else:
                    factor = 1.0

                # Multiplica todos os preços históricos ANTERIORES à data-ex pelo fator
                cum_factor[:ex_idx] *= factor

            # Aplica os fatores de ajuste retroativo ao OHLC
            group["adj_factor"] = cum_factor
            group["adj_open"] = (group["open"] * cum_factor).round(4)
            group["adj_high"] = (group["high"] * cum_factor).round(4)
            group["adj_low"] = (group["low"] * cum_factor).round(4)
            group["adj_close"] = (group["close"] * cum_factor).round(4)

            # Volume ajustado de forma inversa, para manter o valor financeiro total consistente
            group["adj_volume"] = (group["volume"] / cum_factor).round(2)

            adjusted_dfs.append(group)

        return pd.concat(adjusted_dfs, ignore_index=True)

    @staticmethod
    def build_adjusted_dataset(
        years: List[int],
        tickers: Optional[List[str]] = None,
        raw_data_dir: str = PASTA_RAW,
        processed_data_dir: str = PASTA_PROCESSED,
    ) -> pd.DataFrame:
        """
        Orquestra a pipeline completa a partir dos dados brutos:
          1. Baixa/lê o COTAHIST (B3DataFetcher) e salva os preços limpos de TODOS
             os ativos em `prices_daily.parquet` (não depende de rede por ticker).
          2. Busca dividendos/JCP/desdobramentos reais via Yahoo Finance
             (CorporateEventsFetcher) para os `tickers` pedidos — por padrão,
             todos os ativos presentes no COTAHIST.
          3. Aplica o ajuste retroativo e grava a série ajustada de cada ticker
             em `data/processed/adjusted/{ticker}.parquet`.
        """
        os.makedirs(processed_data_dir, exist_ok=True)
        adjusted_dir = os.path.join(processed_data_dir, "adjusted")
        os.makedirs(adjusted_dir, exist_ok=True)

        b3_fetcher = B3DataFetcher(raw_data_dir=raw_data_dir)
        df_prices = b3_fetcher.fetch_annual_quotes(years=years)
        df_prices.to_parquet(os.path.join(processed_data_dir, "prices_daily.parquet"), index=False)

        if tickers is None:
            tickers = sorted(df_prices["ticker"].unique().tolist())

        events_fetcher = CorporateEventsFetcher(cache_dir=os.path.join(raw_data_dir, "events"))
        df_events = events_fetcher.fetch_dividends_and_splits(tickers)

        df_adjusted = DataCleaner.apply_retroactive_adjustments(
            df_prices[df_prices["ticker"].isin(tickers)], df_events
        )

        for ticker, group in df_adjusted.groupby("ticker"):
            group.to_parquet(os.path.join(adjusted_dir, f"{ticker}.parquet"), index=False)

        return df_adjusted
