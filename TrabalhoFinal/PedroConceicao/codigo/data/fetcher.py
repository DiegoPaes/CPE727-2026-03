import pandas as pd
import numpy as np
import yfinance as yf
from torch.utils.data import Dataset


class DataFetcher:
    """Baixa dados do Yahoo Finance e normaliza o formato das colunas."""

    def __init__(self, tickers: list[str], data_inicio: str, data_fim: str):
        if not tickers:
            raise ValueError("tickers não pode ser vazio")
        if data_inicio >= data_fim:
            raise ValueError("data_inicio deve ser anterior a data_fim")

        self.tickers = tickers
        self.data_inicio = data_inicio
        self.data_fim = data_fim
        self.dados: pd.DataFrame | None = None


    def baixar_dados(self) -> pd.DataFrame:
        raw = yf.download(
            tickers=self.tickers,
            start=self.data_inicio,
            end=self.data_fim,
            auto_adjust=True,   # preços já ajustados por split/dividendo
            progress=False,
        )

        # 1 ticker -> colunas simples; N tickers -> MultiIndex (field, ticker)
        if isinstance(raw.columns, pd.MultiIndex) and len(self.tickers) == 1:
            raw.columns = raw.columns.get_level_values(0)

        self.dados = raw
        return self.dados



    



