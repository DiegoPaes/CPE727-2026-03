"""Leitura dos dados já baixados (etapa 1 do pipeline) e montagem do painel.

Os notebooks de modelagem (04 em diante) começam todos do mesmo jeito: ler
preços, CDI e setores e montar o painel mensal. Essa sequência fica aqui
pra não ser copiada em cada notebook:

    from tese.dados.carregar import carregar_painel
    precos_mensais = carregar_painel()
"""

import pandas as pd

from .. import config
from .fetchers import DolarDataFetcher
from .painel import construir_painel


def _ler(caminho, leitor, etapa):
    """Lê um arquivo e, se ele não existir, diz qual etapa do pipeline gera ele."""
    if not caminho.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {caminho}\n"
            f"Ele é gerado por: {etapa} (ver README.md, seção 'Como reproduzir')."
        )
    return leitor(caminho)


def carregar_precos() -> pd.DataFrame:
    """Preços diários do Yahoo Finance (uma linha por ticker/dia)."""
    precos = _ler(config.ARQUIVO_PRECOS_YAHOO, pd.read_parquet, "notebooks/02_download_yahoo.ipynb")
    return precos[~precos["ticker"].isin(config.TICKERS_EXCLUIDOS)]


def carregar_cdi() -> pd.DataFrame:
    """Série diária do CDI (colunas date, cdi_daily)."""
    return _ler(config.ARQUIVO_CDI, pd.read_parquet, "notebooks/03_download_cdi.ipynb")


def carregar_dolar() -> pd.DataFrame:
    """PTAX diária (colunas date, dolar). Baixa do Banco Central na primeira vez."""
    return DolarDataFetcher().fetch_daily_dolar()


def carregar_setores() -> pd.DataFrame:
    """Setor de cada ticker (colunas ticker, sector, industry)."""
    return _ler(config.ARQUIVO_SETORES, pd.read_csv, "scripts/buscar_setores.py")


def carregar_painel(com_setores: bool = True) -> pd.DataFrame:
    """Painel mensal ticker x mês com elegibilidade, alvo e as 8 features
    (ver `panel.construir_painel`), usando o período fixado em config.py."""
    df_setores = carregar_setores() if com_setores else None
    return construir_painel(carregar_precos(), carregar_cdi(), df_setores)
