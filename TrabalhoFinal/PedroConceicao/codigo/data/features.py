"""As 16 features dos modelos: as 8 do painel, mais 7 de preço/volume e o dólar.

Todos os modelos usam `FEATURES` e `carregar_painel_completo()` daqui.
Todas as variáveis usam só informação até o último pregão do mês t.

    (8 do painel, em tese.dados.painel.FEATURES_PRECO_VOLUME)

    beta        : sensibilidade ao mercado, regressão diária nos últimos 126 pregões
    idiovol     : desvio-padrão dos resíduos dessa regressão
    amihud      : log da média de |retorno| / volume em R$ nos dias do mês
    zerotrade   : fração dos pregões do mês sem negócio
    std_dolvol  : desvio-padrão do log do volume diário em R$ no mês
    indmom      : momentum de 12 meses médio das OUTRAS ações elegíveis do setor
    amplitude   : média de (máxima - mínima) / fechamento no mês
    retorno_dolar : variação do dólar (PTAX venda) no mês; igual para todas as ações

Há duas versões com as MESMAS 16 variáveis:
    mensal : `carregar_painel_completo()`, um valor por ação e mês
    diária : `features_diarias()`, um valor por ação e pregão, em janelas móveis
             (1 mês = 21 pregões; momentum de 12 meses = 252 pregões etc.)

"Mercado" = média simples dos retornos das ações elegíveis no mês anterior.
Limitações: o setor é o cadastro atual do Yahoo, e os dados têm erros de preço.
"""

import numpy as np
import pandas as pd

from tese import config
from tese.dados.carregar import carregar_dolar, carregar_painel, carregar_precos, carregar_setores
from tese.dados.painel import FEATURES_PRECO_VOLUME

FEATURES_EXTRAS = ["beta", "idiovol", "amihud", "zerotrade", "std_dolvol", "indmom", "amplitude"]
FEATURES = FEATURES_PRECO_VOLUME + FEATURES_EXTRAS + ["retorno_dolar"]
JANELA_BETA, MINIMO_BETA = 126, 60
PREGOES_MES, MINIMO_MES = 21, 15      # janela de "1 mês" na versão diária


def _diario() -> dict:
    """Tabelas data x ticker."""
    precos = carregar_precos()
    precos = precos[(precos["close"] > 0)
                    & precos["date"].between(config.INICIO_AMOSTRA, config.FIM_AMOSTRA)]
    tabelas = {c: precos.pivot(index="date", columns="ticker", values=c).sort_index()
               for c in ["close", "high", "low", "volume"]}
    retorno = tabelas["close"] / tabelas["close"].shift(1) - 1
    for ticker, inicio, fim in config.RETORNOS_INVALIDOS:
        retorno.loc[inicio:fim, ticker] = np.nan
    tabelas["retorno"] = retorno
    return tabelas


def _permitido(painel: pd.DataFrame, datas: pd.DatetimeIndex, tickers: pd.Index) -> pd.DataFrame:
    """data x ticker: a ação era elegível no mês anterior (já conhecido no dia)."""
    meses = datas.to_period("M")
    tabela = pd.DataFrame(False, index=datas, columns=tickers)
    for ticker, grupo in painel[painel["elegivel"].astype(bool)].groupby("ticker"):
        tabela[ticker] = meses.isin(grupo["year_month"] + 1)
    return tabela


def _beta_idiovol(retorno: pd.DataFrame, mercado: pd.Series) -> pd.DataFrame:
    linhas = []
    meses = retorno.index.to_period("M")
    for mes in meses.unique():
        fim = np.flatnonzero(meses == mes)[-1] + 1
        r = retorno.iloc[max(0, fim - JANELA_BETA):fim]
        m = mercado.loc[r.index]
        for ticker in r.columns:
            validos = r[ticker].notna() & m.notna()
            if validos.sum() < MINIMO_BETA:
                continue
            x, y = m[validos].to_numpy(), r[ticker][validos].to_numpy()
            beta, intercepto = np.polyfit(x, y, 1)
            linhas.append((ticker, mes, beta, np.std(y - intercepto - beta * x, ddof=2)))
    return pd.DataFrame(linhas, columns=["ticker", "year_month", "beta", "idiovol"])


def _mensais(d: dict) -> pd.DataFrame:
    """amihud, zerotrade, std_dolvol e amplitude."""
    meses = d["close"].index.to_period("M")
    negociado = d["volume"].fillna(0) > 0
    dolvol = (d["close"] * d["volume"]).where(negociado)

    amihud = (d["retorno"].abs() / dolvol).groupby(meses).mean()
    quadros = {
        "amihud": np.log(amihud.where(amihud > 0)),
        "zerotrade": (~negociado).groupby(meses).mean(),
        "std_dolvol": np.log(dolvol).groupby(meses).std(),
        "amplitude": ((d["high"] - d["low"]) / d["close"]).groupby(meses).mean(),
    }
    longo = pd.concat({nome: q.stack() for nome, q in quadros.items()}, axis=1)
    longo.index.names = ["year_month", "ticker"]
    return longo.reset_index()


def _momentum_setor(painel: pd.DataFrame) -> pd.Series:
    """Média do momentum_12m dos pares do setor, sem contar a própria ação.
    Sem setor ou sem pares: média de todas as elegíveis do mês."""
    valor = painel["momentum_12m"].where(painel["elegivel"].astype(bool))
    mercado = valor.groupby(painel["year_month"]).transform("mean")
    setor = painel["sector"].where(painel["sector"] != "Sem classificacao")
    grupo = valor.groupby([painel["year_month"], setor])
    soma, n = grupo.transform("sum"), grupo.transform("count")
    pares = (soma - valor.fillna(0)) / (n - valor.notna()).replace(0, np.nan)
    return pares.fillna(mercado)


def retorno_dolar_mensal() -> pd.Series:
    """Última PTAX do mês t / última PTAX do mês t-1, menos 1. Índice: year_month."""
    ptax = carregar_dolar().set_index("date")["dolar"]
    ultima = ptax.groupby(ptax.index.to_period("M")).last()
    return ultima / ultima.shift(1) - 1


def carregar_painel_completo() -> pd.DataFrame:
    """Painel mensal com setores e as 16 features de `FEATURES`."""
    painel = adicionar_features_extras(carregar_painel())
    painel["retorno_dolar"] = painel["year_month"].map(retorno_dolar_mensal())
    return painel


def adicionar_features_extras(painel: pd.DataFrame) -> pd.DataFrame:
    """Recebe o painel mensal COM setores e devolve uma cópia com as 7 colunas novas."""
    d = _diario()

    # mercado: elegibilidade do mês anterior, que já era conhecida em cada dia
    permitido = _permitido(painel, d["retorno"].index, d["retorno"].columns)
    mercado = d["retorno"].where(permitido).mean(axis=1)

    colunas = painel[["ticker"]].drop_duplicates()["ticker"]
    retorno = d["retorno"][d["retorno"].columns.intersection(colunas)]

    saida = (painel.merge(_beta_idiovol(retorno, mercado), on=["ticker", "year_month"], how="left")
             .merge(_mensais(d), on=["ticker", "year_month"], how="left"))
    saida["indmom"] = _momentum_setor(saida)
    return saida


# ------------------------------------------------------------------ versão diária
def features_diarias() -> dict:
    """{nome da feature: tabela data x ticker}, na ordem de `FEATURES`.

    Cada valor usa só informação até o fechamento do próprio dia.
    """
    d = _diario()
    retorno, volume = d["retorno"], d["volume"]
    datas, tickers = retorno.index, retorno.columns

    def movel(tabela):
        return tabela.rolling(PREGOES_MES, min_periods=MINIMO_MES)

    # preço para os retornos acumulados: os saltos de erro conhecidos são anulados
    preco = d["close"].ffill(limit=5)
    for ticker, inicio, fim in config.RETORNOS_INVALIDOS:
        if fim is not None:
            for dia in preco.loc[inicio:fim].index:
                salto = preco[ticker].loc[dia] / preco[ticker].shift(1).loc[dia]
                preco.loc[dia:, ticker] /= salto

    def acumulado(inicio, fim):
        """Retorno entre `inicio` e `fim` pregões atrás."""
        return preco.shift(fim) / preco.shift(inicio) - 1

    saida = {
        "reversao_1m": acumulado(21, 0),
        "momentum_3m": acumulado(63, 21),
        "momentum_6m": acumulado(126, 21),
        "momentum_12m": acumulado(252, 21),
    }
    saida["chmom"] = saida["momentum_6m"] - saida["momentum_6m"].shift(126)

    negociado = volume.fillna(0) > 0
    reais = d["close"] * volume
    dolvol = reais.where(negociado)
    media_volume = movel(reais).mean()
    saida["maxret"] = movel(retorno).max()
    saida["retvol"] = movel(retorno).std()
    saida["dolvol"] = np.log(media_volume.where(media_volume > 0))

    # beta e idiovol: a mesma regressão da versão mensal, em janela móvel
    painel = carregar_painel(com_setores=False)
    permitido = _permitido(painel, datas, tickers)
    mercado = retorno.where(permitido).mean(axis=1)
    m = pd.DataFrame(np.repeat(mercado.to_numpy()[:, None], len(tickers), axis=1),
                     index=datas, columns=tickers).where(retorno.notna())
    r = retorno.where(m.notna())

    def media(tabela):
        return tabela.rolling(JANELA_BETA, min_periods=MINIMO_BETA).mean()

    var_m = media(m * m) - media(m) ** 2
    cov = media(r * m) - media(r) * media(m)
    var_r = media(r * r) - media(r) ** 2
    n = r.rolling(JANELA_BETA, min_periods=MINIMO_BETA).count()
    saida["beta"] = cov / var_m
    saida["idiovol"] = np.sqrt(((var_r - cov ** 2 / var_m) * n / (n - 2)).clip(lower=0))

    amihud = movel(retorno.abs() / dolvol).mean()
    saida["amihud"] = np.log(amihud.where(amihud > 0))
    saida["zerotrade"] = movel((~negociado).astype(float).where(d["close"].notna() | ~negociado)).mean()
    saida["std_dolvol"] = movel(np.log(dolvol)).std()

    # indmom: momentum_12m médio das outras ações elegíveis do setor
    setores = carregar_setores().set_index("ticker")["sector"].reindex(tickers)
    valor = saida["momentum_12m"].where(permitido)
    indmom = pd.DataFrame(np.nan, index=datas, columns=tickers)
    for setor in setores.dropna().unique():
        if setor == "Sem classificacao":
            continue
        nomes = setores.index[setores == setor]
        grupo = valor[nomes]
        soma = grupo.sum(axis=1).to_numpy()[:, None] - grupo.fillna(0)
        quantos = grupo.count(axis=1).to_numpy()[:, None] - grupo.notna()
        indmom[nomes] = soma / quantos.replace(0, np.nan)
    media_mercado = valor.mean(axis=1)
    saida["indmom"] = indmom.apply(lambda coluna: coluna.fillna(media_mercado))

    saida["amplitude"] = movel((d["high"] - d["low"]) / d["close"]).mean()

    ptax = carregar_dolar().set_index("date")["dolar"]
    ptax = ptax.reindex(ptax.index.union(datas)).ffill().reindex(datas)
    dolar = (ptax / ptax.shift(PREGOES_MES) - 1).to_numpy()
    saida["retorno_dolar"] = pd.DataFrame(np.repeat(dolar[:, None], len(tickers), axis=1),
                                          index=datas, columns=tickers)

    # depois de um erro de preço sem fim, nada mais daquela ação vale
    for ticker, inicio, fim in config.RETORNOS_INVALIDOS:
        if fim is None:
            for tabela in saida.values():
                tabela.loc[inicio:, ticker] = np.nan
    return {nome: saida[nome] for nome in FEATURES}
