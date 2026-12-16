"""
Busca 3 features fundamentalistas (yfinance) para o universo elegivel de
liquidez: ep (earnings-to-price), lev (leverage) e operprof (operating
profitability) -- por trimestre, nao um valor unico "atual".

Como rodar (da pasta Tese, com o ambiente ativado -- ver README.md):

    python scripts/buscar_fundamentalistas.py

Precisa de internet (API do Yahoo Finance) e do
data/processed/yahoo_dataset.parquet gerado pelo notebook 02.

O que o script faz por ticker:
  1. Baixa o balanco e a DRE trimestrais (quarterly_balance_sheet /
     quarterly_income_stmt).
  2. Pra cada trimestre disponivel, calcula:
       - lev      = Total Liabilities / Total Assets
       - operprof = Operating Income / Total Revenue
       - ep       = lucro (somado nos ultimos ate 4 trimestres, "TTM") /
                    valor de mercado nesse trimestre (usa o preco real do
                    seu dataset de precos na data de fechamento do
                    trimestre, e o nº de acoes ATUAL como aproximacao --
                    ver observacao abaixo)
  3. Salva tudo em data/processed/fundamentalistas_universo.csv, uma linha
     por ticker/trimestre.

IMPORTANTE -- isso ainda NAO esta pronto pra entrar no painel mensal:
  - O nº de acoes em circulacao usado é o ATUAL (info['sharesOutstanding']),
    nao o de cada trimestre passado -- simplificacao razoavel pra empresas
    que não fizeram desdobramento/grupamento ou emissao grande no periodo,
    mas vale documentar como limitacao na dissertacao.
  - Falta aplicar a defasagem de divulgacao (uma empresa so "sabe" o
    resultado do trimestre X uns 1-3 meses depois do fechamento dele) --
    isso a gente faz no notebook, no mesmo estilo do que fizemos pro alvo
    (shift), quando for juntar esse CSV ao precos_mensais.
  - yfinance gratuito costuma cobrir só uns 4-5 anos de trimestres -- pode
    faltar cobertura pro inicio da sua amostra (jun/2019). O script imprime
    um resumo de cobertura no final pra você ver o tamanho do buraco.
"""
import os
import time
import numpy as np
import pandas as pd
import yfinance as yf

from tese.config import ARQUIVO_FUNDAMENTALISTAS, ARQUIVO_PRECOS_YAHOO

TICKERS_ELEGIVEIS = [
    'ABCB4', 'ABEV3', 'ALOS3', 'ALPA4', 'AMER3', 'ANIM3', 'ASAI3', 'AURE3', 'AXIA3', 'AXIA7',
    'AZZA3', 'B3SA3', 'BBAS3', 'BBDC3', 'BBDC4', 'BBSE3', 'BEEF3', 'BRAP4', 'BRAV3', 'BRKM5',
    'BRSR6', 'CAML3', 'CASH3', 'CBAV3', 'CEAB3', 'CMIG4', 'CMIN3', 'COGN3', 'CPFE3', 'CPLE3',
    'CSAN3', 'CSMG3', 'CSNA3', 'CURY3', 'CVCB3', 'CXSE3', 'CYRE3', 'DIRR3', 'DXCO3', 'ECOR3',
    'EGIE3', 'EMBJ3', 'ENEV3', 'EQTL3', 'EZTC3', 'FLRY3', 'GGBR4', 'GGPS3', 'GMAT3', 'GOAU4',
    'GRND3', 'HAPV3', 'HYPE3', 'INTB3', 'IRBR3', 'ISAE4', 'ITSA4', 'ITUB3', 'ITUB4', 'JHSF3',
    'KLBN4', 'LEVE3', 'LIGT3', 'LOGG3', 'LREN3', 'LWSA3', 'MBRF3', 'MDIA3', 'MDNE3', 'MGLU3',
    'MILS3', 'MOTV3', 'MOVI3', 'MRVE3', 'MULT3', 'MYPK3', 'NATU3', 'ONCO3', 'OPCT3', 'ORVR3',
    'PCAR3', 'PETR3', 'PETR4', 'PGMN3', 'PINE4', 'PLPL3', 'PNVL3', 'POMO3', 'POMO4', 'PRIO3',
    'PSSA3', 'RADL3', 'RAIL3', 'RAPT4', 'RDOR3', 'RECV3', 'RENT3', 'SAPR4', 'SBFG3', 'SBSP3',
    'SEER3', 'SIMH3', 'SLCE3', 'SMFT3', 'SMTO3', 'SUZB3', 'TEND3', 'TFCO4', 'TIMS3', 'TOTS3',
    'TTEN3', 'TUPY3', 'UGPA3', 'UNIP6', 'USIM5', 'VALE3', 'VAMO3', 'VBBR3', 'VIVA3', 'VIVT3',
    'VULC3', 'WEGE3', 'YDUQ3',
]
# Mesma lista do buscar_setores.py (universo elegivel de jul/2026). Se tiver
# mudado, so trocar aqui.

# Nomes de linha alternativos -- o yfinance nem sempre usa o mesmo rotulo
# pra todo ticker/mercado, entao tentamos algumas variacoes conhecidas.
LABELS = {
    "net_income": ["Net Income", "Net Income Common Stockholders", "Net Income Continuous Operations"],
    "total_liab": ["Total Liabilities Net Minority Interest", "Total Liab"],
    "total_assets": ["Total Assets"],
    "operating_income": ["Operating Income", "EBIT"],
    "total_revenue": ["Total Revenue", "Operating Revenue"],
}


def pegar_linha(df, chaves):
    """Retorna a primeira linha (Series indexada por data) cujo rotulo bate
    com algum nome em `chaves`, ou None se nenhuma existir no df."""
    for nome in chaves:
        if nome in df.index:
            return df.loc[nome]
    return None


def preco_mais_proximo(precos_ticker, data_alvo):
    """Acha o close mais proximo (olhando pra tras) da data_alvo dentro dos
    precos historicos daquele ticker."""
    candidatos = precos_ticker[precos_ticker["date"] <= data_alvo]
    if candidatos.empty:
        return None
    return candidatos.sort_values("date").iloc[-1]["close"]


# --- preco historico, pra calcular o valor de mercado em cada trimestre ---
df_precos = pd.read_parquet(ARQUIVO_PRECOS_YAHOO)
df_precos = df_precos.dropna(subset=["close"]).copy()
df_precos = df_precos[df_precos["close"] > 0].copy()

registros = []

for i, ticker in enumerate(TICKERS_ELEGIVEIS, start=1):
    yf_ticker = ticker + ".SA"
    try:
        tk = yf.Ticker(yf_ticker)
        bs = tk.quarterly_balance_sheet
        inc = tk.quarterly_income_stmt
        shares_atual = tk.info.get("sharesOutstanding")
    except Exception as e:
        print(f"  [{i}/{len(TICKERS_ELEGIVEIS)}] {ticker}: ERRO ao baixar ({e})")
        continue

    if bs is None or bs.empty or inc is None or inc.empty or not shares_atual:
        print(f"  [{i}/{len(TICKERS_ELEGIVEIS)}] {ticker}: sem dado suficiente, pulando")
        time.sleep(0.3)
        continue

    net_income = pegar_linha(inc, LABELS["net_income"])
    total_liab = pegar_linha(bs, LABELS["total_liab"])
    total_assets = pegar_linha(bs, LABELS["total_assets"])
    op_income = pegar_linha(inc, LABELS["operating_income"])
    total_revenue = pegar_linha(inc, LABELS["total_revenue"])

    precos_ticker = df_precos[df_precos["ticker"] == ticker]

    trimestres = sorted(inc.columns)  # datas de fim de trimestre, mais antigo primeiro
    n_registros_ticker = 0

    for j, trimestre in enumerate(trimestres):
        # TTM: soma o lucro desse trimestre + ate 3 anteriores disponiveis
        janela = trimestres[max(0, j - 3): j + 1]
        if net_income is None:
            ttm_lucro = None
        else:
            valores = [net_income.get(t) for t in janela if t in net_income.index]
            valores = [v for v in valores if pd.notna(v)]
            ttm_lucro = sum(valores) if valores else None

        preco = preco_mais_proximo(precos_ticker, trimestre)

        lev = None
        if total_liab is not None and total_assets is not None:
            ta = total_assets.get(trimestre)
            tl = total_liab.get(trimestre)
            if pd.notna(ta) and ta != 0 and pd.notna(tl):
                lev = tl / ta

        operprof = None
        if op_income is not None and total_revenue is not None:
            rev = total_revenue.get(trimestre)
            oi = op_income.get(trimestre)
            if pd.notna(rev) and rev != 0 and pd.notna(oi):
                operprof = oi / rev

        ep = None
        if ttm_lucro is not None and preco is not None:
            valor_mercado = shares_atual * preco
            if valor_mercado:
                ep = ttm_lucro / valor_mercado

        if lev is None and operprof is None and ep is None:
            continue

        registros.append({
            "ticker": ticker,
            "trimestre_fim": trimestre,
            "ep": ep,
            "lev": lev,
            "operprof": operprof,
            "n_trimestres_ttm": len([t for t in janela if net_income is not None and t in net_income.index and pd.notna(net_income.get(t))]),
        })
        n_registros_ticker += 1

    print(f"  [{i}/{len(TICKERS_ELEGIVEIS)}] {ticker}: {n_registros_ticker} trimestres")
    time.sleep(0.3)  # evita rate limit do Yahoo

df_fund = pd.DataFrame(registros)
df_fund.to_csv(ARQUIVO_FUNDAMENTALISTAS, index=False)

print(f"\nSalvo em data/processed/fundamentalistas_universo.csv ({len(df_fund)} linhas)")

print("\n--- Cobertura por ticker (primeiro/ultimo trimestre disponivel) ---")
if not df_fund.empty:
    cobertura = df_fund.groupby("ticker")["trimestre_fim"].agg(["min", "max", "count"])
    print(cobertura.sort_values("min"))
    print(f"\nTrimestre mais antigo em todo o universo: {df_fund['trimestre_fim'].min()}")
    print("Lembre-se: sua amostra de precos comeca em 2019-06 -- compare com a data acima")
    print("pra ver se sobra buraco no inicio do periodo.")
else:
    print("Nenhum registro coletado -- confira erros acima.")
