"""
Busca setor/industria (yfinance) para o universo elegivel de liquidez.

Como rodar (da pasta Tese, com o ambiente ativado -- ver README.md):

    python scripts/buscar_setores.py

Precisa de internet (API do Yahoo Finance) e dos arquivos gerados pelos
notebooks 02 (precos) e 03 (CDI).

Saida: data/processed/setores_universo.csv com ticker, sector, industry.

-------------------------------------------------------------------------
POR QUE ESTE SCRIPT MUDOU (antes usava uma lista fixa de 123 tickers)
-------------------------------------------------------------------------
A versao anterior tinha `TICKERS_ELEGIVEIS` escrito na mao -- uma foto do
universo elegivel de julho/2026 (exatamente 123 tickers). Mas a
elegibilidade e recalculada MES A MES (top 30% de volume + presenca >= 90%),
e a composicao gira: 186 tickers distintos passam pelo filtro em algum mes
do painel, nao 123.

Consequencia da lista fixa: 64 dos 186 ativos do painel ficavam com
`sector = NaN` e sumiam de toda tabela setorial (o codigo faz
`dados_modelo["sector"].dropna()`), enquanto continuavam no treino do
modelo geral. Pior, o recorte nao era aleatorio -- por construcao, todo
ticker com setor era um sobrevivente ate jul/2026:

    persistencia media no painel   com setor: 81,8%   sem setor: 20,7%
    ainda elegivel em jul/2026     com setor: 100%    sem setor: 0%

Ou seja, as tabelas setoriais estavam medindo so os sobreviventes -- vies
de sobrevivencia classico, descartando 979 observacoes (12% do painel).

Agora a lista e derivada do proprio painel, com o mesmo criterio que os
modelos usam (elegivel + features/alvo nao nulos), entao GERAL e linhas
setoriais passam a falar do mesmo universo.
"""
import time

import pandas as pd

from tese.config import ARQUIVO_SETORES as SAIDA

# Rotulo para quem o Yahoo nao classifica (tipicamente papel deslistado ou
# que trocou de ticker). Antes esses viravam NaN e sumiam calados das
# tabelas setoriais; agora viram um grupo visivel, que voce pode excluir
# explicitamente da comparacao geral-vs-setorial se quiser -- mas ao menos
# aparece na contagem em vez de desaparecer.
ROTULO_SEM_CLASSIFICACAO = "Sem classificacao"


def tickers_do_painel():
    """Lista de tickers que entram no painel dos modelos -- o mesmo criterio
    de `preparar_dados_modelo`: elegiveis pelo filtro de liquidez e com
    todas as 8 features e o alvo preenchidos.

    Nao importa `comparacao_setorial.py` de proposito: aquele modulo puxa
    os modelos (sklearn) no topo, e aqui so precisamos do painel.
    """
    from tese.dados.carregar import carregar_painel
    from tese.dados.painel import FEATURES_PRECO_VOLUME

    # com_setores=False de proposito: e justamente o arquivo que este script gera.
    precos_mensais = carregar_painel(com_setores=False)

    dados_modelo = (
        precos_mensais[precos_mensais["elegivel"]]
        .dropna(subset=FEATURES_PRECO_VOLUME + ["premio_risco_futuro"])
    )
    return sorted(dados_modelo["ticker"].unique())


def buscar(tickers, pausa=0.3):
    """Consulta setor/industria no Yahoo para cada ticker."""
    import yfinance as yf  # import tardio: so precisa quando de fato vai buscar

    registros = []
    for i, ticker in enumerate(tickers, start=1):
        try:
            info = yf.Ticker(ticker + ".SA").info
            sector = info.get("sector")
            industry = info.get("industry")
        except Exception as e:
            sector, industry = None, None
            print(f"  [{i}/{len(tickers)}] {ticker}: ERRO ({e})")
        else:
            print(f"  [{i}/{len(tickers)}] {ticker}: {sector} / {industry}")
        registros.append({"ticker": ticker, "sector": sector, "industry": industry})
        time.sleep(pausa)  # evita rate limit do Yahoo
    return pd.DataFrame(registros)


if __name__ == "__main__":
    tickers = tickers_do_painel()
    print(f"Universo do painel: {len(tickers)} tickers elegiveis em algum mes da amostra.\n")

    df_setores = buscar(tickers)

    nao_classificados = int(df_setores["sector"].isna().sum())
    df_setores["sector"] = df_setores["sector"].fillna(ROTULO_SEM_CLASSIFICACAO)
    df_setores["industry"] = df_setores["industry"].fillna(ROTULO_SEM_CLASSIFICACAO)

    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    df_setores.to_csv(SAIDA, index=False)

    print("\n--- Distribuicao por setor ---")
    print(df_setores["sector"].value_counts(dropna=False))
    print(f"\nSem classificacao no Yahoo: {nao_classificados} de {len(df_setores)} "
          f"(provavelmente deslistados -- ficam no grupo '{ROTULO_SEM_CLASSIFICACAO}')")
    print(f"Salvo em {SAIDA} ({len(df_setores)} tickers)")
