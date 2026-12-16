"""Modelo SETORIAL em janela expansiva, com o mesmo protocolo do geral (training.janela_expansiva).

Cada setor usa só os próprios ativos:
    mensal : a cada mês do teste, hiperparâmetros (MLP, SVR) ou número de épocas escolhidos nos
             8 meses mais recentes e pesos refeitos com treino + validação;
    diário : pesos refeitos a cada pregão; hiperparâmetros e épocas fixos por setor, escolhidos na
             validação anterior ao teste (MLP e SVR: resultados/setorial_<modelo>_diario.csv).

Rodar, na pasta Dissertação:
    python -m training.setorial_expansiva                        # tudo (pula o que já existe)
    python -m training.setorial_expansiva --horizontes mensal linear mlp
    python -m training.setorial_expansiva --resumo               # só compara com o geral

Previsões: resultados/setorial_expansiva/<modelo>_<horizonte>.parquet
Comparação geral x setorial: resultados/setorial_expansiva.csv
"""

import argparse
import json
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from models.baseline_models.linear_regression import ALVO, metricas
from models.modelos_interessantes.lstm import (BiLSTMRegressor, LSTMRegressor, janelas_diarias,
                                              mascaras_temporais, preparar_mensal)
from tese import config
from tese.dados.carregar import carregar_setores
from training.janela_expansiva import (ARQUIVO_PREVISOES, PROCESSOS_SEQUENCIAIS, arvore, epocas_na_validacao,
                                       floresta, linear, mlp, passos_tabulares, sequencial, svr, um_periodo)
from training.setorial import CONJUNTOS

MODELOS = ["linear", "mlp", "svr", "arvore", "floresta", "lstm", "bilstm"]
HORIZONTES = ["mensal", "diario"]
TABULARES = {"linear": linear, "mlp": mlp, "svr": svr, "arvore": arvore, "floresta": floresta}
SEQUENCIAIS = {"lstm": LSTMRegressor, "bilstm": BiLSTMRegressor}
PASTA = config.PASTA_RESULTADOS / "setorial_expansiva"


def setor_por_ticker() -> pd.Series:
    return carregar_setores().set_index("ticker")["sector"]


def lista_de_setores() -> list:
    """Os mesmos setores da análise de treino único."""
    tabela = pd.read_csv(config.PASTA_RESULTADOS / "setorial_linear.csv")
    return sorted(tabela.loc[tabela["treinado"] == "setorial", "setor"].unique())


def quadro(modelo, horizonte, setor, datas, tickers, real, previsto) -> pd.DataFrame:
    return pd.DataFrame({"modelo": modelo, "horizonte": horizonte, "setor": setor, "data": datas,
                         "ticker": tickers, "real": real, "previsto": np.asarray(previsto, dtype=float)})


def em_data(serie: pd.Series) -> np.ndarray:
    if isinstance(serie.dtype, pd.PeriodDtype):
        return serie.dt.to_timestamp().to_numpy()
    return pd.to_datetime(serie).to_numpy()


# ------------------------------------------------------------------ mensal
def mensal_tabular(modelo: str, setor: str, passos: list) -> pd.DataFrame:
    do_setor = [{c: p[c][p[c]["sector"] == setor] for c in CONJUNTOS} for p in passos]
    do_setor = [p for p in do_setor if len(p["teste"])]          # setor pequeno: pode faltar um mês
    saida = []
    for linhas, _, reajuste in TABULARES[modelo](do_setor, tentativas=50):
        saida.append(quadro(modelo, "mensal", setor, em_data(linhas["year_month"]), linhas["ticker"].to_numpy(),
                            linhas[ALVO].to_numpy(), reajuste(linhas)))
    return pd.concat(saida, ignore_index=True)


def mensal_sequencial(modelo: str, setor: str, d, setores: pd.Series) -> pd.DataFrame:
    m = {c: (d.partes[c]["ticker"].map(setores) == setor).to_numpy() for c in CONJUNTOS}
    do_setor = SimpleNamespace(features=d.features,
                               partes={c: d.partes[c][m[c]] for c in CONJUNTOS},
                               y={c: d.y[c][m[c]] for c in CONJUNTOS},
                               Xp={c: d.Xp[c][m[c]] for c in CONJUNTOS})
    saida = []
    for linhas, _, reajuste in sequencial(do_setor, SEQUENCIAIS[modelo], batch_size=256):
        saida.append(quadro(modelo, "mensal", setor, em_data(linhas["data"]), linhas["ticker"].to_numpy(),
                            linhas["alvo"].to_numpy(), reajuste(linhas)))
    return pd.concat(saida, ignore_index=True)


# ------------------------------------------------------------------ diário
def hiperparametros_do_setor(modelo: str, setor: str) -> dict:
    tabela = pd.read_csv(config.PASTA_RESULTADOS / f"setorial_{modelo}_diario.csv")
    linha = tabela[(tabela["setor"] == setor) & (tabela["treinado"] == "setorial")]
    return json.loads(linha["detalhe"].iloc[0])


def diario(modelo: str, setor: str, X, info, setores: pd.Series) -> pd.DataFrame:
    mascara = (info["ticker"].map(setores) == setor).to_numpy()
    X, info = X[mascara], info[mascara]
    sequencial_ = modelo in SEQUENCIAIS
    entrada = X if sequencial_ else np.ascontiguousarray(X[:, -1, :])
    datas = pd.to_datetime(info["data"]).to_numpy()
    y = info["alvo"].to_numpy()
    params = hiperparametros_do_setor(modelo, setor) if modelo in ("mlp", "svr") else None
    epocas = epocas_na_validacao(modelo, entrada, info, "diario") \
        if modelo in ("arvore", "floresta", *SEQUENCIAIS) else None
    periodos = np.unique(datas[mascaras_temporais(info)["teste"]])
    lote = 1024 if sequencial_ else 256
    previstos = Parallel(n_jobs=PROCESSOS_SEQUENCIAIS if sequencial_ else -1)(
        delayed(um_periodo)(modelo, entrada, y, datas, t, params, epocas, lote) for t in periodos)
    tickers = info["ticker"].to_numpy()
    return pd.concat([quadro(modelo, "diario", setor, datas[datas == t], tickers[datas == t], y[datas == t], p)
                      for t, p in zip(periodos, previstos)], ignore_index=True)


# ------------------------------------------------------------------ comparação com o geral
def resumo() -> pd.DataFrame:
    """Geral x setorial nas MESMAS linhas de teste, por setor e no conjunto dos setores."""
    geral = pd.read_parquet(ARQUIVO_PREVISOES).query("conjunto == 'teste'")
    linhas = []
    for arquivo in sorted(PASTA.glob("*.parquet")):
        s = pd.read_parquet(arquivo)
        modelo, horizonte = s["modelo"].iloc[0], s["horizonte"].iloc[0]
        g = geral[(geral["modelo"] == modelo) & (geral["horizonte"] == horizonte)]
        junto = s.merge(g[["data", "ticker", "previsto", "real"]], on=["data", "ticker"],
                        suffixes=("", "_g"), validate="one_to_one")
        if len(junto) != len(s) or not np.allclose(junto["real"], junto["real_g"], atol=1e-5):
            raise ValueError(f"{arquivo.name}: linhas do setorial não batem com as do geral")
        for setor, parte in [("TODOS", junto), *junto.groupby("setor")]:
            real = parte["real"].to_numpy()
            for treinado, coluna in [("geral", "previsto_g"), ("setorial", "previsto")]:
                m = metricas(real, parte[coluna].to_numpy())
                linhas.append({"modelo": modelo, "horizonte": horizonte, "setor": setor, "treinado": treinado,
                               "n_teste": len(parte), **m})
    tabela = pd.DataFrame(linhas)
    tabela.to_csv(config.PASTA_RESULTADOS / "setorial_expansiva.csv", index=False)
    return tabela


def main(modelos, horizontes):
    PASTA.mkdir(parents=True, exist_ok=True)
    setores, nomes = setor_por_ticker(), lista_de_setores()
    passos = sequencias = janelas = None
    for horizonte in horizontes:
        for modelo in modelos:
            arquivo = PASTA / f"{modelo}_{horizonte}.parquet"
            if arquivo.exists():
                print(f"{arquivo.name} já existe: pulado")
                continue
            inicio = time.time()
            partes = []
            for setor in nomes:
                print(f"-- {modelo} {horizonte}: {setor}", flush=True)
                if horizonte == "diario":
                    janelas = janelas or janelas_diarias(20, ALVO)
                    partes.append(diario(modelo, setor, *janelas, setores))
                elif modelo in TABULARES:
                    passos = passos or passos_tabulares()
                    partes.append(mensal_tabular(modelo, setor, passos))
                else:
                    sequencias = sequencias or preparar_mensal(6, ALVO)
                    partes.append(mensal_sequencial(modelo, setor, sequencias, setores))
            pd.concat(partes, ignore_index=True).to_parquet(arquivo, index=False)
            print(f"== {modelo} {horizonte} pronto em {time.time() - inicio:.0f}s", flush=True)
    resumo()


if __name__ == "__main__":
    argumentos = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argumentos.add_argument("modelos", nargs="*", help=f"entre {MODELOS}; vazio = todos")
    argumentos.add_argument("--horizontes", nargs="+", default=HORIZONTES, choices=HORIZONTES)
    argumentos.add_argument("--resumo", action="store_true", help="só refaz a comparação com o geral")
    opcoes = argumentos.parse_args()
    desconhecidos = set(opcoes.modelos) - set(MODELOS)
    if desconhecidos:
        argumentos.error(f"modelos desconhecidos: {desconhecidos}")
    if opcoes.resumo:
        print(resumo().round(4).to_string(index=False))
    else:
        main(opcoes.modelos or MODELOS, opcoes.horizontes)
