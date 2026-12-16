"""Previsões de TODOS os modelos, nos horizontes mensal, semanal e diário.

Modelo geral (todos os ativos), treino único, cortes 80/10/10 e as 16 features.
Modelos: linear, MLP, SVR, árvore suave, floresta suave, LSTM e BiLSTM.

Mensal e diário usam as mesmas observações para os cinco modelos tabulares (linear, MLP,
SVR, árvore, floresta) e para a LSTM/BiLSTM, que leem uma janela de períodos (6 meses ou
20 pregões). No diário, os tabulares recebem só o último pregão de cada janela.

Hiperparâmetros de MLP e SVR (calibrados na VALIDAÇÃO; o teste não participa):
  mensal : os da rodada oficial, em resultados/setorial_mlp.csv e setorial_svr.csv;
  semanal e diário : busca do Optuna (20 tentativas), guardada em
           resultados/hiperparametros_<horizonte>.json e reaproveitada nas rodadas seguintes.

Saída: tabela longa em resultados/previsoes_geral_treino_unico.parquet, com as colunas
    modelo, horizonte, conjunto, data, ticker, real, previsto, media_treino
(uma linha por observação de validação e de teste). Quem avalia é o notebook
06_ranking_modelos.ipynb, com training.avaliacao.avaliar_previsao.

Rodar, na pasta Dissertação:
    python -m training.previsoes                              # tudo (mensal e diário)
    python -m training.previsoes --horizontes mensal          # só o mensal
    python -m training.previsoes --modelos linear lstm        # só alguns
    python -m training.previsoes --tentativas 5               # busca diária rápida
Quem não pede um modelo/horizonte mantém no arquivo o que já estava lá.
"""

import argparse
import json
import time
from types import SimpleNamespace

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed

from data.features import FEATURES
from models.baseline_models.decision_tree import DecisionTree
from models.baseline_models.linear_regression import ALVO, LinearRegression
from models.baseline_models.random_forest import RandomForest
from models.modelos_interessantes.lstm import (BiLSTMRegressor, LSTMRegressor, janelas_diarias, janelas_semanais,
                                              montar_sequencias, preparar_mensal, tabular_do_ultimo_passo,
                                              treinar)
from tese import config
from training.setorial import (ARQUITETURAS_NN, SEMENTE, TENTATIVAS_DIARIO, ajustar_torch_tabular, calibrar,
                               espaco_mlp, espaco_svr, grupos_mensais, xy)

MODELOS = ["linear", "mlp", "svr", "arvore", "floresta", "lstm", "bilstm"]
HORIZONTES = ["mensal", "semanal", "diario"]
CONJUNTOS = ["validacao", "teste"]          # o treino não é avaliado aqui
SEQ_LEN = {"mensal": 6, "semanal": 12, "diario": 20}
LOTE = {"mensal": 256, "semanal": 256, "diario": 1024}

ARQUIVO_PREVISOES = config.PASTA_RESULTADOS / "previsoes_geral_treino_unico.parquet"
ARQUIVO_HIPERPARAMETROS = {h: config.PASTA_RESULTADOS / f"hiperparametros_{h}.json"
                           for h in ["semanal", "diario"]}


def rotulo(modelo: str, horizonte: str) -> str:
    return f"{modelo}_{horizonte}"


# ------------------------------------------------------------------ dados
def carregar_dados(horizonte: str, sequenciais: bool = True) -> SimpleNamespace:
    """tab: {conjunto: DataFrame} dos modelos tabulares; seq: dados das sequências (LSTM/BiLSTM).

    `tab[c]` tem as features, o alvo (ALVO), `ticker` e `data` (uma data por observação).
    """
    if horizonte == "mensal":
        tab = {c: p.assign(data=p["year_month"]) for c, p in grupos_mensais()["GERAL"].items()}
        seq = preparar_mensal(SEQ_LEN["mensal"], ALVO) if sequenciais else None
    else:
        janelas = janelas_diarias if horizonte == "diario" else janelas_semanais
        X, info = janelas(SEQ_LEN[horizonte], ALVO)
        tab = tabular_do_ultimo_passo(X, info)
        seq = montar_sequencias(X, info, FEATURES) if sequenciais else None
        del X
    return SimpleNamespace(horizonte=horizonte, tab=tab, seq=seq)


# ------------------------------------------------------------------ hiperparâmetros de MLP e SVR
def _hiperparametros_mensais(modelo: str) -> dict:
    t = pd.read_csv(config.PASTA_RESULTADOS / f"setorial_{modelo}.csv")
    linha = t[(t["setor"] == "GERAL") & (t["treinado"] == "geral")].iloc[0]
    return json.loads(linha["detalhe"])


def _calibrar(modelo: str, horizonte: str, tab: dict, tentativas: int) -> dict:
    """Optuna na validação do horizonte. No MLP, cada arquitetura NN1-NN5 é calibrada e fica a de menor MSE."""
    print(f"calibrando {modelo} {horizonte}: {tentativas} tentativas" + (" por arquitetura" if modelo == "mlp" else ""))
    if modelo == "svr":
        _, params, _ = calibrar(espaco_svr, None, tab, tentativas)
        return params
    busca = Parallel(n_jobs=-1, verbose=1)(
        delayed(calibrar)(espaco_mlp, camadas, tab, tentativas) for camadas in ARQUITETURAS_NN.values())
    nome, (_, params, _) = min(zip(ARQUITETURAS_NN, busca), key=lambda x: x[1][2])
    return {"arquitetura": nome, **params}


def hiperparametros(modelo: str, horizonte: str, tab: dict, tentativas: int = TENTATIVAS_DIARIO) -> dict:
    if horizonte == "mensal":
        return _hiperparametros_mensais(modelo)
    arquivo = ARQUIVO_HIPERPARAMETROS[horizonte]
    guardados = json.loads(arquivo.read_text(encoding="utf-8")) if arquivo.exists() else {}
    if modelo not in guardados:
        guardados[modelo] = {"tentativas": tentativas, **_calibrar(modelo, horizonte, tab, tentativas)}
        arquivo.parent.mkdir(exist_ok=True)
        arquivo.write_text(json.dumps(guardados, indent=2, ensure_ascii=False), encoding="utf-8")
    return {k: v for k, v in guardados[modelo].items() if k != "tentativas"}


# ------------------------------------------------------------------ treino e previsão
def _prever_tabular(modelo: str, tab: dict, params: dict | None):
    """Treina um modelo tabular no treino e devolve a função prever(DataFrame)."""
    if modelo == "linear":
        m = LinearRegression().fit(*xy(tab["treino"]))
    elif modelo == "mlp":
        params = dict(params)
        camadas = ARQUITETURAS_NN[params.pop("arquitetura")]
        m = espaco_mlp(optuna.trial.FixedTrial(params), camadas).fit(*xy(tab["treino"]))
    elif modelo == "svr":
        m = espaco_svr(optuna.trial.FixedTrial(params), None).fit(*xy(tab["treino"]))
    elif modelo == "arvore":
        return ajustar_torch_tabular(tab, lambda: DecisionTree(len(FEATURES), depth=4))[0]
    elif modelo == "floresta":
        return ajustar_torch_tabular(
            tab, lambda: RandomForest(len(FEATURES), n_trees=10, depth=4, max_features=0.5))[0]
    else:
        raise ValueError(f"modelo tabular desconhecido: {modelo}")
    return lambda p: m.predict(xy(p)[0])


def prever(modelo: str, dados: SimpleNamespace, tentativas: int = TENTATIVAS_DIARIO) -> pd.DataFrame:
    """Tabela longa com as previsões de validação e teste de UM modelo em UM horizonte."""
    h = dados.horizonte
    if modelo in ("lstm", "bilstm"):
        classe = LSTMRegressor if modelo == "lstm" else BiLSTMRegressor
        d = dados.seq
        _, _, previsto = treinar(d, lambda: classe(len(d.features), hidden_dim=32),
                                 batch_size=LOTE[h], semente=SEMENTE)
        partes = {c: d.partes[c] for c in CONJUNTOS}
        real = {c: d.y[c] for c in CONJUNTOS}
        media_treino = float(d.y["treino"].mean())
    else:
        params = hiperparametros(modelo, h, dados.tab, tentativas) if modelo in ("mlp", "svr") else None
        prever_ = _prever_tabular(modelo, dados.tab, params)
        partes = {c: dados.tab[c] for c in CONJUNTOS}
        previsto = {c: prever_(partes[c]) for c in CONJUNTOS}
        real = {c: partes[c][ALVO].to_numpy() for c in CONJUNTOS}
        media_treino = float(dados.tab["treino"][ALVO].mean())

    return pd.concat([pd.DataFrame({
        "modelo": modelo, "horizonte": h, "conjunto": c,
        "data": _como_data(partes[c]["data"]), "ticker": partes[c]["ticker"].to_numpy(),
        "real": np.asarray(real[c], dtype=float), "previsto": np.asarray(previsto[c], dtype=float),
        "media_treino": media_treino}) for c in CONJUNTOS], ignore_index=True)


def _como_data(x) -> np.ndarray:
    s = pd.Series(x).reset_index(drop=True)
    return (s.dt.to_timestamp() if isinstance(s.dtype, pd.PeriodDtype) else pd.to_datetime(s)).to_numpy()


# ------------------------------------------------------------------ tudo e arquivo
def rodar(modelos=MODELOS, horizontes=HORIZONTES, tentativas: int = TENTATIVAS_DIARIO, salvar: bool = True) -> pd.DataFrame:
    """Treina e prevê. Com salvar=True, junta ao arquivo (substituindo só os pares pedidos)."""
    novas = []
    for h in horizontes:
        dados = carregar_dados(h, sequenciais=any(m in ("lstm", "bilstm") for m in modelos))
        for m in modelos:
            inicio = time.time()
            novas.append(prever(m, dados, tentativas))
            print(f"== {rotulo(m, h)} pronto em {time.time() - inicio:.0f}s", flush=True)
    novas = pd.concat(novas, ignore_index=True)
    if not salvar:
        return novas
    if ARQUIVO_PREVISOES.exists():
        antigas = pd.read_parquet(ARQUIVO_PREVISOES)
        pedidos = set(zip(novas["modelo"], novas["horizonte"]))
        antigas = antigas[[(m, h) not in pedidos for m, h in zip(antigas["modelo"], antigas["horizonte"])]]
        novas = pd.concat([antigas, novas], ignore_index=True)
    ARQUIVO_PREVISOES.parent.mkdir(exist_ok=True)
    novas.to_parquet(ARQUIVO_PREVISOES, index=False)
    print("gravado em", ARQUIVO_PREVISOES)
    return novas


if __name__ == "__main__":
    argumentos = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argumentos.add_argument("--modelos", nargs="*", default=MODELOS, choices=MODELOS)
    argumentos.add_argument("--horizontes", nargs="*", default=HORIZONTES, choices=HORIZONTES)
    argumentos.add_argument("--tentativas", type=int, default=TENTATIVAS_DIARIO,
                            help="tentativas do Optuna no MLP/SVR diário (só na primeira vez)")
    opcoes = argumentos.parse_args()
    rodar(opcoes.modelos, opcoes.horizontes, opcoes.tentativas)
