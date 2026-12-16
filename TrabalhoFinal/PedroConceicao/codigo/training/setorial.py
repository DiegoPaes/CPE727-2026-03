"""Análise por setor para todos os modelos: modelo GERAL x modelo SETORIAL.

Para cada modelo:
  - geral    : treinado com todos os ativos e avaliado no total e em cada setor;
  - setorial : treinado só com os ativos do setor e avaliado nesse setor.
Os meses de treino/validação/teste (80/10/10) são calculados sobre o painel
geral e usados em todos os grupos.

Todos os modelos são em PyTorch. MLP e SVR são calibrados com Optuna (50 tentativas,
minimizando o MSE de VALIDAÇÃO). No MLP, cada uma das arquiteturas NN1-NN5 de
Gu, Kelly e Xiu é calibrada e fica a de menor MSE de validação.
Os demais modelos usam hiperparâmetros fixos, sem calibração.

Rodar, na pasta Dissertação:
    python -m training.setorial                      # tudo
    python -m training.setorial linear mlp           # só alguns
    python -m training.setorial mlp --tentativas 5   # teste rápido
    python -m training.setorial linear_diario        # os tabulares também têm versão diária
Resultados: resultados/setorial_<modelo>.csv
"""

import argparse
import json
import time
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import optuna
import pandas as pd
import torch
from joblib import Parallel, delayed

from data.features import FEATURES, carregar_painel_completo
from models.baseline_models.comum import treinar_torch
from models.baseline_models.decision_tree import DecisionTree
from models.baseline_models.linear_regression import ALVO, LinearRegression, metricas
from models.baseline_models.mlp import RegressorMLP
from models.baseline_models.random_forest import RandomForest
from models.baseline_models.svr import RegressorSVR
from models.modelos_interessantes.lstm import (BiLSTMRegressor, LSTMRegressor, janelas_diarias,
                                              preparar_diario, preparar_mensal, tabular_do_ultimo_passo,
                                              treinar)
from tese import config
from tese.dados.carregar import carregar_setores
from tese.dados.split import cortes_temporais, dividir_por_data, preparar_dados_modelo
from training.registro import versao_do_codigo

GERAL = "GERAL"
CONJUNTOS = ["treino", "validacao", "teste"]
SEMENTE = config.RANDOM_STATE
MIN_ATIVOS_IC = 5   # com menos ativos na data, o rank IC não é calculado
TENTATIVAS_DIARIO = 20   # buscas do Optuna no diário (no mensal, 50), por custo

# pirâmide geométrica de Gu, Kelly e Xiu
ARQUITETURAS_NN = {
    "NN1": (32,),
    "NN2": (32, 16),
    "NN3": (32, 16, 8),
    "NN4": (32, 16, 8, 4),
    "NN5": (32, 16, 8, 4, 2),
}


# ------------------------------------------------------------------ comum
def grupos_mensais() -> dict:
    """{grupo: {treino, validacao, teste}} para o geral e cada setor."""
    dados = preparar_dados_modelo(carregar_painel_completo(), FEATURES)
    cortes = cortes_temporais(dados)
    grupos = {GERAL: dados}
    grupos.update({s: g for s, g in dados.groupby("sector")})

    saida = {}
    for nome, g in grupos.items():
        partes = dict(zip(CONJUNTOS, dividir_por_data(g, *cortes)))
        if len(partes["treino"]) < config.MIN_OBS_TREINO_SETOR or not len(partes["validacao"]) \
                or not len(partes["teste"]):
            print(f"[aviso] '{nome}' sem dados suficientes: fora da análise")
            continue
        saida[nome] = partes
    return saida


def tabular_diario() -> dict:
    """{conjunto: DataFrame} diário dos modelos tabulares: o último pregão de cada janela da LSTM.

    `data` é o pregão t; `year_month` repete a data, porque é a coluna que `comparar` usa no rank IC.
    """
    tab = tabular_do_ultimo_passo(*janelas_diarias(20, ALVO))
    return {c: p.assign(data=pd.to_datetime(p["data"]), year_month=pd.to_datetime(p["data"]))
            for c, p in tab.items()}


def grupos_diarios() -> dict:
    """Como grupos_mensais(), no horizonte diário."""
    tab = tabular_diario()
    setores = carregar_setores().set_index("ticker")["sector"]
    saida = {GERAL: tab}
    for s in sorted(setores.dropna().unique()):
        partes = {c: p[p["ticker"].map(setores) == s] for c, p in tab.items()}
        if len(partes["treino"]) >= config.MIN_OBS_TREINO_SETOR and len(partes["validacao"]) \
                and len(partes["teste"]):
            saida[s] = partes
    return saida


def rank_ic(datas, real, previsto) -> float:
    quadro = pd.DataFrame({"data": np.asarray(datas), "real": real, "previsto": previsto})
    ic = [g["previsto"].corr(g["real"], method="spearman")
          for _, g in quadro.groupby("data") if len(g) >= MIN_ATIVOS_IC]
    return float(np.nanmean(ic)) if ic else np.nan


def linha(setor, treinado, contagem, avaliados, detalhe=None) -> dict:
    """avaliados: {conjunto: (datas, real, previsto)} para validacao e teste."""
    saida = {"setor": setor, "treinado": treinado,
             **{f"n_{c}": contagem[c] for c in CONJUNTOS}}
    for conjunto, (datas, real, previsto) in avaliados.items():
        m = metricas(real, previsto)
        m["rank_IC"] = rank_ic(datas, real, previsto)
        saida.update({f"{conjunto}_{k}": v for k, v in m.items()})
    saida["detalhe"] = json.dumps(detalhe or {}, ensure_ascii=False)
    return saida


def comparar(grupos: dict, ajustar) -> list:
    """Monta as linhas geral x setorial.

    ajustar(nome_do_grupo) devolve (prever, detalhe), em que prever(partes)
    retorna a previsão para um DataFrame daquele painel.
    """
    ajustados = {nome: ajustar(nome) for nome in grupos}
    linhas = []
    for setor, partes in grupos.items():
        contagem = {c: len(partes[c]) for c in CONJUNTOS}
        usos = [("geral", GERAL)] + ([("setorial", setor)] if setor != GERAL else [])
        for treinado, origem in usos:
            prever, detalhe = ajustados[origem]
            avaliados = {c: (partes[c]["year_month"], partes[c][ALVO].to_numpy(), prever(partes[c]))
                         for c in ["validacao", "teste"]}
            linhas.append(linha(setor, treinado, contagem, avaliados, detalhe))
    return linhas


def xy(parte, features=FEATURES):
    return parte[features].to_numpy(), parte[ALVO].to_numpy()


# ------------------------------------------------------------------ linear
def rodar_linear(grupos, **_):
    def ajustar(nome):
        modelo = LinearRegression().fit(*xy(grupos[nome]["treino"]))
        return (lambda p: modelo.predict(xy(p)[0])), {}
    return comparar(grupos, ajustar)


# ------------------------------------------------------------------ MLP e SVR (Optuna)
def espaco_mlp(trial, camadas):
    # a ORDEM das sugestões faz parte do resultado do Optuna
    return RegressorMLP(
        camadas, semente=SEMENTE, max_iter=2000,
        alpha=trial.suggest_float("alpha", 1e-5, 1e0, log=True),
        learning_rate_init=trial.suggest_float("learning_rate_init", 1e-4, 1e-1, log=True),
        learning_rate=trial.suggest_categorical("learning_rate", ["constant", "invscaling", "adaptive"]),
        momentum=trial.suggest_float("momentum", 0.0, 0.99),
    )


def espaco_svr(trial, _):
    return RegressorSVR(
        semente=SEMENTE,
        C=trial.suggest_float("C", 1e-3, 1e2, log=True),
        epsilon=trial.suggest_float("epsilon", 1e-4, 1e0, log=True),
        gamma=trial.suggest_float("gamma", 1e-3, 1e1, log=True),
    )


def calibrar(espaco, argumento, partes, tentativas, features=FEATURES):
    """TPE minimizando o MSE de validação. Devolve (modelo, params, mse_validacao).
    O teste não é usado aqui."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X_tr, y_tr = xy(partes["treino"], features)
    X_val, y_val = xy(partes["validacao"], features)

    def objetivo(trial):
        previsto = espaco(trial, argumento).fit(X_tr, y_tr).predict(X_val)
        # se o SGD divergir, o erro não é finito e a tentativa é descartada
        mse = float(np.mean((y_val - previsto) ** 2))
        return mse if np.isfinite(mse) else float("inf")

    estudo = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEMENTE))
    estudo.optimize(objetivo, n_trials=tentativas)
    modelo = espaco(optuna.trial.FixedTrial(estudo.best_params), argumento).fit(X_tr, y_tr)
    return modelo, estudo.best_params, estudo.best_value


def rodar_mlp(grupos, tentativas, salvar_arquiteturas=True, **_):
    tarefas = [(g, nn) for g in grupos for nn in ARQUITETURAS_NN]
    print(f"MLP: {len(tarefas)} buscas de {tentativas} tentativas")
    saidas = Parallel(n_jobs=-1, verbose=1)(
        delayed(calibrar)(espaco_mlp, ARQUITETURAS_NN[nn], grupos[g], tentativas) for g, nn in tarefas)
    busca = dict(zip(tarefas, saidas))

    # validação de TODAS as arquiteturas (o teste só é visto para a escolhida)
    if salvar_arquiteturas:
        pd.DataFrame([{"setor": g, "arquitetura": nn, "camadas": str(ARQUITETURAS_NN[nn]),
                       "mse_validacao": mse, "parametros": json.dumps(p)}
                      for (g, nn), (_, p, mse) in busca.items()]
                     ).to_csv(config.PASTA_RESULTADOS / "setorial_mlp_arquiteturas.csv", index=False)

    def ajustar(nome):
        melhor = min(ARQUITETURAS_NN, key=lambda nn: busca[(nome, nn)][2])
        modelo, params, _ = busca[(nome, melhor)]
        return (lambda p: modelo.predict(xy(p)[0])), {"arquitetura": melhor, **params}
    return comparar(grupos, ajustar)


def rodar_svr(grupos, tentativas, **_):
    print(f"SVR: {len(grupos)} buscas de {tentativas} tentativas")
    saidas = Parallel(n_jobs=-1, verbose=1)(
        delayed(calibrar)(espaco_svr, None, grupos[g], tentativas) for g in grupos)
    busca = dict(zip(grupos, saidas))

    def ajustar(nome):
        modelo, params, _ = busca[nome]
        return (lambda p: modelo.predict(xy(p)[0])), params
    return comparar(grupos, ajustar)


# ------------------------------------------------------------------ árvore e floresta suaves
def ajustar_torch_tabular(partes, criar_modelo):
    """Treina um modelo PyTorch tabular em um grupo. Devolve (prever, detalhe)."""
    X = {c: xy(partes[c])[0] for c in CONJUNTOS}
    y = {c: xy(partes[c])[1] for c in CONJUNTOS}
    xm, xs = X["treino"].mean(axis=0), X["treino"].std(axis=0)
    xs[xs == 0] = 1          # ex.: zerotrade pode ser constante dentro de um setor
    ym, ys = y["treino"].mean(), y["treino"].std()

    def padronizar(v):
        return ((v - xm) / xs).astype(np.float32)

    d = SimpleNamespace(Xp={c: padronizar(X[c]) for c in CONJUNTOS},
                        yp={c: ((y[c] - ym) / ys).astype(np.float32) for c in CONJUNTOS},
                        y_media=ym, y_desvio=ys)
    modelo, _, _ = treinar_torch(d, criar_modelo, semente=SEMENTE)

    def prever(p):
        with torch.no_grad():
            return modelo(torch.from_numpy(padronizar(xy(p)[0]))).numpy() * ys + ym
    return prever, {"semente": SEMENTE}


def rodar_torch_tabular(grupos, criar_modelo):
    return comparar(grupos, lambda nome: ajustar_torch_tabular(grupos[nome], criar_modelo))


def rodar_arvore(grupos, **_):
    return rodar_torch_tabular(grupos, lambda: DecisionTree(len(FEATURES), depth=4))


def rodar_floresta(grupos, **_):
    return rodar_torch_tabular(grupos, lambda: RandomForest(len(FEATURES), n_trees=10,
                                                            depth=4, max_features=0.5))


# ------------------------------------------------------------------ LSTM e BiLSTM
def recortar(d, mascaras):
    """Subconjunto das sequências, repadronizado com o treino do próprio grupo."""
    X_tr = d.Xp["treino"][mascaras["treino"]]
    xm, xs = X_tr.mean(axis=(0, 1)), X_tr.std(axis=(0, 1))
    xs[xs == 0] = 1
    y = {c: d.y[c][mascaras[c]] for c in CONJUNTOS}
    ym, ys = y["treino"].mean(), y["treino"].std()
    return SimpleNamespace(
        features=d.features, y=y, y_media=ym, y_desvio=ys,
        partes={c: d.partes[c][mascaras[c]] for c in CONJUNTOS},
        Xp={c: ((d.Xp[c][mascaras[c]] - xm) / xs).astype(np.float32) for c in CONJUNTOS},
        yp={c: ((y[c] - ym) / ys).astype(np.float32) for c in CONJUNTOS},
    )


def rodar_sequencial(d, classe, batch_size):
    setores = carregar_setores().set_index("ticker")["sector"]
    setor_de = {c: d.partes[c]["ticker"].map(setores).to_numpy() for c in CONJUNTOS}
    mascaras = {GERAL: {c: np.ones(len(d.y[c]), dtype=bool) for c in CONJUNTOS}}
    for s in sorted(setores.dropna().unique()):
        m = {c: setor_de[c] == s for c in CONJUNTOS}
        if m["treino"].sum() >= config.MIN_OBS_TREINO_SETOR and m["validacao"].any() and m["teste"].any():
            mascaras[s] = m

    def prever_todas(d_treino):
        modelo, _, previsoes = treinar(
            d_treino, lambda: classe(len(d.features), hidden_dim=32), batch_size=batch_size, semente=SEMENTE)
        return previsoes

    geral = prever_todas(d)
    linhas = []
    for setor, m in mascaras.items():
        contagem = {c: int(m[c].sum()) for c in CONJUNTOS}
        usos = [("geral", {c: geral[c][m[c]] for c in CONJUNTOS})]
        if setor != GERAL:
            usos.append(("setorial", prever_todas(recortar(d, m))))
        for treinado, previsoes in usos:
            avaliados = {c: (d.partes[c]["data"][m[c]], d.y[c][m[c]], previsoes[c])
                         for c in ["validacao", "teste"]}
            linhas.append(linha(setor, treinado, contagem, avaliados, {"semente": SEMENTE}))
    return linhas


MENSAIS = {"linear": rodar_linear, "mlp": rodar_mlp, "svr": rodar_svr,
           "arvore": rodar_arvore, "floresta": rodar_floresta}
TABULARES_DIARIOS = {f"{nome}_diario": nome for nome in MENSAIS}   # nome: modelo
SEQUENCIAIS = {  # nome: (classe, horizonte)
    "lstm_mensal": (LSTMRegressor, "mensal"), "bilstm_mensal": (BiLSTMRegressor, "mensal"),
    "lstm_diario": (LSTMRegressor, "diario"), "bilstm_diario": (BiLSTMRegressor, "diario"),
}
TODOS = [*MENSAIS, *TABULARES_DIARIOS, *SEQUENCIAIS]


def salvar(nome, linhas):
    tabela = pd.DataFrame(linhas)
    tabela.insert(0, "modelo", nome)
    tabela["alvo"] = ALVO
    tabela["codigo"] = versao_do_codigo()
    tabela["quando"] = datetime.now().isoformat(sep=" ", timespec="seconds")
    config.PASTA_RESULTADOS.mkdir(exist_ok=True)
    tabela.to_csv(config.PASTA_RESULTADOS / f"setorial_{nome}.csv", index=False)
    return tabela


def main(modelos, tentativas=None):
    grupos = grupos_mensais()
    diarios = None
    sequencias = {}
    for nome in modelos:
        inicio = time.time()
        if nome in MENSAIS:
            linhas = MENSAIS[nome](grupos, tentativas=tentativas or 50)
        elif nome in TABULARES_DIARIOS:
            diarios = diarios or grupos_diarios()
            linhas = MENSAIS[TABULARES_DIARIOS[nome]](
                diarios, tentativas=tentativas or TENTATIVAS_DIARIO, salvar_arquiteturas=False)
        else:
            classe, horizonte = SEQUENCIAIS[nome]
            if horizonte not in sequencias:
                sequencias[horizonte] = (preparar_mensal(6, ALVO) if horizonte == "mensal"
                                         else preparar_diario(20, ALVO))
            linhas = rodar_sequencial(sequencias[horizonte], classe,
                                      batch_size=256 if horizonte == "mensal" else 1024)
        salvar(nome, linhas)
        print(f"== {nome} pronto em {time.time() - inicio:.0f}s", flush=True)


if __name__ == "__main__":
    argumentos = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argumentos.add_argument("modelos", nargs="*", help=f"entre {TODOS}; vazio = todos")
    argumentos.add_argument("--tentativas", type=int,
                            help=f"tentativas do Optuna (padrão: 50 no mensal, {TENTATIVAS_DIARIO} no diário)")
    opcoes = argumentos.parse_args()
    desconhecidos = set(opcoes.modelos) - set(TODOS)
    if desconhecidos:
        argumentos.error(f"modelos desconhecidos: {desconhecidos}")
    main(opcoes.modelos or TODOS, opcoes.tentativas)
