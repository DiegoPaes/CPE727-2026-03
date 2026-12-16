"""Janela expansiva: o modelo é refeito a cada mês do teste (modelo GERAL).

Para cada mês t do teste (t = mês das entradas; prevê o período seguinte):
    conhecido : tudo até t-1 (o retorno dessas linhas já foi observado)
    validação : os 8 meses mais recentes do conhecido
    treino    : o restante
    prevê     : só o mês t

Três versões de cada modelo, avaliadas nas mesmas linhas de teste:
    fixo      : treino único, como no resto do projeto (o modelo do 1º passo
                aplicado a todo o teste)
    separada  : janela expansiva; os pesos usam só o treino
    reajuste  : janela expansiva; hiperparâmetros/épocas escolhidos na validação
                e os pesos refeitos com treino + validação
A regressão linear não tem o que escolher: "reajuste" usa todo o conhecido.

No semanal e no diário o modelo é reestimado A CADA PERÍODO do teste (cada semana ou pregão), com
todas as observações anteriores a ele. Para isso ser viável, os hiperparâmetros do MLP e do SVR
(resultados/hiperparametros_<horizonte>.json, de training.previsoes) e o número de épocas dos
modelos treinados por época ficam FIXOS, escolhidos na validação anterior ao teste; só os pesos
são refeitos. No mensal, hiperparâmetros e épocas são escolhidos de novo a cada mês.

Rodar, na pasta Dissertação:
    python -m training.janela_expansiva                  # tudo
    python -m training.janela_expansiva linear arvore    # só alguns
    python -m training.janela_expansiva linear_diario    # reestima a cada pregão
Os três horizontes: os nomes sem sufixo são os tabulares mensais; há ainda <modelo>_semanal e
<modelo>_diario, e lstm_/bilstm_ mensal, semanal e diario. A previsão de cada linha de teste (versão
"reajuste", a usada na apresentação) vai para resultados/previsoes_janela_expansiva.parquet.

Resultados: resultados/janela_expansiva_<modelo>.csv e, juntando os que
existirem, resultados/comparacao_treino_unico_x_expansiva.csv
"""

import argparse
import json
import time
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
from models.baseline_models.random_forest import RandomForest
from models.modelos_interessantes.lstm import (BiLSTMRegressor, LSTMRegressor, janelas_diarias,
                                              janelas_semanais, mascaras_temporais,
                                              preparar_mensal, treinar)
from tese import config
from tese.dados.split import cortes_temporais, preparar_dados_modelo
from training.registro import versao_do_codigo
from training.setorial import (ARQUITETURAS_NN, CONJUNTOS, SEMENTE, TODOS, calibrar, espaco_mlp, espaco_svr,
                               rank_ic, recortar, xy)

MESES_VALIDACAO = 8   # o mesmo tamanho da validação do treino único (80/10/10)
ARQUIVO_PREVISOES = config.PASTA_RESULTADOS / "previsoes_janela_expansiva.parquet"


def mascaras_do_passo(mes: pd.Series, t) -> dict:
    return {"treino": (mes <= t - MESES_VALIDACAO - 1).to_numpy(),
            "validacao": ((mes >= t - MESES_VALIDACAO) & (mes <= t - 1)).to_numpy(),
            "teste": (mes == t).to_numpy()}


def juntar(passos: list) -> dict:
    """passos: [(linhas_do_mes, prever_separada, prever_reajuste), ...] em ordem.

    prever(linhas) devolve a previsão. O modelo "separada" do primeiro passo é o
    treino único, porque o primeiro passo tem exatamente os cortes 80/10/10.
    """
    _, fixo, _ = passos[0]
    return {"fixo": [fixo(linhas) for linhas, _, _ in passos],
            "separada": [separada(linhas) for linhas, separada, _ in passos],
            "reajuste": [reajuste(linhas) for linhas, _, reajuste in passos]}


# ------------------------------------------------------------------ modelos tabulares
def passos_tabulares():
    dados = preparar_dados_modelo(carregar_painel_completo(), FEATURES)
    _, fim_validacao = cortes_temporais(dados)
    passos = []
    for t in sorted(m for m in dados["year_month"].unique() if m > fim_validacao):
        m = mascaras_do_passo(dados["year_month"], t)
        passos.append({c: dados[m[c]] for c in CONJUNTOS})
    return passos


def linear(passos, **_):
    saida = []
    for p in passos:
        modelos = [LinearRegression().fit(*xy(parte))
                   for parte in (p["treino"], pd.concat([p["treino"], p["validacao"]]))]
        saida.append((p["teste"], *[(lambda linhas, m=m: m.predict(xy(linhas)[0])) for m in modelos]))
    return saida


def _calibrados(passos, espaco, argumentos, tentativas):
    """argumentos: {nome: argumento do espaço}. Fica o de menor MSE de validação."""
    tarefas = [(i, nome) for i in range(len(passos)) for nome in argumentos]
    busca = dict(zip(tarefas, Parallel(n_jobs=-1, verbose=1)(
        delayed(calibrar)(espaco, argumentos[nome], passos[i], tentativas) for i, nome in tarefas)))

    saida = []
    for i, p in enumerate(passos):
        nome = min(argumentos, key=lambda n: busca[(i, n)][2])
        modelo, params, _ = busca[(i, nome)]
        X, y = xy(pd.concat([p["treino"], p["validacao"]]))
        refeito = espaco(optuna.trial.FixedTrial(params), argumentos[nome]).fit(X, y)
        print(f"  passo {i}: {nome} {params}")
        saida.append((p["teste"], *[(lambda linhas, m=m: m.predict(xy(linhas)[0]))
                                    for m in (modelo, refeito)]))
    return saida


def mlp(passos, tentativas):
    return _calibrados(passos, espaco_mlp, ARQUITETURAS_NN, tentativas)


def svr(passos, tentativas):
    return _calibrados(passos, espaco_svr, {"RBF": None}, tentativas)


def treinar_epocas(modelo, X, y, epocas, batch_size):
    """Mesmo otimizador de torch_trainer.train, por um número fixo de épocas."""
    otimizador = torch.optim.Adam(modelo.parameters(), lr=1e-3, weight_decay=1e-4)
    X, y = torch.from_numpy(X), torch.from_numpy(y)
    modelo.train()
    for _ in range(epocas):
        for lote in torch.randperm(len(y)).split(batch_size):
            otimizador.zero_grad()
            torch.nn.functional.mse_loss(modelo(X[lote]), y[lote]).backward()
            otimizador.step()
    return modelo.eval()


def _torch_tabular(passos, criar_modelo):
    def padronizado(parte_treino):
        X, y = xy(parte_treino)
        xm, xs, ym, ys = X.mean(axis=0), X.std(axis=0), y.mean(), y.std()
        xs[xs == 0] = 1
        fx = lambda linhas: ((xy(linhas)[0] - xm) / xs).astype(np.float32)
        fy = lambda linhas: ((xy(linhas)[1] - ym) / ys).astype(np.float32)

        def previsor(modelo):
            def prever(linhas):
                with torch.no_grad():
                    return modelo(torch.from_numpy(fx(linhas))).numpy() * ys + ym
            return prever
        return fx, fy, ym, ys, previsor

    saida = []
    for p in passos:
        fx, fy, ym, ys, previsor = padronizado(p["treino"])
        d = SimpleNamespace(Xp={c: fx(p[c]) for c in CONJUNTOS}, yp={c: fy(p[c]) for c in CONJUNTOS},
                            y_media=ym, y_desvio=ys)
        modelo, historico, _ = treinar_torch(d, criar_modelo, semente=SEMENTE)
        epocas = int(np.argmin(historico["val_loss"])) + 1

        conhecido = pd.concat([p["treino"], p["validacao"]])
        fx2, fy2, _, _, previsor2 = padronizado(conhecido)
        torch.manual_seed(SEMENTE)
        refeito = treinar_epocas(criar_modelo(), fx2(conhecido), fy2(conhecido), epocas, 256)
        print(f"  {p['teste']['year_month'].iloc[0]}: {epocas} épocas")
        saida.append((p["teste"], previsor(modelo), previsor2(refeito)))
    return saida


def arvore(passos, **_):
    return _torch_tabular(passos, lambda: DecisionTree(len(FEATURES), depth=4))


def floresta(passos, **_):
    return _torch_tabular(passos, lambda: RandomForest(len(FEATURES), n_trees=10,
                                                       depth=4, max_features=0.5))


# ------------------------------------------------------------------ LSTM e BiLSTM
def sequencial(d, classe, batch_size):
    """Devolve os passos e o DataFrame de todas as linhas de teste, na mesma ordem."""
    # junta os três conjuntos; recortar() repadroniza com o treino de cada passo
    tudo = SimpleNamespace(
        features=d.features,
        partes=pd.concat([d.partes[c] for c in CONJUNTOS], ignore_index=True),
        y=np.concatenate([d.y[c] for c in CONJUNTOS]),
        X=np.concatenate([d.Xp[c] for c in CONJUNTOS]),
    )

    def fatiar(mascaras):
        base = SimpleNamespace(features=tudo.features,
                               Xp={c: tudo.X for c in CONJUNTOS},
                               y={c: tudo.y for c in CONJUNTOS},
                               partes={c: tudo.partes for c in CONJUNTOS})
        return recortar(base, mascaras)

    criar = lambda: classe(len(d.features), hidden_dim=32)

    def previsor(modelo, referencia):
        """referencia: máscara das linhas cujas estatísticas padronizam a entrada."""
        xm, xs = tudo.X[referencia].mean(axis=(0, 1)), tudo.X[referencia].std(axis=(0, 1))
        xs[xs == 0] = 1
        ym, ys = tudo.y[referencia].mean(), tudo.y[referencia].std()

        def prever(linhas):
            X = torch.from_numpy(((tudo.X[linhas.index] - xm) / xs).astype(np.float32))
            with torch.no_grad():
                return torch.cat([modelo(lote) for lote in X.split(4096)]).numpy() * ys + ym
        return prever

    saida = []
    for t in sorted(d.partes["teste"]["mes"].unique()):
        m = mascaras_do_passo(tudo.partes["mes"], t)
        modelo, historico, _ = treinar(fatiar(m), criar, batch_size=batch_size, semente=SEMENTE)
        epocas = int(np.argmin(historico["val_loss"])) + 1

        conhecido = m["treino"] | m["validacao"]
        X, y = tudo.X[conhecido], tudo.y[conhecido]
        xs = X.std(axis=(0, 1))
        xs[xs == 0] = 1
        X = ((X - X.mean(axis=(0, 1))) / xs).astype(np.float32)
        y = ((y - y.mean()) / y.std()).astype(np.float32)
        torch.manual_seed(SEMENTE)
        refeito = treinar_epocas(criar(), X, y, epocas, batch_size)
        print(f"  {t}: {epocas} épocas", flush=True)
        saida.append((tudo.partes[m["teste"]], previsor(modelo, m["treino"]),
                      previsor(refeito, conhecido)))
    return saida


# ------------------------------------------------------------------ semanal e diário: um passo por período
def dados_do_horizonte(horizonte: str) -> tuple:
    """(X, info): janelas sem padronizar. Os modelos tabulares usam X[:, -1, :]."""
    if horizonte == "semanal":
        return janelas_semanais(12, ALVO)
    return janelas_diarias(20, ALVO)


def criar_rede(modelo: str):
    n = len(FEATURES)
    return {"arvore": lambda: DecisionTree(n, depth=4),
            "floresta": lambda: RandomForest(n, n_trees=10, depth=4, max_features=0.5),
            "lstm": lambda: LSTMRegressor(n, hidden_dim=32),
            "bilstm": lambda: BiLSTMRegressor(n, hidden_dim=32)}[modelo]()


def epocas_na_validacao(modelo: str, X, info, horizonte: str) -> int:
    """Número de épocas do melhor modelo na validação anterior ao teste (parada antecipada)."""
    m = mascaras_temporais(info)
    y = info["alvo"].to_numpy()
    eixos = tuple(range(X.ndim - 1))
    xm, xs = X[m["treino"]].mean(axis=eixos), X[m["treino"]].std(axis=eixos)
    xs[xs == 0] = 1
    ym, ys = y[m["treino"]].mean(), y[m["treino"]].std()
    d = SimpleNamespace(Xp={c: ((X[m[c]] - xm) / xs).astype(np.float32) for c in CONJUNTOS},
                        yp={c: ((y[m[c]] - ym) / ys).astype(np.float32) for c in CONJUNTOS},
                        y_media=ym, y_desvio=ys)
    lote = 1024 if horizonte == "diario" and X.ndim == 3 else 256
    ajuste = treinar if X.ndim == 3 else treinar_torch
    argumentos = {"batch_size": lote} if X.ndim == 3 else {}
    _, historico, _ = ajuste(d, lambda: criar_rede(modelo), semente=SEMENTE, **argumentos)
    return int(np.argmin(historico["val_loss"])) + 1


def um_periodo(modelo, X, y, datas, t, params, epocas, lote):
    """Ajusta com tudo o que é anterior a t e prevê as linhas do período t."""
    torch.set_num_threads(1)          # os períodos já rodam em paralelo
    conhecido, teste = datas < t, datas == t
    X_tr, y_tr = X[conhecido], y[conhecido]
    if modelo == "linear":
        return LinearRegression().fit(X_tr, y_tr).predict(X[teste])
    if modelo in ("mlp", "svr"):
        params = dict(params)
        if modelo == "mlp":
            regressor = espaco_mlp(optuna.trial.FixedTrial(params), ARQUITETURAS_NN[params.pop("arquitetura")])
        else:
            regressor = espaco_svr(optuna.trial.FixedTrial(params), None)
        return regressor.fit(X_tr, y_tr).predict(X[teste])
    eixos = tuple(range(X.ndim - 1))
    xm, xs = X_tr.mean(axis=eixos), X_tr.std(axis=eixos)
    xs[xs == 0] = 1
    ym, ys = y_tr.mean(), y_tr.std()
    torch.manual_seed(SEMENTE)
    rede = treinar_epocas(criar_rede(modelo), ((X_tr - xm) / xs).astype(np.float32),
                          ((y_tr - ym) / ys).astype(np.float32), epocas, lote)
    with torch.no_grad():
        return rede(torch.from_numpy(((X[teste] - xm) / xs).astype(np.float32))).numpy() * ys + ym


def periodo_a_periodo(modelo: str, horizonte: str, X, info, processos: int) -> pd.DataFrame:
    """Reestima o modelo em cada semana/pregão do teste e grava as previsões."""
    teste = mascaras_temporais(info)["teste"]
    datas = pd.to_datetime(info["data"]).to_numpy()
    y = info["alvo"].to_numpy()
    sequencial_ = modelo in ("lstm", "bilstm")
    entrada = X if sequencial_ else np.ascontiguousarray(X[:, -1, :])
    params = None
    if modelo in ("mlp", "svr"):
        arquivo = config.PASTA_RESULTADOS / f"hiperparametros_{horizonte}.json"
        params = {k: v for k, v in json.loads(arquivo.read_text(encoding="utf-8"))[modelo].items()
                  if k != "tentativas"}
    epocas = epocas_na_validacao(modelo, entrada, info, horizonte) \
        if modelo in ("arvore", "floresta", "lstm", "bilstm") else None
    lote = 1024 if horizonte == "diario" and sequencial_ else 256
    periodos = np.unique(datas[teste])
    print(f"{modelo} {horizonte}: {len(periodos)} reestimações, épocas = {epocas}", flush=True)
    previstos = Parallel(n_jobs=processos, verbose=1)(
        delayed(um_periodo)(modelo, entrada, y, datas, t, params, epocas, lote) for t in periodos)

    saida = pd.concat([pd.DataFrame({
        "modelo": modelo, "horizonte": horizonte, "conjunto": "teste", "data": datas[datas == t],
        "ticker": info["ticker"].to_numpy()[datas == t], "real": y[datas == t],
        "previsto": np.asarray(p, dtype=float)}) for t, p in zip(periodos, previstos)], ignore_index=True)
    gravar(saida, modelo, horizonte)
    return saida


def gravar(novas: pd.DataFrame, modelo: str, horizonte: str):
    if ARQUIVO_PREVISOES.exists():
        antigas = pd.read_parquet(ARQUIVO_PREVISOES)
        antigas = antigas[~((antigas["modelo"] == modelo) & (antigas["horizonte"] == horizonte))]
        novas = pd.concat([antigas, novas], ignore_index=True)
    novas.to_parquet(ARQUIVO_PREVISOES, index=False)


# ------------------------------------------------------------------ previsões linha a linha
def separar(nome: str) -> tuple:
    """"mlp" -> ("mlp", "mensal"); "mlp_diario" -> ("mlp", "diario")."""
    modelo, _, horizonte = nome.partition("_")
    return modelo, horizonte or "mensal"


def salvar_previsoes(nome, passos, alvo):
    """Grava as previsões "reajuste" deste modelo, substituindo as anteriores dele."""
    modelo, horizonte = separar(nome)
    saida = []
    for linhas, _, reajuste in passos:
        data = linhas["data"] if "data" in linhas else linhas["year_month"]
        data = data.dt.to_timestamp() if isinstance(data.dtype, pd.PeriodDtype) else pd.to_datetime(data)
        saida.append(pd.DataFrame({
            "modelo": modelo, "horizonte": horizonte, "conjunto": "teste", "data": data.to_numpy(),
            "ticker": linhas["ticker"].to_numpy(), "real": linhas[alvo].to_numpy(dtype=float),
            "previsto": np.asarray(reajuste(linhas), dtype=float)}))
    gravar(pd.concat(saida, ignore_index=True), modelo, horizonte)


# ------------------------------------------------------------------ avaliação
def resumir(nome, passos, coluna_data, coluna_mes, alvo) -> pd.DataFrame:
    linhas_teste = pd.concat([linhas for linhas, _, _ in passos])
    real = linhas_teste[alvo].to_numpy()
    sem_ultimo = (linhas_teste[coluna_mes] < linhas_teste[coluna_mes].max()).to_numpy()
    saida = []
    for versao, previsoes in juntar(passos).items():
        previsto = np.concatenate(previsoes)
        saida.append({"modelo": nome, "versao": versao, "n_teste": len(real),
                      **metricas(real, previsto),
                      "rank_IC": rank_ic(linhas_teste[coluna_data], real, previsto),
                      "R2_sem_ultimo_mes": metricas(real[sem_ultimo], previsto[sem_ultimo])["R2"]})
    return pd.DataFrame(saida)


TABULARES = {"linear": linear, "mlp": mlp, "svr": svr, "arvore": arvore, "floresta": floresta}


NOMES = [f"{m}{sufixo}" for sufixo in ["", "_semanal", "_diario"] for m in TABULARES] + \
    [f"{m}_{h}" for h in ["mensal", "semanal", "diario"] for m in ["lstm", "bilstm"]]
PROCESSOS_SEQUENCIAIS = 6      # cada processo copia as janelas: limita o uso de memória


def main(modelos, tentativas=50):
    tabulares, sequencias, janelas = None, None, {}
    for nome in modelos:
        inicio = time.time()
        modelo, horizonte = separar(nome)
        if horizonte == "mensal":
            if modelo in TABULARES:
                tabulares = tabulares or passos_tabulares()
                passos = TABULARES[modelo](tabulares, tentativas=tentativas)
                tabela = resumir(nome, passos, "year_month", "year_month", ALVO)
                salvar_previsoes(nome, passos, ALVO)
            else:
                sequencias = sequencias or preparar_mensal(6, ALVO)
                classe = LSTMRegressor if modelo == "lstm" else BiLSTMRegressor
                passos = sequencial(sequencias, classe, batch_size=256)
                tabela = resumir(nome, passos, "data", "mes", "alvo")
                salvar_previsoes(nome, passos, "alvo")
        else:
            if horizonte not in janelas:
                janelas[horizonte] = dados_do_horizonte(horizonte)
            processos = PROCESSOS_SEQUENCIAIS if modelo in ("lstm", "bilstm") else -1
            t = periodo_a_periodo(modelo, horizonte, *janelas[horizonte], processos)
            tabela = pd.DataFrame([{"modelo": nome, "versao": "reajuste", "n_teste": len(t),
                                    **metricas(t["real"].to_numpy(), t["previsto"].to_numpy()),
                                    "rank_IC": rank_ic(t["data"], t["real"], t["previsto"])}])
        tabela["codigo"] = versao_do_codigo()
        config.PASTA_RESULTADOS.mkdir(exist_ok=True)
        tabela.to_csv(config.PASTA_RESULTADOS / f"janela_expansiva_{nome}.csv", index=False)
        print(tabela.drop(columns="codigo").round(4).to_string(index=False))
        print(f"== {nome} pronto em {time.time() - inicio:.0f}s", flush=True)
    juntar_comparacao()


def juntar_comparacao():
    """Uma tabela só com todos os modelos já rodados."""
    arquivos = [config.PASTA_RESULTADOS / f"janela_expansiva_{nome}.csv" for nome in TODOS]
    pd.concat([pd.read_csv(a) for a in arquivos if a.exists()], ignore_index=True).to_csv(
        config.PASTA_RESULTADOS / "comparacao_treino_unico_x_expansiva.csv", index=False)


if __name__ == "__main__":
    argumentos = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    argumentos.add_argument("modelos", nargs="*", help=f"entre {NOMES}; vazio = todos")
    argumentos.add_argument("--tentativas", type=int, default=50, help="tentativas do Optuna (mensal)")
    opcoes = argumentos.parse_args()
    desconhecidos = set(opcoes.modelos) - set(NOMES)
    if desconhecidos:
        argumentos.error(f"modelos desconhecidos: {desconhecidos}")
    main(opcoes.modelos or NOMES, opcoes.tentativas)
