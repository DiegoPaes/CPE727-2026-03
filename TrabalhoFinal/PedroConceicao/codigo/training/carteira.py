"""Carteira simulada no teste e erro de previsão por modelo, mensal e diário.

Regra da carteira (só comprada): em cada data t, comprar em pesos iguais os 10% de ações com o MAIOR
retorno previsto e ficar com elas um período (um mês, uma semana ou um pregão). Começa com R$ 100.000 e reinveste.

  estimado  : o patrimônio que o modelo "promete" (retornos PREVISTOS das ações escolhidas + CDI)
  realizado : o que de fato aconteceu (retornos REALIZADOS das mesmas ações + CDI)
  mercado   : todas as ações elegíveis, em pesos iguais
  cdi       : deixar o dinheiro no CDI

É uma simulação: sem corretagem, impostos, impacto de preço ou restrição de lote. A coluna com custo
usa uma HIPÓTESE ilustrativa de 0,1% sobre o valor negociado.

Erro (figura de mérito): RMSE do retorno previsto em cada data do teste; média ± desvio-padrão entre
as datas, em pontos percentuais.

Usa as previsões da JANELA EXPANSIVA mensal (o modelo é reestimado a cada mês do teste), de
resultados/previsoes_janela_expansiva.parquet (training.janela_expansiva). Rodar na pasta Dissertação:
    python -m training.carteira
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from tese import config
from tese.dados.carregar import carregar_cdi, carregar_precos
from training.janela_expansiva import ARQUIVO_PREVISOES
from training.previsoes import MODELOS

HORIZONTES = ["mensal", "diario"]
CAPITAL = 100_000.0
FRACAO = 0.10
CUSTO_ILUSTRATIVO = 0.001        # hipótese: 0,1% sobre o valor comprado ou vendido
NOMES = {"linear": "Regressão linear", "mlp": "MLP", "svr": "SVR", "arvore": "Árvore suave",
         "floresta": "Floresta suave", "lstm": "LSTM", "bilstm": "BiLSTM"}
AZUL, LARANJA, CINZA = "#2a78d6", "#eb6834", "#8a8984"
PASTA_IMG = config.RAIZ / "apresentacoes" / "selecao_universo_liquidez2_beamer" / "img"


def calendario(horizonte: str) -> pd.DataFrame:
    """Índice = data t; colunas: `fim` (data t+1) e `cdi` (CDI do período t+1)."""
    cdi = carregar_cdi().set_index("date")["cdi_daily"]
    if horizonte == "mensal":
        mensal = (1 + cdi).groupby(cdi.index.to_period("M")).prod() - 1
        t = mensal.index.to_timestamp()
        return pd.DataFrame({"fim": t + pd.offsets.MonthBegin(1), "cdi": mensal.shift(-1).to_numpy()}, index=t)
    precos = carregar_precos()
    precos = precos[(precos["close"] > 0) & precos["date"].between(config.INICIO_AMOSTRA, config.FIM_AMOSTRA)]
    datas = pd.DatetimeIndex(sorted(precos["date"].unique()))
    if horizonte == "semanal":           # t = último pregão da semana; o período é a semana seguinte
        semana = datas.to_period("W-FRI")
        ultimos = pd.DatetimeIndex(pd.Series(datas).groupby(semana).max())
        na_semana = (1 + cdi.reindex(datas)).groupby(semana).prod() - 1
        return pd.DataFrame({"fim": pd.Series(ultimos).shift(-1).to_numpy(),
                             "cdi": na_semana.shift(-1).to_numpy()}, index=ultimos)
    return pd.DataFrame({"fim": pd.Series(datas).shift(-1).to_numpy(),
                         "cdi": cdi.reindex(datas).shift(-1).to_numpy()}, index=datas)


def simular(previsoes: pd.DataFrame, cal: pd.DataFrame, fracao: float = FRACAO) -> pd.DataFrame:
    """Retornos por período de UM modelo. `previsoes`: data, ticker, real, previsto (excesso sobre o CDI)."""
    linhas, anterior = [], set()
    for data, g in previsoes.groupby("data", sort=True):
        fim, cdi = cal.loc[data, "fim"], cal.loc[data, "cdi"]
        if pd.isna(cdi):
            raise ValueError(f"sem CDI para o período depois de {data}")
        n = max(1, int(round(len(g) * fracao)))
        escolhidas = g.nlargest(n, "previsto")
        atual = set(escolhidas["ticker"])
        giro = 1 - len(atual & anterior) / n            # fração da carteira trocada
        custo = CUSTO_ILUSTRATIVO * (giro if not anterior else 2 * giro)
        anterior = atual
        linhas.append({"data": data, "fim": fim, "n": n, "giro": giro,
                       "estimado": escolhidas["previsto"].mean() + cdi,
                       "realizado": escolhidas["real"].mean() + cdi,
                       "com_custo": escolhidas["real"].mean() + cdi - custo,
                       "mercado": g["real"].mean() + cdi, "cdi": cdi})
    return pd.DataFrame(linhas)


def patrimonio(sim: pd.DataFrame, coluna: str) -> pd.Series:
    """Evolução de R$ 100.000, incluindo o ponto inicial."""
    valores = np.concatenate([[CAPITAL], CAPITAL * np.cumprod(1 + sim[coluna].to_numpy())])
    return pd.Series(valores, index=pd.DatetimeIndex([sim["data"].iloc[0], *sim["fim"]]))


def carteiras(previsoes: pd.DataFrame, horizonte: str) -> dict:
    cal = calendario(horizonte)
    do_horizonte = previsoes[(previsoes["horizonte"] == horizonte) & (previsoes["conjunto"] == "teste")]
    return {m: simular(do_horizonte[do_horizonte["modelo"] == m], cal) for m in MODELOS}


def resumo_carteiras(sims: dict, horizonte: str) -> pd.DataFrame:
    linhas = []
    for m, sim in sims.items():
        final = {c: patrimonio(sim, c).iloc[-1] for c in
                 ["estimado", "realizado", "com_custo", "mercado", "cdi"]}
        linhas.append({"horizonte": horizonte, "modelo": m, "periodos": len(sim),
                       "giro_medio": sim["giro"].iloc[1:].mean(), **final})
    return pd.DataFrame(linhas)


def figura_carteiras(sims: dict, horizonte: str) -> plt.Figure:
    fig, eixos = plt.subplots(2, 4, figsize=(15, 6.6), sharex=True, sharey=True)
    marcador = "o" if horizonte == "mensal" else None
    for ax, (m, sim) in zip(eixos.flat, sims.items()):
        series = [("cdi", "CDI", CINZA, "-", 1.5), ("mercado", "mercado (pesos iguais)", LARANJA, "-", 1.5),
                  ("estimado", "carteira: estimado pelo modelo", AZUL, "--", 2),
                  ("realizado", "carteira: o que aconteceu", AZUL, "-", 2)]
        for coluna, rotulo, cor, estilo, largura in series:
            v = patrimonio(sim, coluna) / 1000
            ax.plot(v.index, v.to_numpy(), color=cor, ls=estilo, lw=largura, label=rotulo,
                    marker=marcador if coluna == "realizado" else None, ms=4)
        final = {c: patrimonio(sim, c).iloc[-1] / 1000 for c in ["estimado", "realizado"]}
        ax.set_title(f"{NOMES[m]}\nestimado {final['estimado']:.1f} · real {final['realizado']:.1f}")
        ax.axhline(CAPITAL / 1000, color="#c9c8c2", lw=0.8, zorder=0)
        if horizonte == "diario":       # 1º pregão depois do 2º turno (25/10/2026)
            ax.axvline(pd.Timestamp("2026-10-26"), color="#52514e", ls=":", lw=1.3, zorder=1,
                       label="26/10: 1º pregão após o 2º turno")
        else:                           # o retorno de outubro inclui 26/10
            ax.axvline(pd.Timestamp("2026-10-01"), color="#52514e", ls=":", lw=1.3, zorder=1,
                       label="outubro (inclui 26/10)")
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}"))
    for ax in eixos[:, 0]:
        ax.set_ylabel("patrimônio (R$ mil)")
    for ax in eixos.flat:
        ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(bymonth=[5, 7, 9, 11]))
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%m/%y"))
    vazio = eixos.flat[-1]
    vazio.axis("off")
    vazio.legend(*eixos.flat[0].get_legend_handles_labels(), loc="center", frameon=False)
    fig.tight_layout()
    return fig


def erro_por_modelo(previsoes: pd.DataFrame) -> pd.DataFrame:
    """RMSE por data no teste: média e desvio-padrão entre datas (em %), com 'prever zero'."""
    teste = previsoes[previsoes["conjunto"] == "teste"]
    zero = teste[teste["modelo"] == "linear"].assign(modelo="zero", previsto=0.0)
    teste = pd.concat([teste, zero], ignore_index=True)
    erro2 = (teste["real"] - teste["previsto"]) ** 2
    por_data = np.sqrt(erro2.groupby([teste["modelo"], teste["horizonte"], teste["data"]]).mean()) * 100
    saida = por_data.groupby(level=[0, 1]).agg(["mean", "std", "count"])
    return saida.reindex(pd.MultiIndex.from_product([[*MODELOS, "zero"], HORIZONTES],
                                                    names=["modelo", "horizonte"]))


def main():
    previsoes = pd.read_parquet(ARQUIVO_PREVISOES)
    resumos = []
    for h in HORIZONTES:
        sims = carteiras(previsoes, h)
        resumos.append(resumo_carteiras(sims, h))
        with plt.rc_context({"font.size": 12}):
            fig = figura_carteiras(sims, h)
            fig.savefig(PASTA_IMG / f"carteira_{h}.png", dpi=130)
            plt.close(fig)
    resumo = pd.concat(resumos, ignore_index=True)
    erro = erro_por_modelo(previsoes)
    resumo.round(4).to_csv(config.PASTA_RESULTADOS / "carteira_simulada.csv", index=False)
    erro.round(4).to_csv(config.PASTA_RESULTADOS / "erro_por_modelo.csv")
    print(resumo.round(3).to_string(index=False))
    print(erro.round(3).to_string())


if __name__ == "__main__":
    main()
