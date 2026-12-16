"""Figuras de avaliação para a apresentação: série temporal e scatter de cada modelo (teste).

Lê resultados/previsoes_janela_expansiva.parquet (gerado por training/janela_expansiva.py) e usa
training.avaliacao.avaliar_previsao. Rodar na pasta Dissertação:
    python -m scripts.figuras_avaliacao
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from tese import config
from training.avaliacao import avaliar_previsao
from training.janela_expansiva import ARQUIVO_PREVISOES
from training.previsoes import MODELOS

HORIZONTES = ["mensal", "diario"]
# 1º pregão depois do 2º turno: 26/10/2026. As séries usam a data t das entradas, e o retorno é o seguinte.
MARCOS = {"mensal": ("2026-09-01", "retorno de outubro (inclui 26/10)"),
          "diario": ("2026-10-23", "retorno de 26/10, pós-eleições")}

NOMES = {"linear": "Regressão linear", "mlp": "MLP", "svr": "SVR", "arvore": "Árvore suave",
         "floresta": "Floresta suave", "lstm": "LSTM", "bilstm": "BiLSTM"}
DESTINO = config.RAIZ / "apresentacoes" / "selecao_universo_liquidez2_beamer" / "img"


def painel_real_estimado(previsoes: pd.DataFrame) -> None:
    """Um só slide: média entre os ativos por data, real x estimado, todos os modelos e horizontes."""
    with plt.rc_context({"font.size": 10}):
        fig, eixos = plt.subplots(4, 4, figsize=(10, 4.75), sharex=True, sharey=True)
        pares = [(m, h) for m in MODELOS for h in HORIZONTES]
        for ax, (m, h) in zip(eixos.flat, pares):
            ax.set_title(f"{NOMES[m]} · {'diário' if h == 'diario' else h}", fontsize=10, pad=2)
            d = previsoes[(previsoes["modelo"] == m) & (previsoes["horizonte"] == h)
                          & (previsoes["conjunto"] == "teste")]
            ax.axhline(0, color="#c9c8c2", lw=0.8, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8.5)
            ax.axvline(pd.Timestamp(MARCOS[h][0]), color="#52514e", ls=":", lw=1.1, zorder=1,
                       label="pós-eleições (26/10)")
            if d.empty:
                ax.text(0.5, 0.75, "rodando", transform=ax.transAxes, ha="center", color="#8a8984")
                continue
            media = d.groupby("data")[["real", "previsto"]].mean() * 100
            marcador = "o" if h == "mensal" else None
            for coluna, rotulo, cor in [("real", "real", "#2a78d6"), ("previsto", "estimado", "#eb6834")]:
                ax.plot(media.index, media[coluna], color=cor, lw=1.2 if h == "mensal" else 0.8,
                        marker=marcador, ms=2.5, label=rotulo)
        for ax in eixos.flat[len(pares):]:
            ax.axis("off")
        eixos.flat[len(pares)].legend(*eixos.flat[0].get_legend_handles_labels(), loc="center", frameon=False)
        for ax in eixos.flat:
            ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(bymonth=[5, 7, 9, 11]))
            ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%m/%y"))
        for ax in (eixos[2, 2], eixos[2, 3]):          # sem painel embaixo: mostra as datas aqui
            ax.tick_params(labelbottom=True)
        fig.supylabel("prêmio de risco médio (%)", fontsize=9)
        fig.tight_layout(h_pad=0.6, w_pad=0.6)
        fig.savefig(DESTINO / "real_estimado_todos.png", dpi=220)
        plt.close(fig)


def main():
    previsoes = pd.read_parquet(ARQUIVO_PREVISOES)
    painel_real_estimado(previsoes)
    with plt.rc_context({"font.size": 13}):          # legível quando reduzida no slide
        for modelo in MODELOS:
            for h in HORIZONTES:
                d = previsoes[(previsoes["modelo"] == modelo) & (previsoes["horizonte"] == h)
                              & (previsoes["conjunto"] == "teste")]
                horizonte = "diário" if h == "diario" else h
                avaliar_previsao(d["real"], d["previsto"], f"{NOMES[modelo]} {horizonte}", datas=d["data"],
                                 mostrar=False, salvar_em=DESTINO / f"aval_{modelo}_{h}.png", marco=MARCOS[h])
    print("figuras em", DESTINO)


if __name__ == "__main__":
    main()
