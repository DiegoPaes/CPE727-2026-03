"""Avaliação padrão das previsões: UMA função para todos os modelos.

    from training.avaliacao import avaliar_previsao
    linha = avaliar_previsao(y_real, y_previsto, "lstm_mensal", datas=datas, conjunto="teste")

Para cada modelo e conjunto, `avaliar_previsao` desenha
  1. a série temporal: média entre os ativos, por data, do valor real e do estimado;
  2. o scatter y real x y estimado, com a reta de 45° (previsão perfeita) e a reta
     ajustada (se a inclinação fica abaixo de 1, o modelo prevê mais disperso que a realidade);
e devolve uma linha de métricas (pd.Series).

Sobre o R² negativo: a conta está certa (1 - SQE / SQT) e ele PODE ser negativo.
O R² compara o modelo com a previsão constante igual à média dos próprios dados avaliados;
valor negativo quer dizer que prever essa média teria errado menos. Para o diagnóstico,
a função devolve também:
  - R2_media_treino: o mesmo, mas contra a média do TREINO (a média do conjunto avaliado
    não é conhecida na hora da previsão, então este é o benchmark honesto);
  - R2_zero: contra a previsão zero (convenção de Gu, Kelly e Xiu);
  - vies (média prevista - média real) e inclinacao (cov(real, previsto) / var(previsto)):
    previsão deslocada ou dispersa demais é a causa usual de R² negativo.
As fórmulas de R2 e R2_zero ficam em models.baseline_models.linear_regression.metricas e
o rank IC em training.setorial.rank_ic; aqui só se reúnem.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models.baseline_models.linear_regression import metricas
from training.setorial import rank_ic

MAX_PONTOS_SCATTER = 30_000     # só para desenhar; as métricas usam todos os pontos


def _como_array(valores, nome: str) -> np.ndarray:
    v = np.asarray(valores, dtype=float).reshape(-1)
    if not np.isfinite(v).all():
        raise ValueError(f"{nome} tem {(~np.isfinite(v)).sum()} valores não finitos (NaN ou inf)")
    return v


def calcular_metricas(y_real, y_previsto, datas=None, y_media_treino: float | None = None) -> pd.Series:
    """Métricas de um conjunto. `datas` (uma por previsão) habilita o rank IC."""
    real, prev = _como_array(y_real, "y_real"), _como_array(y_previsto, "y_previsto")
    if real.shape != prev.shape:
        raise ValueError(f"y_real {real.shape} e y_previsto {prev.shape} têm tamanhos diferentes")

    erro = real - prev
    saida = {"n": len(real), **metricas(real, prev)}
    saida.pop("MSE")
    if y_media_treino is not None:
        saida["R2_media_treino"] = 1 - (erro ** 2).sum() / ((real - y_media_treino) ** 2).sum()
    saida["MAE"] = np.abs(erro).mean()
    saida["corr"] = np.corrcoef(real, prev)[0, 1] if prev.std() > 0 and real.std() > 0 else np.nan
    saida["inclinacao"] = np.cov(real, prev)[0, 1] / prev.var(ddof=1) if prev.std() > 0 else np.nan
    saida["vies"] = prev.mean() - real.mean()
    saida["acerto_sinal"] = float((np.sign(real) == np.sign(prev)).mean())
    if datas is not None:
        saida["rank_IC"] = rank_ic(datas, real, prev)
    return pd.Series(saida)


def _para_timestamp(indice) -> pd.Index:
    return indice.to_timestamp() if isinstance(indice, pd.PeriodIndex) else indice


def plotar_previsao(y_real, y_previsto, nome: str, datas=None, conjunto: str = "teste",
                    tickers=None, ticker: str | None = None, metricas_: pd.Series | None = None,
                    marco: tuple | None = None):
    """Série temporal e scatter. Com `ticker` (e `tickers` alinhados), a série é só desse ativo."""
    real, prev = _como_array(y_real, "y_real"), _como_array(y_previsto, "y_previsto")
    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.7, 1]})

    # 1) série temporal
    quadro = pd.DataFrame({"real": real, "previsto": prev})
    quadro["data"] = np.arange(len(real)) if datas is None else np.asarray(datas)
    if ticker is not None:
        quadro = quadro[np.asarray(tickers) == ticker]
    serie = quadro.groupby("data")[["real", "previsto"]].mean().sort_index()
    serie.index = _para_timestamp(pd.Index(serie.index))
    marcador = "o" if len(serie) <= 60 else None
    ax_t.plot(serie.index, serie["real"], marker=marcador, ms=4, lw=1.3, label="real")
    ax_t.plot(serie.index, serie["previsto"], marker=marcador, ms=4, lw=1.3, label="estimado")
    ax_t.axhline(0, color="gray", lw=0.6)
    ax_t.set(title=f"{nome} · {conjunto}: " + (ticker if ticker else "média entre os ativos") + ", por data",
             xlabel="data", ylabel="prêmio de risco")
    if marco is not None:                        # (data, rótulo): evento marcado na série
        ax_t.axvline(pd.Timestamp(marco[0]), color="#52514e", ls=":", lw=1.5, zorder=1, label=marco[1])
    ax_t.legend()

    # 2) scatter y real x y estimado
    n = len(real)
    if n > MAX_PONTOS_SCATTER:
        usar = np.random.default_rng(0).choice(n, MAX_PONTOS_SCATTER, replace=False)
        x, y = prev[usar], real[usar]
    else:
        x, y = prev, real
    limite = np.quantile(np.abs(np.concatenate([real, prev])), 0.995)
    ax_s.scatter(x, y, s=6, alpha=0.25, color="tab:blue", linewidths=0)
    ax_s.plot([-limite, limite], [-limite, limite], color="black", lw=1, label="45° (perfeito)")
    if prev.std() > 0:
        b, a = np.polyfit(prev, real, 1)
        ax_s.plot([-limite, limite], [a - b * limite, a + b * limite], color="tab:red", lw=1.3,
                  label=f"ajuste (inclinação {b:.2f})")
    ax_s.set(xlim=(-limite, limite), ylim=(-limite, limite), xlabel="y estimado", ylabel="y real",
             title=f"scatter · n = {n}" + (f" (mostrando {len(x)})" if len(x) < n else ""))
    ax_s.set_aspect("equal")
    ax_s.legend(loc="upper left", fontsize=8)

    if metricas_ is not None:
        texto = f"R² = {metricas_['R2']:.4f}   R²₀ = {metricas_['R2_zero']:.4f}"
        if "rank_IC" in metricas_:
            texto += f"   rank IC = {metricas_['rank_IC']:.3f}"
        fig.suptitle(texto, y=1.02, fontsize=10)
    fig.tight_layout()
    return fig


def avaliar_previsao(y_real, y_previsto, nome: str, datas=None, conjunto: str = "teste",
                     y_media_treino: float | None = None, tickers=None, ticker: str | None = None,
                     plotar: bool = True, mostrar: bool = True,
                     salvar_em: str | Path | None = None, marco: tuple | None = None) -> pd.Series:
    """Gráficos e métricas de UM modelo em UM conjunto. Devolve a linha de métricas.

    y_real, y_previsto : mesma escala (prêmio de risco), um valor por observação
    nome, conjunto     : só rótulos (título, nome da linha devolvida)
    datas              : data de cada observação (série temporal e rank IC)
    y_media_treino     : média do alvo no treino (habilita R2_media_treino)
    ticker/tickers     : opcional, série temporal de um único ativo
    plotar=False       : só as métricas (usado em laços longos)
    salvar_em          : caminho de um PNG para guardar a figura
    marco              : (data, rótulo) de uma linha vertical na série temporal
    """
    linha = calcular_metricas(y_real, y_previsto, datas, y_media_treino)
    linha.name = nome
    if plotar:
        fig = plotar_previsao(y_real, y_previsto, nome, datas, conjunto, tickers, ticker, linha, marco)
        if salvar_em is not None:
            Path(salvar_em).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(salvar_em, dpi=130, bbox_inches="tight")
        if mostrar:
            plt.show()
        plt.close(fig)
    return linha
