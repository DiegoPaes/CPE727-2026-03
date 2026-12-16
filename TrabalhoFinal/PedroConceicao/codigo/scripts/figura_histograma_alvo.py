"""Histograma do retorno em excesso (alvo) em todo o período, mensal e diário, com teste de normalidade.

Rodar, na pasta Dissertação:  python -X utf8 scripts/figura_histograma_alvo.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAIZ), str(RAIZ / "src")]
from data.features import FEATURES, carregar_painel_completo  # noqa: E402
from models.baseline_models.linear_regression import ALVO  # noqa: E402
from tese.dados.split import preparar_dados_modelo  # noqa: E402
from models.modelos_interessantes.lstm import janelas_diarias  # noqa: E402

SAIDA = RAIZ / "apresentacoes/selecao_universo_liquidez2_beamer/img/histograma_alvo.png"

p = carregar_painel_completo()
mensal = preparar_dados_modelo(p, FEATURES)[ALVO].to_numpy()   # só ativos elegíveis
_, info = janelas_diarias(20, ALVO)
diario = info["alvo"].to_numpy()

fig, eixos = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, y, nome, lim in ((eixos[0], mensal, "Mensal", (-0.6, 0.6)), (eixos[1], diario, "Diário", (-0.15, 0.15))):
    jb, pjb = stats.jarque_bera(y)
    ax.hist(y, bins=np.linspace(*lim, 81), density=True, color="#1f4e79", alpha=0.85, label="dados")
    x = np.linspace(*lim, 400)
    ax.plot(x, stats.norm.pdf(x, y.mean(), y.std()), color="#d95f02", lw=2, label="normal (mesma média e desvio)")
    ax.set_title(f"{nome}: n = {len(y):,}".replace(",", "."))
    ax.set_xlabel("retorno em excesso (retorno simples $-$ CDI)")
    ax.set_xlim(*lim)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%".replace(".", ",")))
    print(nome, len(y), y.mean(), y.std(), stats.skew(y), stats.kurtosis(y, fisher=False), jb, pjb,
          y.min(), y.max(), (np.abs(y) > lim[1]).mean(), stats.normaltest(y)[0], stats.shapiro(y[:5000]).pvalue)
    print("  pontos do JB p:", pjb)
eixos[0].set_ylabel("densidade"); eixos[0].legend(loc="upper left", fontsize=8)
for ax in eixos: ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(SAIDA, dpi=180); print(SAIDA)
