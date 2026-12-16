"""Regressões lineares regularizadas: Ridge, Lasso e Elastic Net.

X e y são padronizados com estatísticas do treino; a força da penalidade
(alpha) é escolhida pelo menor MSE de VALIDAÇÃO.
"""

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# candidatos de cada modelo: (descrição, estimador)
GRADES = {
    "OLS": lambda: [("", LinearRegression())],
    "Ridge": lambda: [(f"alpha={a:.3g}", Ridge(alpha=a)) for a in np.logspace(-3, 5, 81)],
    "Lasso": lambda: [(f"alpha={a:.3g}", Lasso(alpha=a, max_iter=50000))
                      for a in np.logspace(-5, 0, 101)],
    "Elastic Net": lambda: [(f"alpha={a:.3g} l1_ratio={r}",
                             ElasticNet(alpha=a, l1_ratio=r, max_iter=50000))
                            for a in np.logspace(-5, 0, 101) for r in (0.1, 0.5, 0.9)],
}


def montar(estimador):
    return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), estimador),
                                      transformer=StandardScaler())


def ajustar(nome, X_treino, y_treino, X_validacao, y_validacao):
    """Devolve (modelo escolhido, descrição com alpha e nº de coeficientes não nulos)."""
    melhor = None
    for descricao, estimador in GRADES[nome]():
        modelo = montar(estimador).fit(X_treino, y_treino)
        mse = float(np.mean((y_validacao - modelo.predict(X_validacao)) ** 2))
        if melhor is None or mse < melhor[0]:
            melhor = (mse, modelo, descricao)
    _, modelo, descricao = melhor
    nao_nulos = int(np.sum(np.abs(modelo.regressor_[-1].coef_) > 1e-12))
    return modelo, f"{descricao} | coeficientes não nulos: {nao_nulos}/{X_treino.shape[1]}"
