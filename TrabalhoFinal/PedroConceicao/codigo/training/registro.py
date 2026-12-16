"""Registro simples dos experimentos em resultados/experimentos.csv.

Cada chamada acrescenta UMA linha: quando rodou, qual código, qual modelo,
quais hiperparâmetros e as métricas de validação e teste.
"""

import json
import subprocess
from datetime import datetime

import pandas as pd

from tese import config

ARQUIVO = config.PASTA_RESULTADOS / "experimentos.csv"
METRICAS = ["R2", "R2_zero", "RMSE", "rank_IC"]


def versao_do_codigo() -> str:
    """Commit atual; '+alterado' avisa que havia mudanças sem commit."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=config.RAIZ, capture_output=True,
                              text=True, check=True).stdout.strip()
    try:
        return git("rev-parse", "--short", "HEAD") + ("+alterado" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "desconhecida"


def registrar(modelo: str, d, tabela: pd.DataFrame, alvo: str, horizonte: str = "mensal",
              parametros: dict | None = None, semente: int | None = None) -> None:
    """Acrescenta o resultado de um treino ao CSV.

    d      : dados usados (precisa de d.partes com treino/validacao/teste)
    tabela : saída de avaliar(), com uma linha por conjunto
    """
    mes = "year_month" if "year_month" in d.partes["treino"] else "mes"
    linha = {
        "quando": datetime.now().isoformat(sep=" ", timespec="seconds"),
        "codigo": versao_do_codigo(),
        "modelo": modelo,
        "horizonte": horizonte,
        "alvo": alvo,
        "semente": semente,
        "parametros": json.dumps(parametros or {}, ensure_ascii=False),
    }
    # períodos pelo mês de t (o retorno previsto é o do período seguinte)
    for conjunto, parte in d.partes.items():
        linha[f"{conjunto}_t"] = f"{parte[mes].min()} a {parte[mes].max()}"
        linha[f"{conjunto}_n"] = len(parte)
    for conjunto in ["validacao", "teste"]:
        for metrica in METRICAS:
            linha[f"{conjunto}_{metrica}"] = tabela.loc[conjunto, metrica]

    nova = pd.DataFrame([linha])
    if ARQUIVO.exists():
        nova = pd.concat([pd.read_csv(ARQUIVO), nova], ignore_index=True)
    ARQUIVO.parent.mkdir(exist_ok=True)
    nova.to_csv(ARQUIVO, index=False)
    print(f"registrado: {modelo} ({horizonte}) em {ARQUIVO.name}, linha {len(nova)}")
