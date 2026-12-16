"""Testes da carteira simulada com dados sintéticos (não precisam da pasta data/)."""

import pandas as pd
import pytest

from training.carteira import CAPITAL, patrimonio, simular


def _exemplo():
    datas = pd.to_datetime(["2026-01-01", "2026-02-01"])
    previsoes = pd.DataFrame({"data": datas.repeat(10), "ticker": list("ABCDEFGHIJ") * 2,
                              "previsto": list(range(10)) * 2, "real": [0.0] * 9 + [0.10] + [0.0] * 9 + [-0.10]})
    cal = pd.DataFrame({"fim": datas + pd.offsets.MonthBegin(1), "cdi": [0.01, 0.01]}, index=datas)
    return previsoes, cal


def test_escolhe_as_de_maior_previsao_e_soma_o_cdi():
    sim = simular(*_exemplo())
    assert sim["n"].tolist() == [1, 1]
    assert sim["realizado"].tolist() == pytest.approx([0.11, -0.09])
    assert sim["estimado"].tolist() == pytest.approx([9.01, 9.01])
    assert sim["giro"].tolist() == [1, 0]                # a mesma ação: não há troca


def test_patrimonio_compoe_os_retornos():
    v = patrimonio(simular(*_exemplo()), "realizado")
    assert v.iloc[0] == CAPITAL and v.iloc[-1] == pytest.approx(CAPITAL * 1.11 * 0.91)
