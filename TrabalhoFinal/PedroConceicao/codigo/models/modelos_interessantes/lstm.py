"""LSTM e BiLSTM para prever o retorno do período seguinte.

O arquivo tem duas partes:
  1. os modelos (LSTMRegressor e BiLSTMRegressor);
  2. a preparação das sequências, o treino e a avaliação.

Entrada dos modelos: (batch, seq_len, n_features)
    seq_len    : quantos períodos passados o modelo enxerga
    n_features : variáveis em cada período
Saída: (batch,) com um retorno previsto por sequência.

Cada amostra é uma janela de seq_len períodos CONSECUTIVOS de um único ativo,
terminando em t. O alvo é o retorno de t+1. Janelas com algum período sem
dado são descartadas. Os cortes treino/validação/teste (80/10/10) são os
mesmos meses dos modelos baseline, no mensal e no diário.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.dataset import ReturnDataset
from data.features import FEATURES, carregar_painel_completo, features_diarias
from models.baseline_models.linear_regression import metricas, montar_dados
from tese import config
from tese.dados.carregar import carregar_cdi, carregar_painel, carregar_precos
from tese.dados.split import cortes_temporais
from training.torch_trainer import train


# ======================================================================
# 1. Modelos
# ======================================================================

class LSTMRegressor(nn.Module):
    """Lê a sequência do passado para o presente e prevê a partir do último estado."""

    bidirecional = False

    def __init__(self, input_dim: int, hidden_dim: int = 32, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,                  # entrada no formato (batch, seq_len, features)
            bidirectional=self.bidirecional,
            # no nn.LSTM o dropout só atua ENTRE camadas; com 1 camada não há onde aplicar
            dropout=dropout if num_layers > 1 else 0.0,
        )

        saida_lstm = hidden_dim * (2 if self.bidirecional else 1)
        self.dropout = nn.Dropout(dropout)
        # saída linear, sem ativação: o retorno pode ser negativo ou positivo
        self.saida = nn.Linear(saida_lstm, 1)

    def resumo(self, h_n: torch.Tensor) -> torch.Tensor:
        """h_n: (num_layers * direções, batch, hidden). Pega o estado da última camada."""
        return h_n[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)             # h_n = estado oculto final; o estado da célula não é usado
        return self.saida(self.dropout(self.resumo(h_n))).squeeze(-1)


class BiLSTMRegressor(LSTMRegressor):
    """Lê a mesma janela nos dois sentidos e junta os dois estados finais.

    Não usa informação do futuro: a janela termina em t, e o sentido inverso
    só percorre, de trás para frente, esses mesmos períodos já conhecidos.
    """

    bidirecional = True

    def resumo(self, h_n: torch.Tensor) -> torch.Tensor:
        # h_n[-2]: sentido normal, depois de ler até t
        # h_n[-1]: sentido inverso, depois de ler até o início da janela
        return torch.cat([h_n[-2], h_n[-1]], dim=1)


# ======================================================================
# 2. Sequências, treino e avaliação
# ======================================================================

# "premio_risco_futuro" = retorno de t+1 menos CDI; "retorno_bruto_futuro" = sem descontar
ALVOS = ("premio_risco_futuro", "retorno_bruto_futuro")


def mascaras_temporais(info: pd.DataFrame) -> dict:
    """Máscaras de treino/validação/teste (80/10/10, os mesmos meses dos baselines) pelo mês `mes`."""
    fim_treino, fim_validacao = cortes_temporais(montar_dados())
    return {
        "treino": (info["mes"] <= fim_treino).to_numpy(),
        "validacao": ((info["mes"] > fim_treino) & (info["mes"] <= fim_validacao)).to_numpy(),
        "teste": (info["mes"] > fim_validacao).to_numpy(),
    }


def _montar(X: np.ndarray, info: pd.DataFrame, features: list) -> SimpleNamespace:
    """Divide por mês, padroniza com estatísticas só do treino e imprime o resumo.

    info: uma linha por sequência, com ticker, data (período t), mes (de t) e alvo.
    """
    mascaras = mascaras_temporais(info)

    # média e desvio por variável, juntando todos os passos das sequências de treino
    x_media = X[mascaras["treino"]].mean(axis=(0, 1))
    x_desvio = X[mascaras["treino"]].std(axis=(0, 1))
    x_desvio[x_desvio == 0] = 1
    y = info["alvo"].to_numpy()
    y_media, y_desvio = y[mascaras["treino"]].mean(), y[mascaras["treino"]].std()

    d = SimpleNamespace(features=features, y_media=y_media, y_desvio=y_desvio,
                        partes={}, y={}, Xp={}, yp={})
    for nome, m in mascaras.items():
        d.partes[nome] = info[m]
        d.y[nome] = y[m]
        d.Xp[nome] = ((X[m] - x_media) / x_desvio).astype(np.float32)
        d.yp[nome] = ((y[m] - y_media) / y_desvio).astype(np.float32)
        print(f"{nome:10s} t de {info[m]['data'].min()} a {info[m]['data'].max()} | {m.sum()} sequências")
    return d


montar_sequencias = _montar     # nome público: padroniza e divide (X, info) em treino/validação/teste


def preparar_mensal(seq_len: int = 6, alvo: str = "premio_risco_futuro",
                    features: list = FEATURES) -> SimpleNamespace:
    """Sequências de seq_len meses com as features mensais (as 16 por padrão).

    O ativo precisa ser elegível no mês t; os meses anteriores da janela só
    precisam ter as features.
    """
    assert alvo in ALVOS
    painel = carregar_painel_completo()
    linhas = montar_dados()                      # mesmas linhas (ativo, t) dos baselines

    X, info = [], []
    for ticker, grupo in linhas.groupby("ticker"):
        historico = painel[painel["ticker"] == ticker].set_index("year_month")[features]
        meses = pd.period_range(historico.index.min(), historico.index.max(), freq="M")
        matriz = historico.reindex(meses).to_numpy(dtype=float)   # mês ausente vira NaN
        for mes, valor in zip(grupo["year_month"], grupo[alvo]):
            fim = meses.get_loc(mes) + 1
            if fim < seq_len or np.isnan(valor):
                continue
            janela = matriz[fim - seq_len:fim]
            if np.isnan(janela).any():
                continue
            X.append(janela)
            info.append((ticker, mes, mes, valor))

    print(f"{len(linhas) - len(info)} das {len(linhas)} linhas dos baselines sem janela completa")
    info = pd.DataFrame(info, columns=["ticker", "data", "mes", "alvo"])
    return _montar(np.stack(X), info, features)


def preparar_diario(seq_len: int = 20, alvo: str = "premio_risco_futuro") -> SimpleNamespace:
    """Sequências de seq_len pregões padronizadas e divididas em treino/validação/teste."""
    X, info = janelas_diarias(seq_len, alvo)
    return _montar(X, info, FEATURES)


def janelas_diarias(seq_len: int = 20, alvo: str = "premio_risco_futuro") -> tuple:
    """Janelas de seq_len pregões com as mesmas 16 features do mensal, calculadas
    a cada dia em janelas móveis (ver data/features.py). Devolve (X, info), sem padronizar.

    O ativo precisa ter sido elegível no mês ANTERIOR ao de t: a elegibilidade
    de um mês só é conhecida quando ele termina.
    """
    assert alvo in ALVOS
    precos = carregar_precos()
    precos = precos[(precos["close"] > 0)
                    & precos["date"].between(config.INICIO_AMOSTRA, config.FIM_AMOSTRA)]

    # uma linha por pregão, uma coluna por ativo; dia sem preço fica NaN
    fechamento = precos.pivot(index="date", columns="ticker", values="close").sort_index()
    retorno = fechamento / fechamento.shift(1) - 1
    # NaN descarta a amostra que teria o dia errado como alvo
    for ticker, inicio, fim in config.RETORNOS_INVALIDOS:
        retorno.loc[inicio:fim, ticker] = np.nan
    cdi = carregar_cdi().set_index("date")["cdi_daily"].reindex(fechamento.index)
    tabelas = features_diarias()

    painel = carregar_painel(com_setores=False)
    elegiveis = painel[painel["elegivel"].astype(bool)]
    meses_elegiveis = {t: set(g["year_month"] + 1) for t, g in elegiveis.groupby("ticker")}

    datas = fechamento.index
    meses = datas.to_period("M")
    X, info = [], []
    for ticker, permitidos in meses_elegiveis.items():
        matriz = np.column_stack([tabelas[f][ticker].reindex(fechamento.index) for f in FEATURES])
        matriz = matriz.astype(np.float32)
        # alvo na linha t = retorno do pregão seguinte
        futuro = retorno[ticker].shift(-1)
        if alvo == "premio_risco_futuro":
            futuro = futuro - cdi.shift(-1)
        futuro = futuro.to_numpy()

        janelas = np.lib.stride_tricks.sliding_window_view(matriz, seq_len, axis=0)
        janelas = janelas.transpose(0, 2, 1)          # (n_janelas, seq_len, n_features)
        fins = np.arange(seq_len - 1, len(datas))     # posição de t em cada janela
        usar = (meses[fins].isin(list(permitidos))
                & ~np.isnan(janelas).any(axis=(1, 2))
                & ~np.isnan(futuro[fins]))
        X.append(janelas[usar])
        info.append(pd.DataFrame({"ticker": ticker, "data": datas[fins[usar]].date,
                                  "mes": meses[fins[usar]], "alvo": futuro[fins[usar]]}))

    return np.concatenate(X), pd.concat(info, ignore_index=True)


def janelas_semanais(seq_len: int = 12, alvo: str = "premio_risco_futuro") -> tuple:
    """Janelas de seq_len semanas (sexta a sexta). Devolve (X, info), sem padronizar.

    As features são as diárias (janelas móveis) lidas no último pregão de cada semana. O alvo é o
    retorno composto da semana seguinte, menos o CDI composto dela. Elegibilidade: a do mês anterior
    ao do último pregão da semana t. Semanas com algum pregão sem retorno do ativo não viram alvo, e
    a semana final, se incompleta, é descartada.
    """
    assert alvo in ALVOS
    precos = carregar_precos()
    precos = precos[(precos["close"] > 0)
                    & precos["date"].between(config.INICIO_AMOSTRA, config.FIM_AMOSTRA)]
    fechamento = precos.pivot(index="date", columns="ticker", values="close").sort_index()
    retorno = fechamento / fechamento.shift(1) - 1
    for ticker, inicio, fim in config.RETORNOS_INVALIDOS:
        retorno.loc[inicio:fim, ticker] = np.nan
    datas = fechamento.index
    semana = datas.to_period("W-FRI")
    ultimos = pd.DatetimeIndex(pd.Series(datas, index=datas).groupby(semana).max())   # datas t

    completos = retorno.notna().groupby(semana).sum().eq(retorno.groupby(semana).size(), axis=0)
    retorno_semana = np.expm1(np.log1p(retorno).groupby(semana).sum()).where(completos)
    cdi = carregar_cdi().set_index("date")["cdi_daily"].reindex(datas)
    cdi_semana = (1 + cdi).groupby(semana).prod() - 1
    terminou = retorno_semana.index.end_time.normalize() <= pd.Timestamp(config.FIM_AMOSTRA) + pd.Timedelta(days=2)
    retorno_semana = retorno_semana.where(pd.Series(terminou, index=retorno_semana.index), axis=0)

    tabelas = features_diarias()
    painel = carregar_painel(com_setores=False)
    elegiveis = painel[painel["elegivel"].astype(bool)]
    meses_elegiveis = {t: set(g["year_month"] + 1) for t, g in elegiveis.groupby("ticker")}

    meses = ultimos.to_period("M")
    X, info = [], []
    for ticker, permitidos in meses_elegiveis.items():
        matriz = np.column_stack([tabelas[f][ticker].reindex(ultimos) for f in FEATURES]).astype(np.float32)
        futuro = retorno_semana[ticker].shift(-1)
        if alvo == "premio_risco_futuro":
            futuro = futuro - cdi_semana.shift(-1)
        futuro = futuro.to_numpy()

        janelas = np.lib.stride_tricks.sliding_window_view(matriz, seq_len, axis=0).transpose(0, 2, 1)
        fins = np.arange(seq_len - 1, len(ultimos))
        usar = (meses[fins].isin(list(permitidos))
                & ~np.isnan(janelas).any(axis=(1, 2))
                & ~np.isnan(futuro[fins]))
        X.append(janelas[usar])
        info.append(pd.DataFrame({"ticker": ticker, "data": ultimos[fins[usar]].date,
                                  "mes": meses[fins[usar]], "alvo": futuro[fins[usar]]}))

    return np.concatenate(X), pd.concat(info, ignore_index=True)


def tabular_do_ultimo_passo(X: np.ndarray, info: pd.DataFrame, features: list = FEATURES,
                            alvo: str = "premio_risco_futuro") -> dict:
    """Versão tabular das MESMAS amostras: só o último período de cada janela.

    Devolve {conjunto: DataFrame} com as features (valores originais), ticker, data, mes e o alvo,
    para os modelos que não leem sequência (linear, MLP, SVR, árvore, floresta) usarem
    exatamente as observações da LSTM.
    """
    base = pd.concat([pd.DataFrame(X[:, -1, :], columns=features), info.drop(columns="alvo")], axis=1)
    base[alvo] = info["alvo"].to_numpy()
    return {nome: base[m].reset_index(drop=True) for nome, m in mascaras_temporais(info).items()}


def treinar(d: SimpleNamespace, criar_modelo, batch_size: int = 256, epocas: int = 100,
            paciencia: int = 10, lr: float = 1e-3, semente: int = 42):
    """Treina com early stopping na validação; o teste não participa.

    Devolve (modelo, historico, previsoes na escala original).
    """
    torch.manual_seed(semente)
    treino = DataLoader(ReturnDataset(d.Xp["treino"], d.yp["treino"]), batch_size=batch_size, shuffle=True)
    validacao = DataLoader(ReturnDataset(d.Xp["validacao"], d.yp["validacao"]), batch_size=4096)

    modelo, historico = train(criar_modelo(), treino, validacao, epochs=epocas,
                              patience=paciencia, lr=lr, verbose=False)
    modelo.eval()
    with torch.no_grad():
        previsoes = {}
        for nome, X in d.Xp.items():
            partes = [modelo(lote) for lote in torch.from_numpy(X).split(4096)]
            previsoes[nome] = torch.cat(partes).numpy() * d.y_desvio + d.y_media
    return modelo, historico, previsoes


def avaliar(d: SimpleNamespace, previsoes: dict) -> pd.DataFrame:
    """Métricas por conjunto. rank_IC = Spearman entre ativos em cada data, depois a média."""
    linhas = {}
    for nome, previsto in previsoes.items():
        parte = d.partes[nome].assign(previsto=previsto)
        ic = [g["previsto"].corr(g["alvo"], method="spearman")
              for _, g in parte.groupby("data") if len(g) > 2]
        linhas[nome] = {**metricas(d.y[nome], previsto), "rank_IC": np.nanmean(ic)}
    return pd.DataFrame.from_dict(linhas, orient="index").round(5)
