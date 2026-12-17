"""Implementação modular das arquiteturas GRU (Padrão sem regularização e com Regularização) em PyTorch puro."""

from __future__ import annotations

import torch
import torch.nn as nn

from ai.models.base import BaseTimeSeriesForecaster


class StandardGRUForecaster(BaseTimeSeriesForecaster):
    """
    Rede GRU padrão sem regularização explícita para predição de séries temporais multivariadas.

    Características:
    1. `nn.GRU` com `dropout=0.0`
    2. Sem `input_dropout`, sem `LayerNorm` e sem `Dropout` na cabeça de saída
    3. Projeção linear direta do último passo temporal para `(batch_size, horizon, output_size)`
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        horizon: int = 1,
        output_size: int = 1,
        dropout: float = 0.0,
        bidirectional: bool = False,
    ) -> None:
        # Força dropout=0.0 independentemente do argumento recebido
        super().__init__(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            horizon=horizon,
            output_size=output_size,
            dropout=0.0,
            bidirectional=bidirectional,
        )
        self.gru = nn.GRU(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=0.0,
            bidirectional=self.bidirectional,
        )

        feat_dim = self.hidden_size * self.num_directions
        self.head = nn.Linear(feat_dim, self.horizon * self.output_size)

        self._init_recurrent_weights(self.gru, is_lstm=False)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        last_step = out[:, -1, :]
        pred = self.head(last_step)
        return pred.view(-1, self.horizon, self.output_size)


class RegularizedGRUForecaster(BaseTimeSeriesForecaster):
    """
    Rede GRU com regularização explícita para predição de séries temporais multivariadas.

    Arquitetura:
    1. `nn.Dropout` na entrada (`input_dropout`)
    2. Camada recorrente `nn.GRU` multicamada com dropout recorrente
    3. `nn.LayerNorm` + `nn.Dropout` sobre o estado oculto final
    4. Cabeça MLP regularizada (`Linear -> LayerNorm -> GELU -> Dropout -> Linear`)
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        horizon: int = 1,
        output_size: int = 1,
        dropout: float = 0.25,
        bidirectional: bool = False,
        head_hidden_size: int | None = None,
        input_dropout: float | None = None,
    ) -> None:
        super().__init__(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            horizon=horizon,
            output_size=output_size,
            dropout=dropout,
            bidirectional=bidirectional,
        )
        in_drop = (
            float(input_dropout)
            if input_dropout is not None
            else (min(0.15, self.dropout * 0.5) if self.dropout > 0.0 else 0.0)
        )
        self.input_drop = nn.Dropout(in_drop)

        rnn_dropout = self.dropout if self.num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=rnn_dropout,
            bidirectional=self.bidirectional,
        )

        feat_dim = self.hidden_size * self.num_directions
        self.layer_norm = nn.LayerNorm(feat_dim)
        self.head_dropout = nn.Dropout(self.dropout)

        proj_dim = head_hidden_size if head_hidden_size is not None else max(32, feat_dim // 2)
        self.head = nn.Sequential(
            nn.Linear(feat_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(self.dropout * 0.5),
            nn.Linear(proj_dim, self.horizon * self.output_size),
        )

        self._init_recurrent_weights(self.gru, is_lstm=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_reg = self.input_drop(x)
        out, _ = self.gru(x_reg)
        last_step = out[:, -1, :]
        normed = self.head_dropout(self.layer_norm(last_step))
        pred = self.head(normed)
        return pred.view(-1, self.horizon, self.output_size)


# Alias mantido para compatibilidade retroativa
GRUForecaster = RegularizedGRUForecaster
