"""Implementação modular de MLP simples (Baseline) em PyTorch puro para séries temporais."""

from __future__ import annotations

import torch
import torch.nn as nn

from ai.models.base import BaseTimeSeriesForecaster


class MLPBaselineForecaster(BaseTimeSeriesForecaster):
    """
    Baseline Multilayer Perceptron (MLP) para predição de séries temporais multivariadas.

    Achata a janela histórica `(batch_size, lookback, input_size)` em um vetor
    `(batch_size, lookback * input_size)` e projeta através de camadas densas com ReLU
    para `(batch_size, horizon, output_size)`.
    """

    def __init__(
        self,
        input_size: int,
        lookback: int = 48,
        hidden_size: int = 64,
        num_layers: int = 2,
        horizon: int = 1,
        output_size: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            horizon=horizon,
            output_size=output_size,
            dropout=dropout,
            bidirectional=False,
        )
        if int(lookback) < 1:
            raise ValueError(f"lookback deve ser >= 1, recebido: {lookback}.")
        if self.num_layers < 1:
            raise ValueError(f"num_layers deve ser >= 1, recebido: {self.num_layers}.")

        self.lookback = int(lookback)
        flat_dim = self.lookback * self.input_size

        layers: list[nn.Module] = []
        in_dim = flat_dim
        for _ in range(self.num_layers):
            layers.append(nn.Linear(in_dim, self.hidden_size))
            layers.append(nn.ReLU())
            if self.dropout > 0.0:
                layers.append(nn.Dropout(self.dropout))
            in_dim = self.hidden_size

        layers.append(nn.Linear(in_dim, self.horizon * self.output_size))
        self.net = nn.Sequential(*layers)

        self._init_linear_weights()

    def _init_linear_weights(self) -> None:
        for idx, module in enumerate(self.net):
            if isinstance(module, nn.Linear):
                if idx == len(self.net) - 1:
                    nn.init.xavier_uniform_(module.weight)
                else:
                    nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) != self.lookback:
            raise ValueError(
                f"MLPBaselineForecaster esperava lookback={self.lookback}, "
                f"mas recebeu tensor com comprimento temporal {x.size(1)}."
            )
        flat = x.reshape(x.size(0), -1)
        out = self.net(flat)
        return out.view(-1, self.horizon, self.output_size)
