"""Implementação modular do modelo híbrido CNN1D + GRU em PyTorch puro."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai.models.base import BaseTimeSeriesForecaster


class CNN1DGRUForecaster(BaseTimeSeriesForecaster):
    """
    Arquitetura híbrida CNN1D Causal + GRU para séries temporais multivariadas.

    Extrai padrões locais de curto prazo com duas convoluções 1D causais
    (padding exclusivo à esquerda com replicação de borda e atalho residual 1x1)
    seguidas de um backbone recorrente GRU e cabeça de projeção densa.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        horizon: int = 1,
        output_size: int = 1,
        dropout: float = 0.2,
        bidirectional: bool = False,
        cnn_channels: int = 64,
        kernel_size: int = 5,
        head_hidden_size: int | None = None,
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
        if int(kernel_size) < 1:
            raise ValueError(f"kernel_size deve ser >= 1, recebido: {kernel_size}.")

        self.cnn_channels = int(cnn_channels)
        self.k1 = int(kernel_size)
        self.k2 = 3

        self.conv1 = nn.Conv1d(
            in_channels=self.input_size,
            out_channels=self.cnn_channels,
            kernel_size=self.k1,
            padding=0,
        )
        self.bn1 = nn.BatchNorm1d(self.cnn_channels)
        self.conv_drop = nn.Dropout(self.dropout * 0.5)
        self.conv2 = nn.Conv1d(
            in_channels=self.cnn_channels,
            out_channels=self.cnn_channels,
            kernel_size=self.k2,
            padding=0,
        )
        self.bn2 = nn.BatchNorm1d(self.cnn_channels)
        self.residual_proj = nn.Conv1d(
            in_channels=self.input_size,
            out_channels=self.cnn_channels,
            kernel_size=1,
        )

        rnn_dropout = self.dropout if self.num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=self.cnn_channels,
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
            nn.GELU(),
            nn.Dropout(self.dropout * 0.5),
            nn.Linear(proj_dim, self.horizon * self.output_size),
        )

        self._init_conv_weights()
        self._init_recurrent_weights(self.gru, is_lstm=False)

    def _init_conv_weights(self) -> None:
        for conv in (self.conv1, self.conv2, self.residual_proj):
            nn.init.kaiming_normal_(conv.weight, nonlinearity="relu")
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) < 2:
            raise ValueError(
                f"CNN1DGRUForecaster requer lookback >= 2 para BatchNorm1d, recebido {x.size(1)}."
            )
        # x: (B, L, C_in) -> (B, C_in, L)
        x_perm = x.transpose(1, 2)
        res = self.residual_proj(x_perm)

        # Padding causal à esquerda com replicação preserva L e evita zeros artificiais em t-1
        h1_in = F.pad(x_perm, (self.k1 - 1, 0), mode="replicate")
        h1 = F.gelu(self.bn1(self.conv1(h1_in)))
        h1 = self.conv_drop(h1)

        h2_in = F.pad(h1, (self.k2 - 1, 0), mode="replicate")
        h2 = self.bn2(self.conv2(h2_in))

        cnn_seq = F.gelu(h2 + res).transpose(1, 2)
        gru_out, _ = self.gru(cnn_seq)
        last_step = gru_out[:, -1, :]
        normed = self.head_dropout(self.layer_norm(last_step))
        pred = self.head(normed)
        return pred.view(-1, self.horizon, self.output_size)
