"""MLP em PyTorch.

  MLP          : a rede (camadas ocultas com ReLU e saída linear)
  RegressorMLP : treino com SGD, com fit/predict

O treino segue as mesmas regras do MLPRegressor do scikit-learn, usado antes:
lotes de 200, momentum de Nesterov, L2 `alpha`, as três regras de taxa de
aprendizado e parada quando a perda de TREINO deixa de cair.
"""

import math

import torch
import torch.nn as nn

from models.baseline_models.base import RegressorTorch


class MLP(nn.Module):

    def __init__(self, input_dim: int, hidden=(64, 32), dropout=0):
        super().__init__()

        layers = []
        prev = input_dim
        for h in hidden:                       # as camadas entram na lista em ordem
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        # saída linear: o retorno previsto pode ser negativo
        layers.append(nn.Linear(prev, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


class RegressorMLP(RegressorTorch):

    def __init__(self, camadas, alpha=1e-4, learning_rate_init=1e-3, learning_rate="constant",
                 momentum=0.9, max_iter=2000, semente=42):
        self.camadas = camadas
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init
        self.learning_rate = learning_rate        # "constant", "invscaling" ou "adaptive"
        self.momentum = momentum
        self.max_iter = max_iter                  # número máximo de épocas
        self.semente = semente

    def _treinar(self, X, y):
        modelo = MLP(X.shape[1], hidden=self.camadas)
        for camada in modelo.modules():           # inicialização de Glorot
            if isinstance(camada, nn.Linear):
                limite = math.sqrt(6 / (camada.in_features + camada.out_features))
                nn.init.uniform_(camada.weight, -limite, limite)
                nn.init.uniform_(camada.bias, -limite, limite)

        lote = min(200, len(y))
        pesos = [p for p in modelo.parameters() if p.ndim > 1]
        vieses = [p for p in modelo.parameters() if p.ndim == 1]
        otimizador = torch.optim.SGD(
            [{"params": pesos, "weight_decay": self.alpha / lote},      # L2 só nos pesos
             {"params": vieses}],
            lr=self.learning_rate_init, momentum=self.momentum, nesterov=self.momentum > 0)

        taxa, melhor, sem_melhora, vistos = self.learning_rate_init, math.inf, 0, 0
        for _ in range(self.max_iter):
            soma = 0.0
            for indices in torch.randperm(len(y)).split(lote):
                otimizador.zero_grad()
                perda = 0.5 * nn.functional.mse_loss(modelo(X[indices]), y[indices])
                perda.backward()
                otimizador.step()
                soma += perda.item() * len(indices)
            vistos += len(y)

            with torch.no_grad():
                penalidade = 0.5 * self.alpha * sum(float((p ** 2).sum()) for p in pesos) / lote
            perda_epoca = soma / len(y) + penalidade
            if not math.isfinite(perda_epoca):    # o SGD divergiu
                break

            sem_melhora = sem_melhora + 1 if perda_epoca > melhor - 1e-4 else 0
            melhor = min(melhor, perda_epoca)

            if self.learning_rate == "invscaling":
                taxa = self.learning_rate_init / (vistos + 1) ** 0.5
            if sem_melhora > 10:
                if self.learning_rate != "adaptive" or taxa <= 1e-6:
                    break
                taxa, sem_melhora = taxa / 5, 0
            for grupo in otimizador.param_groups:
                grupo["lr"] = taxa
        return modelo
