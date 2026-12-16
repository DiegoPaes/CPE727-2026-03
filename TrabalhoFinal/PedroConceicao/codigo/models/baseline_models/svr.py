"""SVR em PyTorch.

  SVR                    : o kernel RBF é APROXIMADO por Random Fourier Features
  EpsilonInsensitiveLoss : a perda do SVR
  RegressorSVR           : treino com fit/predict

Não é o SVR exato (o do scikit-learn resolve o problema dual por otimização
quadrática): aqui o mesmo objetivo, na forma aproximada, é minimizado por Adam.
"""

import math

import torch
import torch.nn as nn

from models.baseline_models.base import RegressorTorch


class SVR(nn.Module):

    def __init__(self, input_dim: int, kernel="rbf", n_features=256, gamma=0.1):

        super().__init__()

        #kernel RBF aproximado por Random Fourier Features:
        #z(x) = sqrt(2/D) * cos(xW + b), com W ~ N(0, 2*gamma) e b ~ U(0, 2pi)
        #assim <z(x), z(x')> ≈ exp(-gamma * ||x - x'||^2) e o SVR vira um modelo linear em z(x)

        #W e b são buffers: fixos, não são treinados (não entram no optimizer)

        self.kernel = kernel

        if kernel == "rbf":
            self.register_buffer("W", torch.randn(input_dim, n_features) * (2 * gamma) ** 0.5)
            self.register_buffer("b", torch.rand(n_features) * 2 * torch.pi)
            prev = n_features
        else:
            prev = input_dim

        #parte treinável: f(x) = <w, z(x)> + b
        #o termo ||w||^2 do SVR vem do weight_decay do otimizador

        self.linear = nn.Linear(prev, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        if self.kernel == "rbf":
            x = (2.0 / self.W.shape[1]) ** 0.5 * torch.cos(x @ self.W + self.b)

        return self.linear(x).squeeze(-1)


class EpsilonInsensitiveLoss(nn.Module):

    #perda do SVR: erros menores que epsilon não são penalizados
    #L = mean(max(0, |y - f(x)| - epsilon))
    #epsilon pequeno pois retornos diários são da ordem de 0.01

    def __init__(self, epsilon=0.001):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.clamp(torch.abs(target - pred) - self.epsilon, min=0).mean()


class RegressorSVR(RegressorTorch):
    """Minimiza  perda epsilon média + ||w||^2 / (2 C n), que é o objetivo do SVR
    (||w||^2 / 2 + C * soma das perdas) dividido por C n."""

    def __init__(self, C=1.0, epsilon=0.1, gamma=0.1, n_features=256, epocas=500, semente=42):
        self.C = C
        self.epsilon = epsilon
        self.gamma = gamma
        self.n_features = n_features      # quantas features de Fourier aproximam o kernel
        self.epocas = epocas              # máximo; para antes se a perda parar de cair
        self.semente = semente

    def _treinar(self, X, y):
        modelo = SVR(X.shape[1], n_features=self.n_features, gamma=self.gamma)
        perda_epsilon = EpsilonInsensitiveLoss(self.epsilon)
        otimizador = torch.optim.Adam(modelo.parameters(), lr=0.01)
        melhor, sem_melhora = math.inf, 0
        for _ in range(self.epocas):
            soma = 0.0
            for indices in torch.randperm(len(y)).split(200):
                otimizador.zero_grad()
                perda = (perda_epsilon(modelo(X[indices]), y[indices])
                         + (modelo.linear.weight ** 2).sum() / (2 * self.C * len(y)))
                perda.backward()
                otimizador.step()
                soma += perda.item() * len(indices)
            perda_epoca = soma / len(y)
            sem_melhora = sem_melhora + 1 if perda_epoca > melhor - 1e-4 else 0
            melhor = min(melhor, perda_epoca)
            if sem_melhora > 10:
                break
        return modelo
