import torch
import torch.nn as nn


class DecisionTree(nn.Module):

    #árvore de decisão "soft" (diferenciável), treinável por gradiente
    #cada nó interno decide com sigmoid(w·x + b) = probabilidade de ir para a esquerda
    #a saída é a média dos valores das folhas, ponderada pela probabilidade de chegar em cada folha

    def __init__(self, input_dim: int, depth=4):

        super().__init__()

        self.depth = depth
        n_inner = 2 ** depth - 1   #nós internos
        n_leaves = 2 ** depth      #folhas

        #todos os nós internos calculados de uma vez numa única camada linear
        self.gates = nn.Linear(input_dim, n_inner)

        #valor previsto em cada folha (retorno)
        self.leaves = nn.Parameter(torch.zeros(n_leaves))

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        p = torch.sigmoid(self.gates(x))           #(B, n_inner)
        mu = torch.ones(x.shape[0], 1, device=x.device)  #prob. de estar na raiz = 1

        #desce nível a nível: cada nó divide sua probabilidade entre filho esquerdo (p) e direito (1-p)
        #nós do nível l ficam nos índices [2^l - 1, 2^(l+1) - 1)

        for l in range(self.depth):
            p_l = p[:, 2 ** l - 1: 2 ** (l + 1) - 1]        #(B, 2^l)
            mu = torch.stack([mu * p_l, mu * (1 - p_l)], dim=2)  #(B, 2^l, 2)
            mu = mu.reshape(x.shape[0], -1)                 #(B, 2^(l+1))

        return mu @ self.leaves   #(B,)
