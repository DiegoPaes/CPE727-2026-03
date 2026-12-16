import torch
import torch.nn as nn

from models.baseline_models.decision_tree import DecisionTree


class RandomForest(nn.Module):

    #floresta de árvores soft: cada árvore vê só um subconjunto aleatório das features
    #(feature bagging) e começa com pesos diferentes; a previsão é a média das árvores

    def __init__(self, input_dim: int, n_trees=10, depth=4, max_features=0.5):

        super().__init__()

        k = max(1, int(input_dim * max_features))

        self.trees = nn.ModuleList()

        for i in range(n_trees):
            self.trees.append(DecisionTree(k, depth))
            #índices das features sorteadas para a árvore i (buffer: fixo, salvo no state_dict)
            self.register_buffer(f"idx_{i}", torch.randperm(input_dim)[:k])

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        preds = [tree(x[:, getattr(self, f"idx_{i}")]) for i, tree in enumerate(self.trees)]

        return torch.stack(preds, dim=0).mean(dim=0)
