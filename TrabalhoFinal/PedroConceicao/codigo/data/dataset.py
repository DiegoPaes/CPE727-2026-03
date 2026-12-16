import numpy as np
import torch
from torch.utils.data import Dataset


class ReturnDataset(Dataset):
    """
    Dataset map-style para regressão de retorno do próximo dia.

    Parâmetros
    ----------
    X : np.ndarray, shape (T, F)
        Matriz de features já pronta.
    y : np.ndarray, shape (T,)
        Retornos do próximo dia, alinhados em t+1.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        if len(X) != len(y):
            raise ValueError(f"X tem {len(X)} amostras, y tem {len(y)}")
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]