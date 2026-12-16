"""Parte comum do MLP e do SVR em PyTorch: padronização e interface fit/predict.

X e y são padronizados com média e desvio SÓ dos dados passados ao fit, e a
previsão volta para a escala original do retorno.
"""

import numpy as np
import torch


class RegressorTorch:
    semente = 42

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.x_media, self.x_desvio = X.mean(axis=0), X.std(axis=0)
        self.x_desvio[self.x_desvio == 0] = 1
        self.y_media, self.y_desvio = y.mean(), y.std()
        Xp = self._padronizar(X)
        yp = torch.from_numpy(((y - self.y_media) / self.y_desvio).astype(np.float32))

        threads = torch.get_num_threads()
        torch.set_num_threads(1)          # redes pequenas: uma thread é mais rápida
        try:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.semente)
                self.modelo = self._treinar(Xp, yp).eval()
        finally:
            torch.set_num_threads(threads)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.modelo(self._padronizar(X)).numpy() * self.y_desvio + self.y_media

    def _padronizar(self, X):
        return torch.from_numpy(((X - self.x_media) / self.x_desvio).astype(np.float32))

    def _treinar(self, X: torch.Tensor, y: torch.Tensor) -> torch.nn.Module:
        raise NotImplementedError
