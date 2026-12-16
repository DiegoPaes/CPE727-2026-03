"""Loop de treino e avaliação genérico para modelos PyTorch (nn.Module).

Não conhece MLP/LSTM/GRU específicos — fala com a interface nn.Module.
"""

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr


def temporal_split(X, y, train_frac=0.7, val_frac=0.15):
    """Split cronológico: treino | validação | teste, nessa ordem."""
    n = len(y)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return (
        (X[:n_train], y[:n_train]),
        (X[n_train:n_train + n_val], y[n_train:n_train + n_val]),
        (X[n_train + n_val:], y[n_train + n_val:]),
    )


def evaluate(model: nn.Module, loader, criterion) -> tuple[float, float, float, float]:
    """Retorna (loss_medio, rmse, IC_spearman, hit_rate)."""

    #model.eval() — coloca o modelo em modo de avaliação. Isso desliga o Dropout e faz o BatchNorm usar estatísticas acumuladas em vez das do batch. 
    # Se você esquecer isso, o Dropout continua ativo na avaliação e seu RMSE fica artificialmente pior e ruidoso

    model.eval()
    preds, trues = [], []
    total_loss = 0.0


    #with torch.no_grad(): — desliga o rastreamento do grafo. 
    # Sem isso, cada predição acumula o grafo de computação na memória

    with torch.no_grad():
        for xb, yb in loader:
            p = model(xb)
            total_loss += criterion(p, yb).item() * len(yb)
            preds.append(p.detach().cpu().numpy())
            trues.append(yb.detach().cpu().numpy())

    preds = np.concatenate(preds)
    trues = np.concatenate(trues)

    rmse = float(np.sqrt(np.mean((trues - preds) ** 2)))
    ic = spearmanr(preds, trues).correlation
    if np.isnan(ic):
        ic = 0.0
    hit = float(np.mean(np.sign(preds) == np.sign(trues)))
    return total_loss / len(loader.dataset), rmse, ic, hit


def train(model: nn.Module, train_loader, val_loader, epochs=100, lr=1e-3,
          patience=10, weight_decay=1e-4, verbose=True, criterion=None):
    """Treina com Adam + early stopping por val_loss. Retorna (model, history)."""

    if criterion is None:
        criterion = nn.MSELoss()   # ou nn.HuberLoss(delta=0.01); SVR usa EpsilonInsensitiveLoss
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = float("inf")
    best_state = None
    bad = 0
    history = {"train_loss": [], "val_loss": [], "rmse": [], "ic": [], "hit": []}

    for epoch in range(epochs):
        model.train()
        running = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(yb)
            n_seen += len(yb)
        train_loss = running / n_seen

        val_loss, rmse, ic, hit = evaluate(model, val_loader, criterion)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["rmse"].append(rmse)
        history["ic"].append(ic)
        history["hit"].append(hit)

        if verbose:
            print(f"ep {epoch:3d} | train={train_loss:.6f} | val={val_loss:.6f} "
                  f"| rmse={rmse:.5f} | IC={ic:+.3f} | hit={hit:.3f}")

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"early stopping (ep {epoch})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history