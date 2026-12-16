# -*- coding: utf-8 -*-
"""Avaliação conformal de dados sintéticos (precision, recall, authenticity) com distâncias num embedding Phi."""
import copy
import os
import time
import unicodedata
import warnings
from dataclasses import dataclass
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

trapz = getattr(np, "trapezoid", None) or np.trapz
EPS = np.linspace(0.0, 1.0, 1001)          # grade de epsilon em [0,1]

torch.set_num_threads(1)


class DotDict(dict):
    """Permite acessar chaves de um dicionário usando ponto (ex: args.chave)."""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


def slug(nome):
    """Nome -> identificador ASCII para nomes de arquivo."""
    s = unicodedata.normalize("NFKD", nome).encode("ascii", "ignore").decode("ascii")
    return "".join(ch if ch.isalnum() else "_" for ch in s.lower()).strip("_")


class World:
    """Mistura de K gaussianas isotrópicas com centros em um círculo no plano (x1,x2)."""

    def __init__(self, d=2, K=3, radius=4.0, sigma=1.0):
        assert d >= 2
        ang = 2 * np.pi * np.arange(K) / K
        self.mu = np.zeros((K, d))
        self.mu[:, 0] = radius * np.cos(ang)
        self.mu[:, 1] = radius * np.sin(ang)
        self.K, self.d, self.sigma = K, d, sigma

    def sample(self, rng, n, comps=None, scale=1.0):
        comps = np.arange(self.K) if comps is None else np.asarray(comps)
        k = rng.choice(comps, size=n)
        return self.mu[k] + scale * self.sigma * rng.standard_normal((n, self.d))


class MatrixWorld:
    """Mundo a partir de uma matriz de dados reais X; E sai de um pool separado e cada rodada usa blocos disjuntos."""

    def __init__(self, X, frac_E=0.3, seed=0, sigma=1.0):
        X = np.asarray(X, dtype=float)
        perm = np.random.default_rng(seed).permutation(len(X))
        nE = int(round(frac_E * len(X)))
        self.XE, self.X = X[perm[:nE]], X[perm[nE:]]
        self.d, self.sigma = X.shape[1], sigma
        self._livres = np.arange(len(self.X))

    def nova_rodada(self):
        self._livres = np.arange(len(self.X))

    def sample(self, rng, n, **_):
        if n > len(self._livres):
            raise ValueError("MatrixWorld: linhas insuficientes para blocos disjuntos.")
        pos = rng.choice(len(self._livres), size=n, replace=False)
        idx = self._livres[pos]
        self._livres = np.delete(self._livres, pos)
        return self.X[idx].copy()

    def sample_E(self, rng, n):
        idx = rng.choice(len(self.XE), size=min(n, len(self.XE)), replace=False)
        return self.XE[idx].copy()


def carregar_mnist(caminho=None, pasta="dados"):
    """MNIST (70000 x 784, valores em [0, 1]) e rótulos. Usa a cópia do Keras se existir; senão baixa."""
    candidatos = [caminho, os.path.join(os.path.expanduser("~"), ".keras", "datasets", "mnist.npz"),
                  os.path.join(pasta, "mnist.npz")]
    arq = next((c for c in candidatos if c and os.path.exists(c)), None)
    if arq is None:
        import urllib.request
        os.makedirs(pasta, exist_ok=True)
        arq = os.path.join(pasta, "mnist.npz")
        urllib.request.urlretrieve("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz", arq)
    d = np.load(arq)
    X = np.concatenate([d["x_train"], d["x_test"]]).reshape(-1, 784).astype(np.float32) / 255.0
    y = np.concatenate([d["y_train"], d["y_test"]]).astype(int)
    return X, y


class MNISTWorld(MatrixWorld):
    """MatrixWorld com rótulos; sample aceita pesos por dígito (amostragem sem reposição dentro da rodada)."""

    def __init__(self, X, y, n_pool_E=10000, seed=0):
        perm = np.random.default_rng(seed).permutation(len(X))
        self.XE, self.X = X[perm[:n_pool_E]], X[perm[n_pool_E:]]
        self.yE, self.y = y[perm[:n_pool_E]], y[perm[n_pool_E:]]
        self.d, self.sigma = X.shape[1], 1.0
        self._livres = np.arange(len(self.X))

    def sample(self, rng, n, pesos=None, rotulos=False, **_):
        p = None
        if pesos is not None:
            p = np.asarray(pesos, float)[self.y[self._livres]]
            p = p / p.sum()
        pos = rng.choice(len(self._livres), size=n, replace=False, p=p)
        idx = self._livres[pos]
        self._livres = np.delete(self._livres, pos)
        return (self.X[idx].copy(), self.y[idx].copy()) if rotulos else self.X[idx].copy()


def gen_perda_modos_mnist(world, frac, digitos=(5, 6, 7, 8, 9)):
    """Imagens reais em que os dígitos de `digitos` aparecem com `frac` da frequência original."""
    pesos = np.ones(10)
    pesos[list(digitos)] = frac
    return lambda rng, T, m: world.sample(rng, m, pesos=pesos)


def gen_translacao_mnist(world, k):
    """Imagens reais deslocadas k pixels para a direita (k fracionário: interpolação bilinear; borda com zero)."""
    from scipy.ndimage import shift

    def gen(rng, T, m):
        S = world.sample(rng, m).reshape(-1, 28, 28)
        if k > 0:
            S = shift(S, (0, 0, k), order=1, mode="constant", cval=0.0)
        return S.reshape(m, -1)
    return gen


def gen_copia_mnist(sigma):
    """Cópias de imagens de T com ruído N(0, sigma^2), limitadas a [0, 1]."""
    def gen(rng, T, m):
        S = T[rng.choice(len(T), size=m, replace=m > len(T))]
        if sigma > 0:
            S = np.clip(S + sigma * rng.standard_normal(S.shape).astype(S.dtype), 0.0, 1.0)
        return S
    return gen


def make_generators(world, shift=1.0, copy_noise=0.1, kde_h=0.3, collapse_scale=0.35):
    """Geradores (só enxergam T). Recebem e devolvem dados no espaço BRUTO."""
    sig = world.sigma

    def perfect(rng, T, m):
        return world.sample(rng, m)

    def mode_dropping(rng, T, m):                       # só 1 dos K modos
        return world.sample(rng, m, comps=[0])

    def variance_collapse(rng, T, m):                   # todos os modos, mas só o "miolo"
        return world.sample(rng, m, scale=collapse_scale)

    def mean_shift(rng, T, m):
        S = world.sample(rng, m)
        S[:, 0] += shift * sig
        return S

    def copy_exact(rng, T, m):                          # S = subconjunto de T
        return T[rng.choice(len(T), size=m, replace=m > len(T))].copy()

    def copy_noisy(rng, T, m):                          # cópia + ruído pequeno
        idx = rng.integers(0, len(T), size=m)
        return T[idx] + copy_noise * sig * rng.standard_normal((m, T.shape[1]))

    def kde(rng, T, m):                                 # KDE gaussiano com banda moderada
        idx = rng.integers(0, len(T), size=m)
        return T[idx] + kde_h * sig * rng.standard_normal((m, T.shape[1]))

    def gauss_fit(rng, T, m):                           # uma única gaussiana ajustada (mal-especificada)
        return rng.multivariate_normal(T.mean(0), np.cov(T.T), size=m)

    return {
        "perfeito": perfect,
        "perda de modos": mode_dropping,
        "colapso de variância": variance_collapse,
        "deslocamento de média": mean_shift,
        "cópia exata de T": copy_exact,
        "cópia com ruído": copy_noisy,
        "KDE em T": kde,
        "gaussiana única": gauss_fit,
    }


def nn_dist(A, B, max_bytes=64 * 2 ** 20):
    """Distância de cada linha de A ao ponto mais próximo de B (em blocos de linhas de A)."""
    passo = max(1, int(max_bytes // (B.shape[0] * B.shape[1] * A.itemsize)))
    out = np.empty(len(A), dtype=np.result_type(A, B))
    for i in range(0, len(A), passo):
        D = np.sqrt(((A[i:i + passo, None, :] - B[None, :, :]) ** 2).sum(-1))
        out[i:i + passo] = D.min(axis=1)
    return out


def p_upper(x, q):
    """p(x;q) = (1 + #{q_j >= x})/(k+1): pequeno => x atípico (longe)."""
    q = np.sort(q)
    cnt = len(q) - np.searchsorted(q, x, side="left")
    return (1 + cnt) / (len(q) + 1)


def p_lower(x, q):
    """p_A(x;q) = (1 + #{q_j <= x})/(k+1): pequeno => x perto demais."""
    q = np.sort(q)
    cnt = np.searchsorted(q, x, side="right")
    return (1 + cnt) / (len(q) + 1)


def curve(p):
    """X(eps) = fração dos p-valores estritamente maiores que eps."""
    sp = np.sort(p)
    return 1.0 - np.searchsorted(sp, EPS, side="right") / len(sp)


def eta(n, gamma):
    return np.sqrt(np.log(2.0 / gamma) / (2.0 * n))


@dataclass
class Cfg:
    nT: int = 500      # tamanho de T
    m: int = 200       # |C_ref| = |S|
    k: int = 200       # |C_cal|
    e: int = 200       # |C_test|
    gamma: float = 0.05
    delta: float = 0.0  # tolerância da authenticity
    nE: int = 2000     # NOVO: |E|, bloco real usado só para treinar Phi


def tau(n, m):
    """Tamanho amostral efetivo nm/(n+m)."""
    return n * m / (n + m)


@lru_cache(maxsize=None)
def lam_gazin(delta, n, m, max_iter=500, tol=1e-13):
    """lambda_{n,m}(delta): iteração de Psi a partir de 1 até convergir (B(lambda) <= delta)."""
    t = tau(n, m)
    c = 2.0 * np.sqrt(2.0 * np.pi) * t / np.sqrt(n + m)
    x = 1.0
    for _ in range(max_iter):
        nx = min(1.0, np.sqrt((np.log(1.0 / delta) + np.log1p(c * x)) / (2.0 * t)))
        if abs(nx - x) < tol:
            x = nx
            break
        x = nx
    return float(x)


def bandas(cfg, gamma=None):
    """Larguras das bandas originais (DKW) e de Gazin para a configuração cfg."""
    g = cfg.gamma if gamma is None else gamma
    k, m, e = cfg.k, cfg.m, cfg.e
    orig = dict(
        P=eta(m, g) + eta(k, g) + 2.0 / k,
        R=eta(e, g) + eta(k, g) + 2.0 / k,      # heurística
        A=eta(m, g) + eta(k, g),
    )
    gaz = dict(
        P=lam_gazin(g / 2.0, k, m) + 1.0 / (k + 1),
        R=lam_gazin(g / 2.0, k, e) + 1.0 / (k + 1),     # heurística (não coberta pelo teorema)
        A=lam_gazin(g, k, m),
    )
    return orig, gaz


class BasePhi:
    """fit(E) aprende Phi só com o bloco E; transform(X) devolve Phi(X). Saída padronizada em E."""
    nome = "Phi"
    treinavel = True            # IdentityPhi não precisa de E

    def __init__(self):
        self.info_ = {}

    def _ajustar_padronizacao(self, ZE, tol=1e-6):
        self.mu_out_ = ZE.mean(0)
        sd = ZE.std(0)
        self.info_["sd_bruto_min"] = float(sd.min())
        self.info_["sd_bruto_max"] = float(sd.max())
        n_col = int((sd < tol * max(1.0, np.abs(ZE).max())).sum())
        self.info_["coords_colapsadas"] = n_col
        self.info_["colapsou"] = bool(n_col == ZE.shape[1])
        self.sd_out_ = np.where(sd < tol * max(1.0, np.abs(ZE).max()), 1.0, sd)

    def _padronizar(self, Z):
        return (Z - self.mu_out_) / self.sd_out_

    def fit(self, E, seed=None):
        raise NotImplementedError

    def transform(self, X):
        raise NotImplementedError

    def __repr__(self):
        return self.nome


class IdentityPhi(BasePhi):
    """Phi(x) = x, sem padronização: reproduz exatamente o código original."""
    nome = "identidade"
    treinavel = False

    def fit(self, E=None, seed=None):
        self.info_ = dict(colapsou=False, divergiu=False)
        return self

    def transform(self, X):
        return X


class PCAPhi(BasePhi):
    """Projeção nas n_components primeiras componentes principais de E (via SVD), padronizada."""

    def __init__(self, n_components=2):
        super().__init__()
        self.n_components = n_components
        self.nome = f"PCA({n_components})"

    def fit(self, E, seed=None):
        self.info_ = dict(divergiu=False)
        self.media_ = E.mean(0)
        _, s, Vt = np.linalg.svd(E - self.media_, full_matrices=False)
        q = min(self.n_components, E.shape[1])
        self.W_ = Vt[:q].T                                     # d x q
        self.info_["var_explicada"] = float((s[:q] ** 2).sum() / (s ** 2).sum())
        self._ajustar_padronizacao((E - self.media_) @ self.W_)
        return self

    def transform(self, X):
        return self._padronizar((X - self.media_) @ self.W_)


class _RedeNeuralPhi(BasePhi):
    """Base dos Phi neurais: centra a entrada e divide por uma escala global; Adam com early stopping (20% de E para validação)."""

    def __init__(self, out_dim=8, hidden=(64, 32), lr=1e-3, weight_decay=1e-6, dropout=0.0,
                 batch_size=128, max_epochs=200, patience=15, val_frac=0.2, min_delta=1e-4):
        super().__init__()
        self.out_dim, self.hidden = out_dim, tuple(hidden)
        self.lr, self.weight_decay, self.dropout = lr, weight_decay, dropout
        self.batch_size, self.max_epochs, self.patience = batch_size, max_epochs, patience
        self.val_frac, self.min_delta = val_frac, min_delta

    def _mlp(self, dims, bias):
        camadas = []
        for i in range(len(dims) - 1):
            camadas.append(nn.Linear(dims[i], dims[i + 1], bias=bias))
            if i < len(dims) - 2:                    # só nas camadas ocultas
                camadas.append(nn.LeakyReLU(0.1))
                if self.dropout > 0:
                    camadas.append(nn.Dropout(self.dropout))
        return nn.Sequential(*camadas)

    def _construir(self, d):
        raise NotImplementedError

    def _antes_do_treino(self, Xtr):
        pass

    def _loss(self, xb):
        raise NotImplementedError

    def _embed(self, xt):
        """Saída da rede usada como embedding (tensor)."""
        return self.net(xt)

    def fit(self, E, seed=0):
        t0 = time.time()
        seed = 0 if seed is None else int(seed)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        E = np.asarray(E, dtype=np.float32)
        perm = rng.permutation(len(E))
        n_val = max(1, int(round(self.val_frac * len(E))))
        Xva, Xtr = E[perm[:n_val]], E[perm[n_val:]]

        self.mu_in_ = Xtr.mean(0)
        self.sd_in_ = np.float32(np.sqrt(Xtr.var(0).mean()) + 1e-8)
        xtr = torch.from_numpy((Xtr - self.mu_in_) / self.sd_in_)
        xva = torch.from_numpy((Xva - self.mu_in_) / self.sd_in_)

        self._construir(E.shape[1])
        self._antes_do_treino(xtr)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        melhor, melhor_estado, sem_melhora, ep = np.inf, None, 0, 0
        divergiu = False
        hist = []
        for ep in range(1, self.max_epochs + 1):
            self.net.train()
            ordem = torch.randperm(len(xtr))
            for i in range(0, len(xtr), self.batch_size):
                xb = xtr[ordem[i:i + self.batch_size]]
                loss = self._loss(xb)
                if not torch.isfinite(loss):
                    divergiu = True
                    break
                opt.zero_grad()
                loss.backward()
                opt.step()
            if divergiu:
                break
            self.net.eval()
            with torch.no_grad():
                lv = float(self._loss(xva))
            hist.append(lv)
            if not np.isfinite(lv):
                divergiu = True
                break
            if lv < melhor * (1 - self.min_delta):
                melhor, sem_melhora = lv, 0
                melhor_estado = copy.deepcopy(self.net.state_dict())
            else:
                sem_melhora += 1
                if sem_melhora >= self.patience:
                    break
        if melhor_estado is not None:
            self.net.load_state_dict(melhor_estado)
        self.net.eval()

        self.info_ = dict(epocas=ep, melhor_val=float(melhor), divergiu=divergiu, hist_val=hist)
        ZE = self._transform_bruto(E)
        self._ajustar_padronizacao(ZE)
        self.info_["tempo"] = time.time() - t0
        if divergiu:
            warnings.warn(f"[{self.nome}] treino DIVERGIU (loss não finita) na época {ep}.")
        if self.info_["colapsou"]:
            warnings.warn(f"[{self.nome}] embedding COLAPSOU: variância ~0 em E em todas as coordenadas.")
        elif self.info_["coords_colapsadas"] > 0:
            warnings.warn(f"[{self.nome}] {self.info_['coords_colapsadas']} coordenada(s) do embedding "
                          f"com variância ~0 em E.")
        return self

    def _transform_bruto(self, X):
        x = torch.from_numpy(((np.asarray(X, dtype=np.float32) - self.mu_in_) / self.sd_in_))
        with torch.no_grad():
            return self._embed(x).numpy().astype(np.float64)

    def transform(self, X):
        return self._padronizar(self._transform_bruto(X))


class DeepSVDDPhi(_RedeNeuralPhi):
    """Deep SVDD (Ruff et al., 2018): MLP sem bias, centro c fixo, loss ||phi(x) - c||^2. Embedding = phi(x)."""
    nome = "Deep SVDD"

    def __init__(self, out_dim=8, hidden=(64, 32), lr=1e-3, weight_decay=1e-6, dropout=0.0,
                 eps_c=0.1, **kw):
        super().__init__(out_dim=out_dim, hidden=hidden, lr=lr, weight_decay=weight_decay,
                         dropout=dropout, **kw)
        self.eps_c = eps_c

    def _construir(self, d):
        self.net = self._mlp([d, *self.hidden, self.out_dim], bias=False)

    def _antes_do_treino(self, xtr):
        self.net.eval()                                   # sem dropout para calcular c
        with torch.no_grad():
            c = self.net(xtr).mean(0)
        pequeno = c.abs() < self.eps_c
        c[pequeno & (c < 0)] = -self.eps_c
        c[pequeno & (c >= 0)] = self.eps_c
        self.c_ = c

    def _loss(self, xb):
        return ((self.net(xb) - self.c_) ** 2).sum(1).mean()


class DeepSVDDRegPhi(DeepSVDDPhi):
    """Deep SVDD com regularização mais forte: dropout nas ocultas e weight decay maior."""
    nome = "Deep SVDD reg."

    def __init__(self, out_dim=8, hidden=(64, 32), lr=1e-3, weight_decay=1e-4, dropout=0.2, **kw):
        super().__init__(out_dim=out_dim, hidden=hidden, lr=lr, weight_decay=weight_decay,
                         dropout=dropout, **kw)


class AutoencoderPhi(_RedeNeuralPhi):
    """Autoencoder d -> 64 -> 32 -> out_dim, decoder espelhado, MSE. Embedding = latente."""

    def __init__(self, out_dim=2, hidden=(64, 32), lr=1e-3, weight_decay=1e-6, dropout=0.0, **kw):
        super().__init__(out_dim=out_dim, hidden=hidden, lr=lr, weight_decay=weight_decay,
                         dropout=dropout, **kw)
        self.nome = f"AE({out_dim})"

    def _construir(self, d):
        self.encoder = self._mlp([d, *self.hidden, self.out_dim], bias=True)
        self.decoder = self._mlp([self.out_dim, *self.hidden[::-1], d], bias=True)
        self.net = nn.Sequential(self.encoder, nn.LeakyReLU(0.1), self.decoder)

    def _loss(self, xb):
        return ((self.net(xb) - xb) ** 2).mean()

    def _embed(self, xt):
        return self.encoder(xt)

    def reconstruir(self, X):
        x = torch.from_numpy(((np.asarray(X, dtype=np.float32) - self.mu_in_) / self.sd_in_))
        with torch.no_grad():
            return self.net(x).numpy() * self.sd_in_ + self.mu_in_


class DenoisingAEPhi(AutoencoderPhi):
    """Denoising AE: reconstrói x a partir de x + N(0, sigma^2) (na escala da entrada da rede)."""

    def __init__(self, out_dim=2, sigma_ruido=0.5, **kw):
        super().__init__(out_dim=out_dim, **kw)
        self.sigma_ruido = sigma_ruido
        self.nome = f"DAE({out_dim})"

    def _loss(self, xb):
        xin = xb + self.sigma_ruido * torch.randn_like(xb) if self.net.training else xb
        return ((self.net(xin) - xb) ** 2).mean()


def phis_padrao(n_pca=2):
    return {"identidade": IdentityPhi(), f"PCA({n_pca})": PCAPhi(n_pca), "Deep SVDD": DeepSVDDPhi(),
            "AE(2)": AutoencoderPhi(2), "DAE(2)": DenoisingAEPhi(2)}


class AjustePhi:
    """Controla quando Phi é (re)treinado e registra tempos e avisos."""

    def __init__(self, phi, world, cfg, seed_E, refit_each_rep=True):
        self.phi, self.world, self.cfg = phi, world, cfg
        self.rng_E = np.random.default_rng(seed_E)
        self.refit = refit_each_rep
        self.ajustado = False
        self.tempos, self.avisos, self.infos = [], [], []

    def preparar(self):
        """Chamado no início de cada repetição. refit_each_rep=None: usa Phi como já está treinado."""
        if self.refit is None:
            return
        if not self.phi.treinavel:
            if not self.ajustado:
                self.phi.fit(None)
                self.ajustado = True
            return
        if self.ajustado and not self.refit:
            return
        sample_E = getattr(self.world, "sample_E", self.world.sample)
        E = sample_E(self.rng_E, self.cfg.nE)
        seed_torch = int(self.rng_E.integers(0, 2 ** 31 - 1))
        t0 = time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self.phi.fit(E, seed=seed_torch)
        self.tempos.append(time.time() - t0)
        self.infos.append({k: v for k, v in self.phi.info_.items() if k != "hist_val"})
        for wi in w:
            msg = str(wi.message)
            self.avisos.append(msg)
            print("  AVISO:", msg)
        self.ajustado = True

    def resumo(self):
        t = np.array(self.tempos) if self.tempos else np.zeros(1)
        return dict(n_ajustes=len(self.tempos), tempo_total=float(t.sum()),
                    tempo_medio=float(t.mean()), n_avisos=len(self.avisos),
                    n_colapsos=sum(i.get("colapsou", False) for i in self.infos),
                    n_divergencias=sum(i.get("divergiu", False) for i in self.infos),
                    epocas_medias=float(np.mean([i.get("epocas", 0) for i in self.infos]))
                    if self.infos else 0.0)


def one_run(world, gen, cfg, rng, phi=None):
    """Uma réplica: sorteia T, C_ref, C_cal, C_test e S no espaço bruto, aplica Phi e calcula os p-valores."""
    if hasattr(world, "nova_rodada"):
        world.nova_rodada()
    T = world.sample(rng, cfg.nT)
    Cref = world.sample(rng, cfg.m)
    Ccal = world.sample(rng, cfg.k)
    Ctest = world.sample(rng, cfg.e)
    S = gen(rng, T, cfg.m)

    if phi is not None:                                   # distâncias no embedding
        T, Cref, Ccal, Ctest, S = (phi.transform(X) for X in (T, Cref, Ccal, Ctest, S))

    u = nn_dist(Ccal, Cref)
    pP = p_upper(nn_dist(S, Cref), u)                       # precision
    pR = p_upper(nn_dist(Ctest, S), u)                      # recall
    v = nn_dist(Ccal, T)
    pA = p_lower(nn_dist(S, T), (1.0 - cfg.delta) * v)      # authenticity
    return pP, pR, pA


def summarize(pP, pR, pA, cfg, band="original"):
    """Curvas, IC e rejeições com as bandas DKW e Gazin; rejP/rejR/rejA usam a banda escolhida em `band`."""
    nom = 1.0 - EPS
    P, R, A = curve(pP), curve(pR), curve(pA)
    dP, dR, dA = P - nom, R - nom, A - nom
    o, g = bandas(cfg)
    supP, supR, minA = np.abs(dP).max(), np.abs(dR).max(), dA.min()
    out = dict(
        P=P, R=R, A=A,
        icP=1 - 2 * trapz(np.abs(dP), EPS),
        icR=1 - 2 * trapz(np.abs(dR), EPS),
        icA=1 - 2 * trapz(np.maximum(0, -dA), EPS),
        supP=supP, supR=supR, minA=minA,
        rejP_o=supP > o["P"], rejR_o=supR > o["R"], rejA_o=minA < -o["A"],
        rejP_g=supP > g["P"], rejR_g=supR > g["R"], rejA_g=minA < -g["A"],
        wP_o=o["P"], wR_o=o["R"], wA_o=o["A"],
        wP_g=g["P"], wR_g=g["R"], wA_g=g["A"],
    )
    suf = {"gazin": "_g", "original": "_o"}[band]
    for key in ("rejP", "rejR", "rejA", "wP", "wR", "wA"):
        out[key] = out[key + suf]
    return out


def run_many(world, gen, cfg, reps, rng, phi=None, ajuste=None, band="original"):
    """reps réplicas; antes de cada uma, ajuste.preparar() (re)treina Phi se necessário."""
    out = []
    for _ in range(reps):
        if ajuste is not None:
            ajuste.preparar()
        out.append(summarize(*one_run(world, gen, cfg, rng, phi), cfg, band=band))
    return {key: np.array([o[key] for o in out]) for key in out[0]}


def sonda_linear(world, cfg, phis, seed=2026, seed_E=None, n=4000, seed_dados=12345, n_rep=10, ajustar=True):
    """R² (em dados novos) da regressão linear de z = (x1, x2) sobre Phi(x); média ± erro-padrão em n_rep amostras."""
    phis = _como_dict(phis)
    if ajustar:
        for phi in phis.values():
            AjustePhi(phi, world, cfg, _seed_E(seed, seed_E), refit_each_rep=False).preparar()
    tr, te = slice(0, n // 2), slice(n // 2, n)
    r2s = {pn: [] for pn in phis}
    for i in range(n_rep):
        X = world.sample(np.random.default_rng(seed_dados + i), n)
        Z = X[:, :2]
        for pn, phi in phis.items():
            A = np.c_[phi.transform(X), np.ones(n)]
            coef, *_ = np.linalg.lstsq(A[tr], Z[tr], rcond=None)
            res = Z[te] - A[te] @ coef
            r2s[pn].append(1 - (res ** 2).sum(0) / ((Z[te] - Z[te].mean(0)) ** 2).sum(0))
    linhas = []
    for pn, r in r2s.items():
        r = np.array(r)
        linhas.append({"Phi": pn, "R² z1": _ms(r[:, 0], fmt="{:.3f}"), "R² z2": _ms(r[:, 1], fmt="{:.3f}"),
                       "R² médio": _ms(r.mean(1), fmt="{:.3f}")})
    return pd.DataFrame(linhas).set_index("Phi")


def ajustar_phis(world, cfg, phis, seed=2026, seed_E=None):
    """Treina cada Phi uma vez (mesmo E dos experimentos) e devolve o resumo do treino."""
    linhas = []
    for pn, phi in _como_dict(phis).items():
        aj = AjustePhi(phi, world, cfg, _seed_E(seed, seed_E), refit_each_rep=False)
        aj.preparar()
        r = aj.resumo()
        linhas.append({"Phi": pn, "tempo (s)": round(r["tempo_total"], 1), "épocas": phi.info_.get("epocas", 0)})
    return pd.DataFrame(linhas).set_index("Phi")


def sonda_rotulos(world, cfg, phis, seed=2026, seed_E=None, n=4000, seed_dados=12345, ajustar=True, n_rep=5):
    """Acurácia (em dados novos) da regressão logística do dígito sobre Phi(x); média ± erro-padrão em n_rep amostras."""
    from sklearn.linear_model import LogisticRegression
    phis = _como_dict(phis)
    if ajustar:
        for phi in phis.values():
            AjustePhi(phi, world, cfg, _seed_E(seed, seed_E), refit_each_rep=False).preparar()
    tr, te = slice(0, n // 2), slice(n // 2, n)
    acc = {pn: [] for pn in phis}
    for i in range(n_rep):
        world.nova_rodada()
        X, y = world.sample(np.random.default_rng(seed_dados + i), n, rotulos=True)
        for pn, phi in phis.items():
            F = phi.transform(X)
            F = (F - F[tr].mean(0)) / (F[tr].std(0) + 1e-8)
            clf = LogisticRegression(max_iter=2000).fit(F[tr], y[tr])
            acc[pn].append(clf.score(F[te], y[te]))
    world.nova_rodada()
    return pd.DataFrame([{"Phi": pn, "acurácia": _ms(a, fmt="{:.3f}")} for pn, a in acc.items()]).set_index("Phi")


def _rng_principal(seed):
    """seed inteiro -> gerador novo; se já for um Generator, usa-o (encadeado, como no original)."""
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def _seed_E(seed, seed_E):
    if seed_E is not None:
        return seed_E
    return [int(seed), 1] if not isinstance(seed, np.random.Generator) else [2026, 1]


def _como_dict(phis):
    if isinstance(phis, BasePhi):
        return {phis.nome: phis}
    if isinstance(phis, dict):
        return phis
    return {p.nome: p for p in phis}


def _ep(x, axis=0):
    """Erro-padrão da média."""
    x = np.asarray(x, dtype=float)
    n = x.shape[axis]
    return x.std(axis=axis, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(x.mean(axis))


def _ms(x, escala=1.0, fmt="{:.1f}"):
    """'média ± erro-padrão' de um vetor de repetições."""
    x = np.asarray(x, dtype=float) * escala
    return f"{fmt.format(x.mean())} ± {fmt.format(float(_ep(x)))}"


def cache(caminho, calcular, usar=True):
    """Carrega o resultado salvo em `caminho` (pickle) ou calcula com `calcular()` e salva."""
    import pickle
    if usar and os.path.exists(caminho):
        with open(caminho, "rb") as f:
            print("  (carregado de", caminho + ")")
            return pickle.load(f)
    r = calcular()
    os.makedirs(os.path.dirname(caminho) or ".", exist_ok=True)
    with open(caminho, "wb") as f:
        pickle.dump(r, f)
    return r


def _salvar(fig, outdir, nome, mostrar):
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        path = os.path.join(outdir, nome)
        fig.savefig(path, dpi=130)
        print("  figura:", path)
    if mostrar:
        plt.show()
    else:
        plt.close(fig)


def exp_cenarios(world, cfg, reps, phis, seed=2026, seed_E=None, refit_phi_each_rep=True,
                 band="original", outdir=None, mostrar=True, verbose=True, gens=None):
    """Exp. 1: cada gerador de `gens` (padrão: os 8 cenários) para cada Phi, com os mesmos dados para todos."""
    phis = _como_dict(phis)
    gens = make_generators(world) if gens is None else gens
    saida = dict(res={}, ajuste={}, band=band, reps=reps, cfg=cfg)
    for pn, phi in phis.items():
        rng = _rng_principal(seed)
        aj = AjustePhi(phi, world, cfg, _seed_E(seed, seed_E), refit_phi_each_rep)
        saida["res"][pn] = {}
        t0 = time.time()
        for name, gen in gens.items():
            saida["res"][pn][name] = run_many(world, gen, cfg, reps, rng, phi, aj, band)
        saida["ajuste"][pn] = aj.resumo()
        if verbose:
            r = aj.resumo()
            print(f"[{pn}] exp1 ok em {time.time() - t0:.1f}s  (treino de Phi: {r['n_ajustes']} ajuste(s), "
                  f"{r['tempo_total']:.1f}s no total, {r['tempo_medio']:.2f}s/ajuste)")
    return saida


def imprimir_cenarios(saida):
    """Tabela do original (rejeição % e IC médio por cenário), uma por Phi."""
    cfg = saida["cfg"]
    o, g = bandas(cfg)
    for pn, res in saida["res"].items():
        print(f"\n=== Experimento 1 [Phi = {pn}]: rejeição (%) e IC médio "
              f"(reps={saida['reps']}, gamma={cfg.gamma}, banda={saida['band']}) ===")
        comparar = saida["band"] == "gazin"        # coluna DKW extra só quando a banda é Gazin
        head = (f"{'cenário':<24}{'rej P':>7}{'rej R':>7}{'rej A':>7}   {'IC P':>6}{'IC R':>6}{'IC A':>6}"
                + (f"   | DKW: {'P':>5}{'R':>6}{'A':>6}" if comparar else ""))
        print(head)
        print("-" * len(head))
        for name, r in res.items():
            print(f"{name:<24}{100*r['rejP'].mean():7.1f}{100*r['rejR'].mean():7.1f}"
                  f"{100*r['rejA'].mean():7.1f}   {r['icP'].mean():6.3f}{r['icR'].mean():6.3f}"
                  f"{r['icA'].mean():6.3f}"
                  + (f"   |      {100*r['rejP_o'].mean():5.1f}"
                     f"{100*r['rejR_o'].mean():6.1f}{100*r['rejA_o'].mean():6.1f}" if comparar else ""))
    if saida["band"] == "gazin":
        print(f"\n(larguras  Gazin: P={g['P']:.3f} R*={g['R']:.3f} A={g['A']:.3f}   "
              f"DKW: P={o['P']:.3f} R={o['R']:.3f} A={o['A']:.3f};  * recall = heurística)")
    else:
        print(f"\n(larguras da banda original - DKW: P={o['P']:.3f} R={o['R']:.3f} A={o['A']:.3f})")


def tabela_cenarios(saida):
    """Tabela comparativa (cenário, Phi) x métricas, com média ± erro-padrão sobre as repetições."""
    linhas = []
    for name in next(iter(saida["res"].values())):
        for pn, res in saida["res"].items():
            r = res[name]
            linhas.append({
                "cenário": name, "Phi": pn,
                "rej P (%)": _ms(r["rejP"], 100), "rej R (%)": _ms(r["rejR"], 100),
                "rej A (%)": _ms(r["rejA"], 100),
                "IC P": _ms(r["icP"], fmt="{:.3f}"), "IC R": _ms(r["icR"], fmt="{:.3f}"),
                "IC A": _ms(r["icA"], fmt="{:.3f}"),
            })
    return pd.DataFrame(linhas).set_index(["cenário", "Phi"])


def fig_cenarios(saida, pn, outdir=None, mostrar=True, sufixo=""):
    """Figura do original (curvas médias, envelope 5-95% e bandas) para um Phi."""
    res = saida["res"][pn]
    names = list(res)
    band = saida["band"]
    comparar = band == "gazin"                      # com Gazin, desenha também a DKW (pontilhada)
    fig, axes = plt.subplots(len(names), 3, figsize=(10.5, 2.55 * len(names)), sharex=True, sharey=True)
    nom = 1 - EPS
    titles = ["Precision $P(\\varepsilon)$", "Recall $R(\\varepsilon)$", "Authenticity $A(\\varepsilon)$"]
    for i, name in enumerate(names):
        r = res[name]
        for j, key in enumerate(["P", "R", "A"]):
            ax = axes[i, j]
            w = float(r["w" + key][0])                     # banda escolhida (sombreada)
            w2 = float(r["w" + key + "_o"][0])             # banda DKW (pontilhada, só se comparar)
            if key == "A":
                ax.fill_between(EPS, 0, np.clip(nom - w, 0, 1), color="red", alpha=0.12)
                if comparar:
                    ax.plot(EPS, np.clip(nom - w2, 0, 1), color="darkred", lw=0.8, ls=":")
            else:
                ax.fill_between(EPS, np.clip(nom - w, 0, 1), np.clip(nom + w, 0, 1),
                                color="tab:blue", alpha=0.15)
                if comparar:
                    ax.plot(EPS, np.clip(nom - w2, 0, 1), color="navy", lw=0.8, ls=":")
                    ax.plot(EPS, np.clip(nom + w2, 0, 1), color="navy", lw=0.8, ls=":")
            ax.plot(EPS, nom, "k--", lw=0.9)
            lo, hi = np.percentile(r[key], [5, 95], axis=0)
            ax.fill_between(EPS, lo, hi, color="tab:orange", alpha=0.35)
            ax.plot(EPS, r[key].mean(0), color="tab:orange", lw=1.6)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            if i == 0:
                ax.set_title(titles[j], fontsize=10)
            if j == 0:
                ax.set_ylabel(name, fontsize=8.5)
            if i == len(names) - 1:
                ax.set_xlabel("$\\varepsilon$")
    fig.suptitle(f"$\\Phi$ = {pn}: curvas médias (laranja, envelope 5-95%), diagonal $1-\\varepsilon$, "
                 + ("banda Gazin (sombreada) e DKW (pontilhada)" if comparar else "banda original - DKW (sombreada)"),
                 fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    _salvar(fig, outdir, f"exp1_cenarios_{slug(pn)}{sufixo}.png", mostrar)


NIVEIS = (0.01, 0.05, 0.10, 0.20, 0.50)


def exp_tamanho(world, cfg, reps, phis, seed=2026, seed_E=None, refit_phi_each_rep=True,
                verbose=True):
    """Marginalmente, P(p <= eps) deve ser <= eps. Usa o 1º p-valor de cada réplica (como no original)."""
    phis = _como_dict(phis)
    gen = make_generators(world)["perfeito"]
    saida = dict(first={}, ajuste={}, reps=reps, cfg=cfg)
    for pn, phi in phis.items():
        rng = _rng_principal(seed)
        aj = AjustePhi(phi, world, cfg, _seed_E(seed, seed_E), refit_phi_each_rep)
        first = {"precision": [], "recall": [], "authenticity": []}
        t0 = time.time()
        for _ in range(reps):
            aj.preparar()
            pP, pR, pA = one_run(world, gen, cfg, rng, phi)
            first["precision"].append(pP[0]); first["recall"].append(pR[0])
            first["authenticity"].append(pA[0])
        saida["first"][pn] = {k: np.array(v) for k, v in first.items()}
        saida["ajuste"][pn] = aj.resumo()
        if verbose:
            r = aj.resumo()
            print(f"[{pn}] exp2 ok em {time.time() - t0:.1f}s  (treino de Phi: {r['n_ajustes']} ajuste(s), "
                  f"{r['tempo_total']:.1f}s no total)")
    return saida


def imprimir_tamanho(saida, levels=NIVEIS):
    cfg = saida["cfg"]
    for pn, first in saida["first"].items():
        print(f"\n=== Experimento 2 [Phi = {pn}]: P(p <= eps) sob o gerador perfeito "
              f"(reps={saida['reps']}, m=k=e={cfg.m}) ===")
        print(f"{'eps':>6}" + "".join(f"{n:>15}" for n in first))
        for eps in levels:
            row = "".join(f"{np.mean(v <= eps):15.4f}" for v in first.values())
            print(f"{eps:6.2f}{row}")
    print("(esperado: <= eps para precision e authenticity; recall é só aproximado)")


def tabela_tamanho(saida, levels=NIVEIS):
    """P(p <= eps) por Phi, com o erro-padrão binomial sqrt(q(1-q)/reps)."""
    linhas = []
    for pn, first in saida["first"].items():
        for eps in levels:
            lin = {"Phi": pn, "eps": eps}
            for k, v in first.items():
                q = np.mean(v <= eps)
                lin[k] = f"{q:.4f} ± {np.sqrt(q * (1 - q) / len(v)):.4f}"
            linhas.append(lin)
    return pd.DataFrame(linhas).set_index(["Phi", "eps"])


def checar_validade(saida, levels=NIVEIS, z=3.0):
    """Sob o perfeito, aceita se P(p <= eps) <= eps + z * erro-padrão (precision e authenticity)."""
    linhas = []
    for pn, first in saida["first"].items():
        for k in ("precision", "authenticity"):
            v = first[k]
            qs = np.array([np.mean(v <= e) for e in levels])
            lim = np.array(levels) + z * np.sqrt(np.array(levels) * (1 - np.array(levels)) / len(v))
            linhas.append({"Phi": pn, "estatística": k,
                           **{f"eps={e}": round(q, 4) for e, q in zip(levels, qs)},
                           "max |q - eps|": round(float(np.abs(qs - np.array(levels)).max()), 4),
                           "válido": bool(np.all(qs <= lim))})
    return pd.DataFrame(linhas).set_index(["Phi", "estatística"])


SHIFTS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)
NOISES = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.2)


def exp_poder(world, cfg, reps, phis, seed=2026, seed_E=None, refit_phi_each_rep=True,
              band="original", shifts=SHIFTS, noises=NOISES, verbose=True):
    """Taxas de rejeição (P, R, A) vs. intensidade do defeito, para cada Phi."""
    phis = _como_dict(phis)
    saida = dict(sh={}, no={}, ajuste={}, reps=reps, cfg=cfg, band=band,
                 shifts=list(shifts), noises=list(noises))
    for pn, phi in phis.items():
        rng = _rng_principal(seed)
        aj = AjustePhi(phi, world, cfg, _seed_E(seed, seed_E), refit_phi_each_rep)
        t0 = time.time()

        def rej(gen):
            r = run_many(world, gen, cfg, reps, rng, phi, aj, band)
            return np.stack([r["rejP"], r["rejR"], r["rejA"]], axis=1)      # reps x 3

        saida["sh"][pn] = np.array([rej(make_generators(world, shift=s)["deslocamento de média"])
                                    for s in shifts])                         # n_shift x reps x 3
        saida["no"][pn] = np.array([rej(make_generators(world, copy_noise=h)["cópia com ruído"])
                                    for h in noises])
        saida["ajuste"][pn] = aj.resumo()
        if verbose:
            r = aj.resumo()
            print(f"[{pn}] exp3 ok em {time.time() - t0:.1f}s  (treino de Phi: {r['n_ajustes']} ajuste(s), "
                  f"{r['tempo_total']:.1f}s no total)")
    return saida


def imprimir_poder(saida):
    for pn in saida["sh"]:
        sh, no = saida["sh"][pn].mean(1), saida["no"][pn].mean(1)
        print(f"\n=== Experimento 3 [Phi = {pn}]: poder (reps={saida['reps']}, banda={saida['band']}) ===")
        print("deslocamento de média (em desvios-padrão):  rej P / rej R / rej A")
        for s, r in zip(saida["shifts"], sh):
            print(f"  {s:5.2f}   {100*r[0]:6.1f} {100*r[1]:6.1f} {100*r[2]:6.1f}")
        print("ruído da cópia (em desvios-padrão):          rej P / rej R / rej A")
        for h, r in zip(saida["noises"], no):
            print(f"  {h:5.2f}   {100*r[0]:6.1f} {100*r[1]:6.1f} {100*r[2]:6.1f}")


def tabela_poder(saida):
    """(defeito, intensidade) x (Phi, P/R/A), taxa de rejeição em % (média ± erro-padrão)."""
    linhas = []
    for nome_def, chave, xs in [("deslocamento de média", "sh", saida["shifts"]),
                                ("cópia com ruído", "no", saida["noises"])]:
        for i, x in enumerate(xs):
            lin = {"defeito": nome_def, "intensidade (sigma)": x}
            for pn in saida[chave]:
                arr = saida[chave][pn][i]                                  # reps x 3
                for j, t in enumerate("PRA"):
                    lin[(pn, f"rej {t}")] = _ms(arr[:, j], 100)
            linhas.append(lin)
    df = pd.DataFrame(linhas).set_index(["defeito", "intensidade (sigma)"])
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def fig_poder(saida, pn, outdir=None, mostrar=True, sufixo=""):
    """Figura do original (poder vs. intensidade, curvas P/R/A) para um Phi."""
    cfg = saida["cfg"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, xs, res, xl, ttl in [
        (axes[0], saida["shifts"], saida["sh"][pn].mean(1), "deslocamento de média ($\\sigma$)",
         "Deslocamento de média"),
        (axes[1], saida["noises"], saida["no"][pn].mean(1), "ruído da cópia ($\\sigma$)",
         "Cópia de $T$ com ruído"),
    ]:
        for col, lab, c in [(0, "precision", "tab:blue"), (1, "recall", "tab:green"),
                            (2, "authenticity", "tab:red")]:
            ax.plot(xs, res[:, col], "o-", color=c, label=lab)
        ax.axhline(cfg.gamma, color="gray", ls=":", lw=1)
        ax.axhline(2 * cfg.gamma, color="gray", ls=":", lw=1)
        ax.set_xlabel(xl); ax.set_ylabel("taxa de rejeição"); ax.set_title(f"{ttl} [$\\Phi$ = {pn}]", fontsize=10)
        ax.set_ylim(-0.02, 1.02); ax.legend(fontsize=8)
    fig.tight_layout()
    _salvar(fig, outdir, f"exp3_poder_{slug(pn)}{sufixo}.png", mostrar)


def fig_poder_comparativa(saida, outdir=None, mostrar=True, sufixo=""):
    """Poder vs. intensidade, uma curva por Phi."""
    cfg = saida["cfg"]
    pns = list(saida["sh"])
    cores = plt.cm.tab10(np.arange(len(pns)))
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 9), sharey=True)
    for j, (chave, xs, xl) in enumerate([("sh", saida["shifts"], "deslocamento de média ($\\sigma$)"),
                                         ("no", saida["noises"], "ruído da cópia ($\\sigma$)")]):
        for i, t in enumerate(["precision", "recall", "authenticity"]):
            ax = axes[i, j]
            for c, pn in zip(cores, pns):
                arr = saida[chave][pn][:, :, i]                 # n_x x reps
                m = arr.mean(1)
                ax.errorbar(xs, m, yerr=1.96 * _ep(arr, axis=1), marker="o", ms=4, capsize=2, color=c, label=pn)
            ax.axhline(cfg.gamma, color="gray", ls=":", lw=1)
            ax.set_ylim(-0.02, 1.02)
            ax.set_title(f"{t}", fontsize=10)
            if j == 0:
                ax.set_ylabel("taxa de rejeição")
            if i == 2:
                ax.set_xlabel(xl)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Poder por $\\Phi$ (banda {saida['band']}; barras = IC 95%; pontilhada = $\\gamma$)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _salvar(fig, outdir, f"exp3_poder_comparativo{sufixo}.png", mostrar)


def tabela_resumo(s1=None, s2=None, s3=None):
    """Resumo com uma linha por Phi (treino, IC, detecção, validade e poder)."""
    fontes = [s for s in (s1, s2, s3) if s is not None]
    pns = list(fontes[0]["ajuste"])
    linhas = []
    for pn in pns:
        aj = [s["ajuste"][pn] for s in fontes]
        n_aj = sum(a["n_ajustes"] for a in aj)
        t_tot = sum(a["tempo_total"] for a in aj)
        lin = {"Phi": pn, "nº ajustes": n_aj,
               "treino (s/ajuste)": f"{t_tot / n_aj:.2f}" if n_aj else "-",
               "colapsos": sum(a["n_colapsos"] for a in aj),
               "divergências": sum(a["n_divergencias"] for a in aj)}
        if s1 is not None:
            r = s1["res"][pn]
            per = r["perfeito"]
            lin["IC P (perfeito)"] = _ms(per["icP"], fmt="{:.3f}")
            lin["IC R (perfeito)"] = _ms(per["icR"], fmt="{:.3f}")
            lin["IC A (perfeito)"] = _ms(per["icA"], fmt="{:.3f}")
            defeit = [n for n in r if n != "perfeito"]
            for t in "PRA":
                lin[f"detecção {t} (%)"] = _ms(np.mean([r[n][f"rej{t}"] for n in defeit], axis=0), 100)
        if s2 is not None:
            f = s2["first"][pn]
            for k in ("precision", "authenticity"):
                lin[f"max|q-eps| {k[:4]}."] = round(max(abs(np.mean(f[k] <= e) - e) for e in NIVEIS), 4)
        if s3 is not None:
            sh, no = s3["sh"][pn], s3["no"][pn]                 # n_x x reps x 3
            lin["poder desloc. P (%)"] = _ms(sh[:, :, 0].mean(0), 100)
            lin["poder desloc. R (%)"] = _ms(sh[:, :, 1].mean(0), 100)
            lin["poder cópia P (%)"] = _ms(no[:, :, 0].mean(0), 100)
            lin["poder cópia A (%)"] = _ms(no[:, :, 2].mean(0), 100)
        linhas.append(lin)
    return pd.DataFrame(linhas).set_index("Phi")


def tabela_tempos(*saidas):
    """Tempo de treino de cada Phi em cada experimento."""
    linhas = []
    for nome_exp, s in saidas:
        for pn, a in s["ajuste"].items():
            linhas.append({"experimento": nome_exp, "Phi": pn, "nº ajustes": a["n_ajustes"],
                           "tempo total (s)": round(a["tempo_total"], 2),
                           "tempo/ajuste (s)": round(a["tempo_medio"], 3),
                           "épocas médias": round(a["epocas_medias"], 1)})
    return pd.DataFrame(linhas).set_index(["experimento", "Phi"])


def fig_rejeicoes(saida, outdir=None, mostrar=True, sufixo=""):
    """Exp. 1 em barras: taxa de rejeição por cenário e Phi, com IC 95%."""
    pns = list(saida["res"])
    nomes = list(saida["res"][pns[0]])
    cores = plt.cm.tab10(np.arange(len(pns)))
    larg = 0.8 / len(pns)
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for ax, t, ttl in zip(axes, "PRA", ["precision", "recall", "authenticity"]):
        for i, (c, pn) in enumerate(zip(cores, pns)):
            arr = [saida["res"][pn][n][f"rej{t}"] for n in nomes]
            ax.bar(np.arange(len(nomes)) + (i - (len(pns) - 1) / 2) * larg, [a.mean() for a in arr], larg,
                   yerr=[1.96 * _ep(a) for a in arr], capsize=2, color=c, label=pn)
        ax.axhline(saida["cfg"].gamma, color="gray", ls=":", lw=1)
        ax.set_ylim(0, 1.05); ax.set_ylabel(f"rejeição {ttl}")
    axes[-1].set_xticks(np.arange(len(nomes)))
    axes[-1].set_xticklabels(nomes, rotation=20, ha="right", fontsize=9)
    axes[0].legend(fontsize=8, ncol=len(pns), loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    _salvar(fig, outdir, f"exp1_rejeicoes{sufixo}.png", mostrar)


def fig_validade(saida, levels=NIVEIS, outdir=None, mostrar=True, sufixo=""):
    """Exp. 2: P(p <= eps) - eps sob o gerador perfeito, com IC 95% binomial."""
    pns = list(saida["first"])
    cores = plt.cm.tab10(np.arange(len(pns)))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, k in zip(axes, ("precision", "recall", "authenticity")):
        for i, (c, pn) in enumerate(zip(cores, pns)):
            v = saida["first"][pn][k]
            q = np.array([np.mean(v <= e) for e in levels])
            se = np.sqrt(np.array(levels) * (1 - np.array(levels)) / len(v))
            x = np.arange(len(levels)) + (i - (len(pns) - 1) / 2) * 0.12
            ax.errorbar(x, q - np.array(levels), yerr=1.96 * se, fmt="o", ms=4, capsize=2, color=c, label=pn)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(np.arange(len(levels))); ax.set_xticklabels([str(e) for e in levels])
        ax.set_xlabel("$\\varepsilon$"); ax.set_title(k, fontsize=10)
    axes[0].set_ylabel("$P(p \\leq \\varepsilon) - \\varepsilon$")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Gerador perfeito, {saida['reps']} réplicas (barras = IC 95%)", fontsize=10)
    fig.tight_layout()
    _salvar(fig, outdir, f"exp2_validade{sufixo}.png", mostrar)


def fig_embeddings(phis, X, cor, outdir=None, nome="embeddings.png", mostrar=True, rotulo_cor="", cmap="hsv",
                   discreto=False):
    """Phi(X) de cada Phi em 2D (se dim > 2, projeção nas 2 primeiras componentes principais), colorido por `cor`."""
    phis = _como_dict(phis)
    fig, axes = plt.subplots(1, len(phis), figsize=(3.2 * len(phis) + 1, 3.4), layout="constrained")
    for ax, (pn, phi) in zip(np.atleast_1d(axes), phis.items()):
        F = phi.transform(X)
        if F.shape[1] > 2:
            F = F - F.mean(0)
            F = F @ np.linalg.svd(F, full_matrices=False)[2][:2].T
        sc = ax.scatter(F[:, 0], F[:, 1], c=cor, s=3, cmap=cmap, alpha=0.7)
        ax.set_title(pn + (" (2 CPs)" if phi.transform(X[:1]).shape[1] > 2 else ""), fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    if discreto:
        h = [plt.Line2D([], [], marker="o", ls="", color=sc.cmap(sc.norm(v)), label=str(v)) for v in np.unique(cor)]
        fig.legend(handles=h, loc="outside right center", fontsize=8, title=rotulo_cor)
    else:
        fig.colorbar(sc, ax=axes, label=rotulo_cor, shrink=0.8)
    _salvar(fig, outdir, nome, mostrar)


def razoes_nn(world, cfg, phis, gens, reps=20, seed=2026):
    """Razões de medianas das distâncias ao vizinho mais próximo, S contra dados reais, nas três estatísticas.

    P: d(S, Cref) / d(Ccal, Cref);  R: d(Ctest, S) / d(Ccal, Cref);  A: d(S, T) / d(Ccal, T).
    Devolve {Phi: {gerador: reps x 3}}.
    """
    saida = {}
    for pn, phi in _como_dict(phis).items():
        rng = np.random.default_rng(seed)
        saida[pn] = {}
        for nome, gen in gens.items():
            r = []
            for _ in range(reps):
                if hasattr(world, "nova_rodada"):
                    world.nova_rodada()
                T, Cref, Ccal, Ctest = (world.sample(rng, n) for n in (cfg.nT, cfg.m, cfg.k, cfg.e))
                S = gen(rng, T, cfg.m)
                T, Cref, Ccal, Ctest, S = (phi.transform(Z) for Z in (T, Cref, Ccal, Ctest, S))
                u = np.median(nn_dist(Ccal, Cref))
                r.append([np.median(nn_dist(S, Cref)) / u, np.median(nn_dist(Ctest, S)) / u,
                          np.median(nn_dist(S, T)) / np.median(nn_dist(Ccal, T))])
            saida[pn][nome] = np.array(r)
    return saida


def dist_por_digito(world, cfg, phis, n=2000, reps=10, seed=2026):
    """Distância de imagens reais ao vizinho mais próximo em T, por dígito, relativa à mediana geral (média ± EP)."""
    linhas = {}
    for pn, phi in _como_dict(phis).items():
        rng = np.random.default_rng(seed)
        val = []
        for _ in range(reps):
            world.nova_rodada()
            T = phi.transform(world.sample(rng, cfg.nT))
            C, y = world.sample(rng, n, rotulos=True)
            d = nn_dist(phi.transform(C), T)
            val.append([np.median(d[y == k]) / np.median(d) for k in range(10)])
        val = np.array(val)
        linhas[pn] = [_ms(val[:, k], fmt="{:.2f}") for k in range(10)]
    world.nova_rodada()
    return pd.DataFrame(linhas, index=pd.Index(range(10), name="dígito"))


def tabela_razoes(raz):
    """(gerador) x (estatística, Phi): razões de razoes_nn, média ± erro-padrão."""
    linhas = []
    for nome in next(iter(raz.values())):
        lin = {"gerador": nome}
        for j, t in enumerate("PRA"):
            for pn in raz:
                lin[(t, pn)] = _ms(raz[pn][nome][:, j], fmt="{:.2f}")
        linhas.append(lin)
    df = pd.DataFrame(linhas).set_index("gerador")
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df
