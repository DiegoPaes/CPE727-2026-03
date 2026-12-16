"""Funções auxiliares do notebook de aprendizado por reforço (CPE727).

Ambiente: o mesmo gridworld 4x4 dos slides. O agente começa em (0,0), há uma
parede em (1,1), uma mina (-1) em (3,1) e o objetivo (+1) em (3,3). Os
movimentos comuns valem 0. Bater na parede ou na borda mantém o agente no lugar.

Convenção de índices: depois da ação a_t o agente recebe r_{t+1} e vai para s_{t+1}.
"""

from collections import deque

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from torch import nn

ACOES = ["cima", "direita", "baixo", "esquerda"]
DELTAS = [(0, 1), (1, 0), (0, -1), (-1, 0)]
SETAS = {0: (0, 0.3), 1: (0.3, 0), 2: (0, -0.3), 3: (-0.3, 0)}

CORES = {"inicio": "#D7EEF7", "parede": "#B9BEC8", "objetivo": "#CDEBD3", "mina": "#F3D0CC",
         "azul": "#1F4E8C", "laranja": "#E39B3F", "verde": "#41AF8B", "vermelho": "#C84B4B",
         "cinza": "#8C8C8C"}


# ---------------------------------------------------------------- ambiente

class GridWorld:
    """Gridworld com transições opcionalmente estocásticas.

    escorregar: probabilidade de a ação sair para um dos lados (metade para cada lado).
    max_passos: limite de passos por episódio (o episódio é truncado, não termina).
    """

    def __init__(self, largura=4, altura=4, inicio=(0, 0), paredes=((1, 1),),
                 terminais=None, recompensa_passo=0.0, escorregar=0.0, max_passos=100, semente=None):
        self.largura, self.altura = largura, altura
        self.inicio = inicio
        self.paredes = set(paredes)
        self.terminais = dict(terminais or {(3, 3): 1.0, (3, 1): -1.0})
        self.recompensa_passo = recompensa_passo
        self.escorregar = escorregar
        self.max_passos = max_passos
        self.n_estados = largura * altura
        self.n_acoes = len(ACOES)
        self.rng = np.random.default_rng(semente)
        self.reset()

    # estados são números 0..n_estados-1; (x, y) com y = 0 na linha de baixo
    def estado(self, x, y):
        return y * self.largura + x

    def coord(self, s):
        return s % self.largura, s // self.largura

    def eh_terminal(self, s):
        return self.coord(s) in self.terminais

    def eh_parede(self, s):
        return self.coord(s) in self.paredes

    def mover(self, s, a):
        """Movimento determinístico: parede ou borda mantêm o agente no lugar."""
        x, y = self.coord(s)
        nx, ny = x + DELTAS[a][0], y + DELTAS[a][1]
        if not (0 <= nx < self.largura and 0 <= ny < self.altura) or (nx, ny) in self.paredes:
            return s
        return self.estado(nx, ny)

    def recompensa(self, s2):
        return self.terminais.get(self.coord(s2), self.recompensa_passo)

    def modelo(self, s, a):
        """Lista de (probabilidade, s', r, terminal): o modelo P(s'|s,a) e r usado no Value Iteration."""
        resultados = [(1.0 - self.escorregar, a)]
        if self.escorregar > 0:
            resultados += [(self.escorregar / 2, (a + 1) % 4), (self.escorregar / 2, (a + 3) % 4)]
        saida = []
        for p, a_exec in resultados:
            s2 = self.mover(s, a_exec)
            saida.append((p, s2, self.recompensa(s2), self.eh_terminal(s2)))
        return saida

    def reset(self):
        self.s = self.estado(*self.inicio)
        self.t = 0
        return self.s

    def passo(self, a):
        """Executa a ação e devolve (s', r, terminou, truncou)."""
        a_exec = a
        if self.escorregar > 0 and self.rng.random() < self.escorregar:
            a_exec = (a + (1 if self.rng.random() < 0.5 else 3)) % 4
        s2 = self.mover(self.s, a_exec)
        r = self.recompensa(s2)
        self.s = s2
        self.t += 1
        terminou = self.eh_terminal(s2)
        truncou = not terminou and self.t >= self.max_passos
        return s2, r, terminou, truncou


def retorno(recompensas, gamma=1.0):
    """R(tau) = r_1 + gamma r_2 + gamma^2 r_3 + ..."""
    return sum(gamma ** k * r for k, r in enumerate(recompensas))


def gerar_trajetoria(env, politica=None, rng=None):
    """Roda um episódio. politica(s) -> ação; se None, ações aleatórias.

    Devolve (lista de (s, a, r, s'), como terminou: 'objetivo', 'mina' ou 'limite').
    """
    rng = rng or np.random.default_rng()
    s = env.reset()
    trajetoria = []
    while True:
        a = int(rng.integers(env.n_acoes)) if politica is None else politica(s)
        s2, r, terminou, truncou = env.passo(a)
        trajetoria.append((s, a, r, s2))
        s = s2
        if terminou:
            return trajetoria, "objetivo" if r > 0 else "mina"
        if truncou:
            return trajetoria, "limite"


def texto_trajetoria(env, trajetoria, max_passos=6):
    """tau = (s0, a0, r1, s1, ...) em texto, mostrando só os primeiros passos."""
    simb = ["↑", "→", "↓", "←"]
    partes = [f"s0={env.coord(trajetoria[0][0])}"]
    for t, (_, a, r, s2) in enumerate(trajetoria[:max_passos]):
        partes.append(f"a{t}={simb[a]}, r{t + 1}={r:g}, s{t + 1}={env.coord(s2)}")
    fim = ")" if len(trajetoria) <= max_passos else f", … ({len(trajetoria)} passos))"
    return "τ = (" + ", ".join(partes) + fim


# ---------------------------------------------------------------- value iteration

def value_iteration(env, gamma=0.9, tol=1e-8, max_iter=1000):
    """V_{k+1}(s) = max_a sum_{s'} P(s'|s,a) [r + gamma V_k(s')]. Devolve V, Q e a variação por iteração."""
    V = np.zeros(env.n_estados)
    variacoes = []
    for _ in range(max_iter):
        Q = q_a_partir_de_v(env, V, gamma)
        V_novo = Q.max(axis=1)
        variacoes.append(np.abs(V_novo - V).max())
        V = V_novo
        if variacoes[-1] < tol:
            break
    return V, q_a_partir_de_v(env, V, gamma), np.array(variacoes)


def q_a_partir_de_v(env, V, gamma):
    Q = np.zeros((env.n_estados, env.n_acoes))
    for s in range(env.n_estados):
        if env.eh_terminal(s) or env.eh_parede(s):
            continue
        for a in range(env.n_acoes):
            Q[s, a] = sum(p * (r + (0.0 if fim else gamma * V[s2])) for p, s2, r, fim in env.modelo(s, a))
    return Q


def politica_gulosa(Q):
    """pi(s) = argmax_a Q(s, a). Em empate, vale a primeira ação (cima)."""
    return np.argmax(Q, axis=1)


def avaliar_politica(env, pi, episodios=200, semente=0):
    """Fração de episódios que chegam ao objetivo e número médio de passos, seguindo pi."""
    rng = np.random.default_rng(semente)
    env.rng = np.random.default_rng(semente)
    finais, passos = [], []
    for _ in range(episodios):
        traj, fim = gerar_trajetoria(env, politica=lambda s: int(pi[s]), rng=rng)
        finais.append(fim)
        passos.append(len(traj))
    return np.mean([f == "objetivo" for f in finais]), np.mean(passos)


# ---------------------------------------------------------------- q-learning

def q_learning(env, episodios=500, alpha=0.5, gamma=0.9, epsilon=0.1, semente=0):
    """Q-Learning tabular com política epsilon-greedy.

    Q(s_t,a_t) <- Q(s_t,a_t) + alpha [r_{t+1} + gamma max_a' Q(s_{t+1},a') - Q(s_t,a_t)]
    Devolve Q, a soma de recompensas de cada episódio e como cada episódio terminou.
    """
    rng = np.random.default_rng(semente)
    env.rng = np.random.default_rng(semente + 1)
    Q = np.zeros((env.n_estados, env.n_acoes))
    somas, finais = [], []
    for _ in range(episodios):
        s = env.reset()
        soma = 0.0
        while True:
            a = int(rng.integers(env.n_acoes)) if rng.random() < epsilon else int(np.argmax(Q[s]))
            s2, r, terminou, truncou = env.passo(a)
            alvo = r + (0.0 if terminou else gamma * Q[s2].max())
            Q[s, a] += alpha * (alvo - Q[s, a])
            soma += r
            s = s2
            if terminou or truncou:
                break
        somas.append(soma)
        finais.append("objetivo" if terminou and r > 0 else "mina" if terminou else "limite")
    return Q, np.array(somas), finais


# ---------------------------------------------------------------- dqn

class RedeQ(nn.Module):
    """Recebe o estado (one-hot) e devolve Q(s, a) para todas as ações de uma vez."""

    def __init__(self, n_estados, n_acoes, oculta=64):
        super().__init__()
        self.n_estados = n_estados
        self.rede = nn.Sequential(nn.Linear(n_estados, oculta), nn.ReLU(),
                                  nn.Linear(oculta, oculta), nn.ReLU(),
                                  nn.Linear(oculta, n_acoes))

    def forward(self, s):
        return self.rede(nn.functional.one_hot(s, self.n_estados).float())


def treinar_dqn(env, episodios=300, gamma=0.9, lr=1e-3, epsilon_inicial=1.0, epsilon_final=0.05,
                tamanho_buffer=5000, lote=64, sincronizar_a_cada=100, semente=0):
    """DQN com experience replay e target network.

    Perda: (r + gamma max_a' Q(s', a'; theta^-) - Q(s, a; theta))^2, com theta^- copiado de theta
    a cada `sincronizar_a_cada` passos. Epsilon decai linearmente ao longo dos episódios.
    Devolve a rede, a soma de recompensas por episódio e a perda média por episódio.
    """
    torch.manual_seed(semente)
    rng = np.random.default_rng(semente)
    env.rng = np.random.default_rng(semente + 1)
    rede = RedeQ(env.n_estados, env.n_acoes)
    alvo = RedeQ(env.n_estados, env.n_acoes)
    alvo.load_state_dict(rede.state_dict())
    otimizador = torch.optim.Adam(rede.parameters(), lr=lr)
    buffer = deque(maxlen=tamanho_buffer)
    somas, perdas = [], []
    passos_total = 0
    for ep in range(episodios):
        epsilon = epsilon_inicial + (epsilon_final - epsilon_inicial) * min(1.0, ep / (0.7 * episodios))
        s = env.reset()
        soma, perdas_ep = 0.0, []
        while True:
            if rng.random() < epsilon:
                a = int(rng.integers(env.n_acoes))
            else:
                with torch.no_grad():
                    a = int(rede(torch.tensor([s])).argmax())
            s2, r, terminou, truncou = env.passo(a)
            buffer.append((s, a, r, s2, float(terminou)))
            soma += r
            s = s2
            passos_total += 1

            if len(buffer) >= lote:
                idx = rng.choice(len(buffer), lote, replace=False)
                bs, ba, br, bs2, bfim = map(torch.tensor, zip(*[buffer[i] for i in idx]))
                q = rede(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    y = br.float() + gamma * (1 - bfim.float()) * alvo(bs2).max(dim=1).values
                perda = nn.functional.mse_loss(q, y)
                otimizador.zero_grad()
                perda.backward()
                otimizador.step()
                perdas_ep.append(perda.item())

            if passos_total % sincronizar_a_cada == 0:
                alvo.load_state_dict(rede.state_dict())
            if terminou or truncou:
                break
        somas.append(soma)
        perdas.append(np.mean(perdas_ep) if perdas_ep else np.nan)
    return rede, np.array(somas), np.array(perdas)


def q_da_rede(rede, n_estados):
    with torch.no_grad():
        return rede(torch.arange(n_estados)).numpy()


# ---------------------------------------------------------------- figuras

def desenhar_grid(env, ax=None, valores=None, politica=None, trajetoria=None, titulo=None):
    """Desenha a grade. valores: V(s) escrito em cada célula; politica: seta de pi(s);
    trajetoria: lista de (s, a, r, s') desenhada como caminho."""
    if ax is None:
        _, ax = plt.subplots(figsize=(3.6, 3.6))
    for s in range(env.n_estados):
        x, y = env.coord(s)
        cor = "white"
        if (x, y) == env.inicio:
            cor = CORES["inicio"]
        if (x, y) in env.paredes:
            cor = CORES["parede"]
        if (x, y) in env.terminais:
            cor = CORES["objetivo"] if env.terminais[(x, y)] > 0 else CORES["mina"]
        ax.add_patch(Rectangle((x, y), 1, 1, facecolor=cor, edgecolor="#555555", lw=1))
        if (x, y) in env.paredes:
            ax.text(x + 0.5, y + 0.5, "×", ha="center", va="center", fontsize=16)
        elif (x, y) in env.terminais:
            ax.text(x + 0.5, y + 0.5, f"{env.terminais[(x, y)]:+g}", ha="center", va="center",
                    fontsize=14, fontweight="bold")
        else:
            if politica is not None:
                dx, dy = SETAS[int(politica[s])]
                ax.annotate("", xy=(x + 0.5 + dx, y + 0.5 + dy), xytext=(x + 0.5 - dx, y + 0.5 - dy),
                            arrowprops=dict(arrowstyle="->", lw=1.8, color=CORES["azul"]))
            if valores is not None:
                ax.text(x + 0.95, y + 0.06, f"{valores[s]:.2f}", ha="right", va="bottom", fontsize=8,
                        color="#333333")
    if trajetoria:
        pts = [env.coord(trajetoria[0][0])] + [env.coord(p[3]) for p in trajetoria]
        xs = [p[0] + 0.5 for p in pts]
        ys = [p[1] + 0.5 for p in pts]
        ax.plot(xs, ys, "-", color=CORES["laranja"], lw=3, alpha=0.7)
        ax.plot(xs[0], ys[0], "o", color=CORES["laranja"], ms=8)
    ax.set_xlim(0, env.largura)
    ax.set_ylim(0, env.altura)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if titulo:
        ax.set_title(titulo, fontsize=10)
    return ax


def media_movel(x, janela=20):
    x = np.asarray(x, dtype=float)
    if len(x) < janela:
        return x
    return np.convolve(x, np.ones(janela) / janela, mode="valid")
