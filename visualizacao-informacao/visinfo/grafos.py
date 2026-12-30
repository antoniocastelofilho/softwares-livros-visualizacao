"""Grafos: desenho por forças, por estresse e em camadas, matrizes, centralidade e feixes."""
from collections import deque
import numpy as np
from .projecao import distancias, mds_classico, smacof


def adjacencia(n, E, peso=None):
    A = np.zeros((n, n))
    for k, (i, j) in enumerate(E):
        A[i, j] = A[j, i] = 1 if peso is None else peso[k]
    return A


def saltos(A):
    """Distância em número de arestas entre todos os pares, por busca em largura."""
    n = len(A); viz = [np.flatnonzero(l) for l in A]; D = np.full((n, n), np.inf)
    for s in range(n):
        D[s, s] = 0; fila = deque([s])
        while fila:
            u = fila.popleft()
            for v in viz[u]:
                if np.isinf(D[s, v]):
                    D[s, v] = D[s, u] + 1; fila.append(v)
    return D


def forcas(A, passos=300, semente=0, Y=None):
    """Fruchterman e Reingold (1991): atração d^2/k nas arestas, repulsão k^2/d em todos os pares."""
    n = len(A); k = 1 / np.sqrt(n)
    Y = np.random.default_rng(semente).random((n, 2)) if Y is None else Y.copy()
    liga = A > 0
    for t in np.linspace(.1, .001, passos):                  # a temperatura limita o passo
        V = Y[:, None] - Y; d = np.maximum(np.linalg.norm(V, axis=2), 1e-9)
        f = (k**2 / d - liga * d**2 / k) / d
        np.fill_diagonal(f, 0)
        F = (f[..., None] * V).sum(1)
        m = np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
        Y = Y + F / m * np.minimum(m, t)
    return Y


def por_estresse(A):
    """Desenho por estresse (Kamada e Kawai; Gansner e outros): distâncias do grafo, pesos d^-2."""
    D = saltos(A)
    if np.isinf(D).any():
        raise ValueError("grafo desconexo")
    W = 1 / np.where(D == 0, 1, D)**2
    Y0 = mds_classico(D)[0] + np.random.default_rng(0).normal(0, 1e-3, (len(A), 2))
    return smacof(D, Y0, W)[0]


def cruzamentos(Y, E):
    """Número de pares de arestas que se cruzam, sem contar as que dividem um vértice."""
    o = lambda a, b, c: np.sign((b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]))
    tot = 0
    for p, (a, b) in enumerate(E):
        for c, d in E[p+1:]:
            if len({a, b, c, d}) == 4:
                A, B, C, D = Y[a], Y[b], Y[c], Y[d]
                tot += o(A, B, C) != o(A, B, D) and o(C, D, A) != o(C, D, B)
    return int(tot)


def intermediacao(A):
    """Betweenness de Brandes (2001), sem pesos."""
    n = len(A); viz = [np.flatnonzero(l) for l in A]; C = np.zeros(n)
    for s in range(n):
        pilha, pais = [], [[] for _ in range(n)]
        sig, dist = np.zeros(n), np.full(n, -1); sig[s], dist[s] = 1, 0
        fila = deque([s])
        while fila:
            u = fila.popleft(); pilha.append(u)
            for v in viz[u]:
                if dist[v] < 0:
                    dist[v] = dist[u] + 1; fila.append(v)
                if dist[v] == dist[u] + 1:
                    sig[v] += sig[u]; pais[v].append(u)
        dep = np.zeros(n)
        for v in reversed(pilha):
            for u in pais[v]:
                dep[u] += sig[u] / sig[v] * (1 + dep[v])
            if v != s:
                C[v] += dep[v]
    return C / 2


def modularidade(A, c):
    k = A.sum(1); m2 = k.sum()
    return float(((A - np.outer(k, k) / m2) * (c[:, None] == c)).sum() / m2)


def comunidades(A):
    """Une grupos enquanto a modularidade cresce (Newman, 2004)."""
    c = np.arange(len(A)); e = A / A.sum(); a = e.sum(1)
    vivos = list(range(len(A)))
    while len(vivos) > 1:
        dQ = 2 * (e - np.outer(a, a))[np.ix_(vivos, vivos)]
        np.fill_diagonal(dQ, -np.inf)
        i, j = np.unravel_index(dQ.argmax(), dQ.shape)
        if dQ[i, j] <= 0:
            break
        i, j = vivos[i], vivos[j]
        e[i] += e[j]; e[:, i] += e[:, j]; a[i] += a[j]
        c[c == j] = i; vivos.remove(j)
    return np.unique(c, return_inverse=True)[1]


def baricentro(camadas, E, voltas=10):
    """Ordena os nós de cada camada pela média das posições dos vizinhos (Sugiyama e outros, 1981)."""
    camadas = [list(c) for c in camadas]
    viz = {}
    for u, v in E:
        viz.setdefault(u, []).append(v); viz.setdefault(v, []).append(u)
    melhor, menos = [list(c) for c in camadas], cruza_camadas(camadas, E)
    for t in range(voltas):
        idx = range(1, len(camadas)) if t % 2 == 0 else range(len(camadas) - 2, -1, -1)
        for i in idx:
            pos = {u: p for p, u in enumerate(camadas[i - 1 if t % 2 == 0 else i + 1])}
            media = {u: np.mean([pos[v] for v in viz.get(u, []) if v in pos] or [p]) for p, u in enumerate(camadas[i])}
            camadas[i].sort(key=media.get)
        c = cruza_camadas(camadas, E)
        if c < menos:
            melhor, menos = [list(x) for x in camadas], c
    return melhor, menos


def cruza_camadas(camadas, E):
    """Cruzamentos em um desenho em camadas, com arestas só entre camadas vizinhas."""
    pos = {u: (i, p) for i, c in enumerate(camadas) for p, u in enumerate(c)}
    tot = 0
    for i in range(len(camadas) - 1):
        L = [sorted((pos[u], pos[v])) for u, v in E]
        L = [(a[1], b[1]) for a, b in L if a[0] == i]
        tot += sum((a - c) * (b - d) < 0 for k, (a, b) in enumerate(L) for c, d in L[k+1:])
    return tot


def feixe(P, beta=.85, m=40):
    """Curva de uma aresta guiada pelos pontos de controle P (Holten, 2006)."""
    P = np.asarray(P, float); n = len(P)
    s = np.linspace(0, 1, n)[:, None]
    P = beta * P + (1 - beta) * (P[0] + s * (P[-1] - P[0]))
    Q = np.vstack([P[0], P[0], P, P[-1], P[-1]])             # B-spline cúbica presa nas pontas
    t = np.linspace(0, 1, m // (len(Q) - 3) + 2)[:, None]
    seg = [((1-t)**3 * Q[i] + (3*t**3 - 6*t**2 + 4) * Q[i+1] + (-3*t**3 + 3*t**2 + 3*t + 1) * Q[i+2] + t**3 * Q[i+3]) / 6
           for i in range(len(Q) - 3)]
    return np.vstack(seg)
