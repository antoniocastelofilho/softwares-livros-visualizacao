"""Técnicas para tabelas com muitas colunas."""
import numpy as np


def discordantes(a, b):
    """Pares (i, j) em ordem trocada nas duas colunas: os cruzamentos entre dois eixos paralelos."""
    s = np.sign(a[:, None] - a) * np.sign(b[:, None] - b)
    return int((s < 0).sum() // 2)


def ordem_eixos(X):
    """Ordem gulosa das colunas: vizinhas com a maior correlação de postos em módulo."""
    postos = np.argsort(np.argsort(X, axis=0), axis=0)
    C = np.abs(np.corrcoef(postos.T)); np.fill_diagonal(C, -1)
    i, j = np.unravel_index(C.argmax(), C.shape)
    ordem, livres = [int(i), int(j)], set(range(X.shape[1])) - {int(i), int(j)}
    while livres:
        e = max(livres, key=lambda k: C[ordem[0], k]); d = max(livres, key=lambda k: C[ordem[-1], k])
        if C[ordem[0], e] > C[ordem[-1], d]:
            ordem.insert(0, e); livres.remove(e)
        else:
            ordem.append(d); livres.remove(d)
    return ordem


def radviz(X):
    """Posições no RadViz; X com colunas em [0, 1]."""
    m = X.shape[1]; t = 2 * np.pi * np.arange(m) / m
    A = np.column_stack([np.cos(t), np.sin(t)])
    s = X.sum(1, keepdims=True)
    return X @ A / np.where(s == 0, 1, s), A


def andrews(X, t):
    """Curvas de Andrews: x1/raiz(2) + x2 sen t + x3 cos t + x4 sen 2t + ..."""
    base = [np.full_like(t, 2**-.5)]
    for k in range(1, X.shape[1]):
        f = (k + 1) // 2
        base.append(np.sin(f * t) if k % 2 else np.cos(f * t))
    return X @ np.array(base)


def estrela(x, raio=1.0):
    """Vértices do glifo em estrela de uma linha com valores em [0, 1]."""
    t = 2 * np.pi * np.arange(len(x)) / len(x) + np.pi / 2
    return raio * np.column_stack([x * np.cos(t), x * np.sin(t)])


def ordem_espectral(S):
    """Ordem de seriação pelo vetor de Fiedler da matriz de similaridade S (não negativa)."""
    S = np.array(S, float); np.fill_diagonal(S, 0)
    L = np.diag(S.sum(1)) - S
    return np.argsort(np.linalg.eigh(L)[1][:, 1])


def anti_robinson(D):
    """Violações da forma de Robinson: triplas em que D diminui ao afastar-se da diagonal."""
    n = len(D); v = 0
    for i in range(n):
        d = D[i, i+1:]; e = D[i, :i][::-1]
        for u in (d, e):
            v += int((u[:, None] > u)[np.triu_indices(len(u), 1)].sum())
    return v
