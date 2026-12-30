"""Agrupamento e avaliação de classificadores, para combinar com visualizações."""
import numpy as np
from .projecao import distancias


def kmeans(X, k, passos=100, semente=0, tentativas=10):
    """k-médias com início k-means++; devolve rótulos, centros e a soma de quadrados."""
    rng = np.random.default_rng(semente); melhor = (None, None, np.inf)
    for _ in range(tentativas):
        C = X[[rng.integers(len(X))]]
        while len(C) < k:
            d2 = distancias(X, C).min(1)**2
            C = np.vstack([C, X[rng.choice(len(X), p=d2 / d2.sum())]])
        for _ in range(passos):
            r = distancias(X, C).argmin(1)
            N = np.array([X[r == j].mean(0) if (r == j).any() else C[j] for j in range(k)])
            if np.allclose(N, C):
                break
            C = N
        sq = float((distancias(X, C).min(1)**2).sum())
        if sq < melhor[2]:
            melhor = (r, C, sq)
    return melhor


def silhueta(D, r):
    """Silhueta de cada instância (Rousseeuw, 1987)."""
    grupos = np.unique(r); s = np.zeros(len(r))
    M = np.column_stack([D[:, r == g].sum(1) for g in grupos]); n = np.array([(r == g).sum() for g in grupos])
    for i in range(len(r)):
        g = int(np.searchsorted(grupos, r[i]))
        if n[g] == 1:
            continue
        a = M[i, g] / (n[g] - 1); b = np.delete(M[i] / n, g).min()
        s[i] = (b - a) / max(a, b)
    return s


def confusao(real, previsto, k):
    C = np.zeros((k, k), int); np.add.at(C, (real, previsto), 1)
    return C


def logistica(X, y, passos=50, lam=1e-3):
    """Regressão logística por Newton; devolve os coeficientes, com o termo constante no fim."""
    A = np.column_stack([X, np.ones(len(X))]); w = np.zeros(A.shape[1])
    for _ in range(passos):
        p = 1 / (1 + np.exp(-A @ w)); g = A.T @ (p - y) + lam * w
        dw = np.linalg.solve(A.T @ (A * (p * (1 - p))[:, None]) + lam * np.eye(len(w)), g)
        w -= dw
        if np.abs(dw).max() < 1e-10:
            break
    return w


def curva_pr(y, nota):
    """Limiares decrescentes com a precisão e a revocação de cada um."""
    i = np.argsort(-nota); vp = np.cumsum(y[i])
    return nota[i], vp / np.arange(1, len(y) + 1), vp / y.sum()


def curva_roc(y, nota):
    """Taxas de falsos e de verdadeiros positivos e a área sob a curva."""
    i = np.argsort(-nota); y = y[i]
    vp, fp = np.r_[0, np.cumsum(y)] / y.sum(), np.r_[0, np.cumsum(1 - y)] / (1 - y).sum()
    return fp, vp, float(np.sum(np.diff(fp) * (vp[1:] + vp[:-1]) / 2))
