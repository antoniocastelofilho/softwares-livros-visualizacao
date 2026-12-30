"""Mapas: projeções, simplificação, classes e cartogramas."""
import numpy as np


def mercator(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return lon, np.log(np.tan(np.pi / 4 + lat / 2))


def albers(lon, lat, lon0=-54, lat0=-12, lat1=-2, lat2=-22):
    """Cônica de Albers, que preserva áreas; os padrões servem ao Brasil."""
    lon, lat, l0, p0, p1, p2 = (np.radians(v) for v in (lon, lat, lon0, lat0, lat1, lat2))
    n = (np.sin(p1) + np.sin(p2)) / 2
    c = np.cos(p1)**2 + 2 * n * np.sin(p1)
    rho = lambda p: np.sqrt(c - 2 * n * np.sin(p)) / n
    t = n * (lon - l0)
    return rho(lat) * np.sin(t), rho(p0) - rho(lat) * np.cos(t)


def area_poligono(P):
    x, y = np.asarray(P, float).T
    return float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) / 2)


def area_km2(anel, raio=6371.0):
    """Área na esfera de um anel (lon, lat): área plana na projeção de Albers, que a preserva."""
    return abs(area_poligono(np.column_stack(albers(*np.asarray(anel).T)))) * raio**2


def simplifica(P, tol):
    """Douglas e Peucker: remove vértices a menos de tol da linha simplificada."""
    P = np.asarray(P, float); manter = np.zeros(len(P), bool); manter[[0, -1]] = True
    pilha = [(0, len(P) - 1)]
    while pilha:
        i, j = pilha.pop()
        if j <= i + 1:
            continue
        d = P[j] - P[i]; v = P[i+1:j] - P[i]; L = np.hypot(*d)
        dist = np.hypot(*v.T) if L == 0 else np.abs(d[0] * v[:, 1] - d[1] * v[:, 0]) / L
        k = int(dist.argmax())
        if dist[k] > tol:
            k += i + 1; manter[k] = True
            pilha += [(i, k), (k, j)]
    return P[manter]


def classes(x, k, modo="quantis"):
    """Limites superiores de k classes: 'quantis', 'iguais' ou 'naturais' (Fisher e Jenks)."""
    x = np.sort(np.asarray(x, float))
    if modo == "quantis":
        return np.quantile(x, np.arange(1, k + 1) / k)
    if modo == "iguais":
        return x[0] + (x[-1] - x[0]) * np.arange(1, k + 1) / k
    n = len(x)
    s, s2 = np.concatenate([[0], np.cumsum(x)]), np.concatenate([[0], np.cumsum(x**2)])
    sq = lambda i, j: s2[j] - s2[i] - (s[j] - s[i])**2 / (j - i)      # soma de quadrados de x[i:j]
    custo = np.array([np.inf] + [sq(0, j) for j in range(1, n + 1)])
    corte = np.zeros((k, n + 1), int)
    for c in range(1, k):
        novo = np.full(n + 1, np.inf)
        for j in range(c + 1, n + 1):
            i = np.arange(c, j)
            v = custo[i] + sq(i, j)
            corte[c, j] = i[v.argmin()]; novo[j] = v.min()
        custo = novo
    lim, j = [], n
    for c in range(k - 1, -1, -1):
        lim.append(x[j - 1]); j = corte[c, j]
    return np.array(lim[::-1])


def variancia_explicada(x, lim):
    """Qualidade do ajuste das classes: 1 - (dentro das classes)/(total)."""
    x = np.asarray(x, float); c = np.searchsorted(lim, x)
    dentro = sum(((x[c == k] - x[c == k].mean())**2).sum() for k in np.unique(c))
    return float(1 - dentro / ((x - x.mean())**2).sum())


def dorling(P, r, passos=2000):
    """Cartograma de Dorling: separa círculos sobrepostos, puxando cada um à sua posição."""
    P0 = np.asarray(P, float); X = P0.copy(); r = np.asarray(r, float)
    R = r[:, None] + r
    for t in range(passos):
        D = X[:, None] - X; d = np.hypot(D[..., 0], D[..., 1]) + 1e-12
        f = np.maximum(R - d, 0); np.fill_diagonal(f, 0)
        puxa = .05 * (1 - t / passos)
        X = X + (D / d[..., None] * f[..., None]).sum(1) * .3 + puxa * (P0 - X)
    return X


def moran(x, W):
    """Índice de Moran: autocorrelação espacial com pesos W."""
    z = np.asarray(x, float) - np.mean(x)
    return float(len(z) / W.sum() * (z @ W @ z) / (z @ z))
