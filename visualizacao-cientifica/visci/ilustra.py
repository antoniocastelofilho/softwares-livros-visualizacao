"""Visualização ilustrativa: silhuetas, linhas de forma e hachuras."""
import numpy as np
from .imagem import normais, rasteriza, unit


def zero_malha(P, T, s):
    """Segmentos em que a função s, linear por triângulo, se anula; com o triângulo de origem."""
    F = s[T]; pos = F > 0
    m = np.flatnonzero(pos.any(1) & ~pos.all(1))
    F, pos, t = F[m], pos[m], T[m]
    so = np.where(pos.sum(1) == 1, pos.argmax(1), (~pos).argmax(1))
    l, pts = np.arange(len(t)), []
    for d in (1, 2):
        o = (so + d) % 3
        w = (F[l, so] / (F[l, so] - F[l, o]))[:, None]
        pts.append(P[t[l, so]] + w * (P[t[l, o]] - P[t[l, so]]))
    return np.stack(pts, 1), m


def visao(cam, P):
    return np.broadcast_to(cam.w, P.shape) if cam.orto else unit(cam.olho - P)


def silhueta(cam, P, T, N=None):
    """Linhas em que n . v = 0."""
    N = normais(P, T) if N is None else N
    return zero_malha(P, T, (N * visao(cam, P)).sum(1))


def curvatura_radial(cam, P, T, N=None):
    """Curvatura normal na direção de visão projetada, vezes |w|^2, por vértice, e sua derivada."""
    N = normais(P, T) if N is None else N
    V = visao(cam, P)
    w = V - (N * V).sum(1, keepdims=True) * N
    def deriva(f):                                                 # derivada direcional em w
        e = np.stack([P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]], 1)
        G = e @ np.swapaxes(e, 1, 2)
        a = np.linalg.solve(G + 1e-14 * np.trace(G, axis1=1, axis2=2)[:, None, None] * np.eye(2), e)
        df = np.stack([f[T[:, 1]] - f[T[:, 0]], f[T[:, 2]] - f[T[:, 0]]], 1).reshape(len(T), 2, -1)
        g = np.einsum("tie,tik->tek", a, df)                       # gradiente por triângulo
        ar = np.sqrt(np.maximum(np.linalg.det(G), 0))
        s = np.zeros((len(P), 3, g.shape[2])); p = np.zeros(len(P))
        for c in range(3):
            np.add.at(s, T[:, c], ar[:, None, None] * g); np.add.at(p, T[:, c], ar)
        return np.einsum("ve,vek->vk", w, s / np.maximum(p, 1e-300)[:, None, None])
    k = (deriva(N) * w).sum(1)
    return k, deriva(k)[:, 0]


def visivel(cam, S, prof, folga):
    """Marca os segmentos cujo ponto médio não está escondido, comparando com o z-buffer."""
    q, z = cam.projeta(S.mean(1))
    W, H = cam.tam
    c, l = np.clip(q[:, 0].astype(int), 1, W - 2), np.clip(q[:, 1].astype(int), 1, H - 2)
    viz = np.max([prof[l + i, c + j] for i in (-1, 0, 1) for j in (-1, 0, 1)], 0)
    return z <= viz + folga


def toon(n, l, cores=((.25, .38, .60), (.45, .62, .82), (.75, .86, .96)), cortes=(.25, .7)):
    """Iluminação em faixas."""
    d = (n * l).sum(-1)
    return np.array(cores)[np.digitize(d, cortes)]


def gooch(n, l, cor=(.8, .8, .8)):
    """Tom frio na sombra e quente na luz (Gooch e outros, 1998)."""
    k = (1 + (n * l).sum(-1, keepdims=True)) / 2
    frio, quente = np.array([0, .08, .35]) + .3 * np.array(cor), np.array([.3, .22, 0]) + .8 * np.array(cor)
    return np.clip(k * quente + (1 - k) * frio, 0, 1)


def hachura(tom, direcao, passo=6., L=14):
    """Hachura por LIC: um ruído de listras advectado na direção dada e limiarizado pelo tom."""
    from .textura import ruido, lic
    h = np.nan_to_num(lic(direcao, ruido(tom.shape, mancha=max(1, int(passo // 3))), L))
    posto = np.empty(h.size); posto[np.argsort(h, None)] = np.linspace(0, 1, h.size)
    return np.where(posto.reshape(h.shape) < 1 - tom, 0., 1.)
