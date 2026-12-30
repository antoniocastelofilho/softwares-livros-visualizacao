"""Visualização densa de campos no plano: LIC e advecção de imagens."""
import numpy as np
from scipy.ndimage import map_coordinates, zoom


def ruido(n, semente=0, mancha=1):
    """Ruído branco n[0] x n[1], com manchas de 'mancha' pixels."""
    r = np.random.default_rng(semente).random((-(-n[0] // mancha), -(-n[1] // mancha)))
    return np.kron(r, np.ones((mancha, mancha)))[:n[0], :n[1]]


def direcoes(v, a, b, n):
    """Campo v amostrado em n = (nx, ny) pixels de [a, b], em pixels por unidade de tempo."""
    a, b, n = map(np.array, (a, b, n))
    X = a + (b - a) * (np.stack(np.indices(n), -1) + .5) / n
    return v(X) * n / (b - a)


def lic(V, tex, L=15, h=.5, fase=None):
    """Integral de convolução: média da textura ao longo da linha de corrente de cada pixel,
    L pixels para cada lado. fase, em [0, 1), usa um núcleo periódico para animação."""
    m = np.linalg.norm(V, axis=-1, keepdims=True)
    D = np.moveaxis(V / np.maximum(m, 1e-12), -1, 0)
    dir = lambda x: np.stack([map_coordinates(D[e], x, order=1, mode="nearest") for e in (0, 1)])
    K = lambda s: 1. if fase is None else (1 + np.cos(np.pi * s / L)) * (1 + np.cos(2 * np.pi * (2 * s / L - fase)))
    x0 = np.indices(tex.shape).astype(float)
    soma, peso = K(0.) * tex, K(0.)
    for sinal in (1, -1):
        x = x0
        for k in range(1, int(L / h) + 1):
            x = x + sinal * h * dir(x + sinal * h/2 * dir(x))      # ponto médio, em comprimento de arco
            w = K(sinal * k * h)
            soma = soma + w * map_coordinates(tex, x, order=1, mode="mirror"); peso += w
    return soma / peso


def contraste(I, corte=2.):
    """Leva a média a 0,5 e 'corte' desvios padrão aos extremos."""
    return np.clip(.5 + (I - I.mean()) / (2 * corte * I.std()), 0, 1)


def ibfv(V, passos=60, alfa=.08, dt=1., semente=0, escala=2):
    """Advecção de imagens (van Wijk): a cada passo, desloca a imagem e mistura ruído novo.
    V em pixels por unidade de tempo; pode ser uma função do passo."""
    n = (V(0) if callable(V) else V).shape[:2]
    x0 = np.indices(n).astype(float)
    r = zoom(np.random.default_rng(semente).random([-(-k // escala) for k in n]), escala, order=0)[:n[0], :n[1]]
    fase = zoom(np.random.default_rng(semente + 1).random([-(-k // escala) for k in n]), escala, order=0)[:n[0], :n[1]]
    I = np.full(n, .5)
    for k in range(passos):
        U = V(k) if callable(V) else V
        I = map_coordinates(I, x0 - dt * np.moveaxis(U, -1, 0), order=1, mode="nearest")
        g = ((fase + k / 16) % 1 < .5).astype(float) * .5 + r * .5     # cada mancha pisca
        I = (1 - alfa) * I + alfa * g
    return I
