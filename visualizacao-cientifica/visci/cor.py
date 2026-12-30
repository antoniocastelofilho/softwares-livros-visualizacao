"""Espaços de cor e mapas de cores."""
import numpy as np

M = np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750], [.0193339, .1191920, .9503041]])
BRANCO = M.sum(1)


def linear(s):
    """sRGB em [0, 1] para intensidade linear."""
    s = np.asarray(s, float)
    return np.where(s <= .04045, s / 12.92, ((np.maximum(s, 0) + .055) / 1.055)**2.4)


def srgb(l):
    """Intensidade linear para sRGB, com corte em [0, 1]."""
    l = np.clip(l, 0, 1)
    return np.where(l <= .0031308, 12.92 * l, 1.055 * l**(1 / 2.4) - .055)


def lab(s):
    """sRGB para CIELAB (branco D65)."""
    t = linear(s) @ M.T / BRANCO
    d = 6 / 29
    f = np.where(t > d**3, np.cbrt(t), t / (3 * d**2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def de_lab(L):
    """CIELAB para sRGB. Cores fora da gama são cortadas."""
    y = (L[..., 0] + 16) / 116
    f = np.stack([y + L[..., 1] / 500, y, y - L[..., 2] / 200], -1)
    d = 6 / 29
    t = np.where(f > d, f**3, 3 * d**2 * (f - 4 / 29))
    return srgb((t * BRANCO) @ np.linalg.inv(M).T)


def interpola(t, nos):
    """Mapa linear por partes: t em [0, 1], nós igualmente espaçados."""
    nos = np.asarray(nos, float)
    x = np.linspace(0, 1, len(nos))
    return np.stack([np.interp(np.clip(t, 0, 1), x, nos[:, e]) for e in range(nos.shape[1])], -1)


def uniforme(nos, n=256):
    """Tabela de n cores que percorre os nós (em Lab) com velocidade perceptual constante."""
    x = np.linspace(0, 1, 4000)
    c = interpola(x, nos)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    return de_lab(interpola(np.interp(np.linspace(0, s[-1], n), s, x), nos))


# Mapas do livro, em nós Lab
SEQ = uniforme([[16, 18, -40], [38, 2, -38], [58, -26, -8], [76, -26, 40], [94, -4, 52]])
DIV = uniforme([[30, 14, -46], [58, -4, -34], [92, 0, 0], [58, 40, 32], [32, 48, 34]])


def arco_iris(t):
    """O mapa arco-íris tradicional (jet)."""
    t = np.clip(np.asarray(t, float), 0, 1)
    return np.stack([np.clip(1.5 - abs(4 * t - c), 0, 1) for c in (3, 2, 1)], -1)


def aplica(f, tabela, a=None, b=None):
    """Transforma valores em cores por uma tabela; a e b são os extremos da escala."""
    a = np.nanmin(f) if a is None else a
    b = np.nanmax(f) if b is None else b
    return interpola((np.asarray(f) - a) / (b - a), tabela)


def velocidade(tabela):
    """Diferença perceptual (Delta E de 1976) entre cores consecutivas, por unidade da escala."""
    return np.linalg.norm(np.diff(lab(tabela), axis=0), axis=1) * (len(tabela) - 1)


def deuteranopia(s):
    """Simulação aproximada da ausência de cones M (Machado et al., severidade 1)."""
    A = np.array([[.367322, .860646, -.227968], [.280085, .672501, .047413], [-.011820, .042940, .968881]])
    return srgb(linear(s) @ A.T)
