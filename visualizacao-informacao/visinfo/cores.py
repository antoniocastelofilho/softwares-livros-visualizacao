"""Espaços de cor, contraste, daltonismo e construção de escalas de cores e paletas."""
import numpy as np

M_XYZ = np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750], [.0193339, .1191920, .9503041]])
BRANCO = M_XYZ.sum(1)


def lineariza(c):
    """sRGB em [0, 1] para luz linear."""
    c = np.asarray(c, float)
    return np.where(c <= .04045, c / 12.92, ((np.maximum(c, 0) + .055) / 1.055)**2.4)


def codifica(l):
    """Luz linear para sRGB."""
    l = np.asarray(l, float)
    return np.where(l <= .0031308, 12.92 * l, 1.055 * np.maximum(l, 1e-12)**(1 / 2.4) - .055)


def rgb_lab(c):
    """sRGB para CIELAB (branco D65)."""
    t = lineariza(c) @ M_XYZ.T / BRANCO
    f = np.where(t > (6/29)**3, np.cbrt(t), t / (3 * (6/29)**2) + 4/29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab_rgb(lab):
    """CIELAB para sRGB, sem corte: valores fora de [0, 1] estão fora do gamut."""
    L, a, b = np.moveaxis(np.asarray(lab, float), -1, 0)
    y = (L + 16) / 116
    f = np.stack([y + a / 500, y, y - b / 200], -1)
    t = np.where(f > 6/29, f**3, 3 * (6/29)**2 * (f - 4/29))
    return codifica((t * BRANCO) @ np.linalg.inv(M_XYZ).T)


def lch_rgb(L, C, h):
    """Luminosidade, croma e matiz (graus) para sRGB, reduzindo o croma até caber no gamut."""
    L, C, h = np.broadcast_arrays(*(np.asarray(v, float) for v in (L, C, h)))
    C, r = C.copy(), np.radians(h)
    for _ in range(200):
        rgb = lab_rgb(np.stack([L, C * np.cos(r), C * np.sin(r)], -1))
        fora = (rgb < -1e-4).any(-1) | (rgb > 1 + 1e-4).any(-1)
        if not fora.any():
            break
        C = np.where(fora, C * .98, C)
    return rgb.clip(0, 1)


def delta_e(c1, c2):
    """Diferença de cor CIE76: distância euclidiana em CIELAB."""
    return np.linalg.norm(rgb_lab(c1) - rgb_lab(c2), axis=-1)


def contraste(c1, c2):
    """Razão de contraste da WCAG, de 1 a 21."""
    y = np.sort([lineariza(c) @ M_XYZ[1] for c in (c1, c2)])
    return float((y[1] + .05) / (y[0] + .05))


# matrizes de Machado, Oliveira e Fernandes (2009), severidade 1
DALTONISMO = {
    "protan": [[.152286, 1.052583, -.204868], [.114503, .786281, .099216], [-.003882, -.048116, 1.051998]],
    "deutan": [[.367322, .860646, -.227968], [.280085, .672501, .047413], [-.011820, .042940, .968881]],
    "tritan": [[1.255528, -.076749, -.178779], [-.078411, .930809, .147602], [.004733, .691367, .303900]]}


def simula(c, tipo):
    """Como a cor c aparece para quem tem a deficiência dada."""
    return codifica((lineariza(c) @ np.array(DALTONISMO[tipo]).T).clip(0, 1))


def uniforme(escala, n):
    """Reamostra a escala com passos iguais de diferença de cor."""
    s = np.concatenate([[0], np.cumsum(passos(escala))])
    x = np.interp(np.linspace(0, s[-1], n), s, np.arange(len(escala)))
    return np.stack([np.interp(x, np.arange(len(escala)), escala[:, k]) for k in range(3)], -1)


def arco_iris(n=256):
    """O arco-íris tradicional (jet), para comparação."""
    t = np.linspace(0, 1, n)
    return np.stack([np.clip(1.5 - abs(4 * t - c), 0, 1) for c in (3, 2, 1)], -1)


def sequencial(n=256, h=(265, 95), L=(22, 95), C=(35, 30)):
    """Escala de luminosidade crescente, com matiz e croma variando suavemente, em passos uniformes."""
    t = np.linspace(0, 1, 512)
    croma = C[0] + (C[1] - C[0]) * t + 25 * np.sin(np.pi * t)
    return uniforme(lch_rgb(L[0] + (L[1] - L[0]) * t, croma, h[0] + (h[1] - h[0]) * t), n)


def divergente(n=255, h=(255, 45), L=(35, 96), C=55):
    """Duas rampas de matizes opostos que se encontram em um centro claro e neutro."""
    t = np.linspace(-1, 1, n)
    a = np.abs(t)
    return lch_rgb(L[1] + (L[0] - L[1]) * a, C * a**.8, np.where(t < 0, h[0], h[1]))


def categorica(n, visao=("normal", "deutan", "protan"), L=(38, 80), inicio=(.12, .37, .66)):
    """Escolha gulosa: cada cor nova maximiza a menor diferença às anteriores, em todas as visões."""
    g = np.stack(np.meshgrid(np.arange(L[0], L[1] + 1, 6), np.arange(30, 80, 12), np.arange(0, 360, 10)), -1).reshape(-1, 3)
    r = np.radians(g[:, 2])
    lab = np.column_stack([g[:, 0], g[:, 1] * np.cos(r), g[:, 1] * np.sin(r)])
    rgb = lab_rgb(lab)
    rgb = rgb[((rgb >= 0) & (rgb <= 1)).all(1)]
    ve = lambda c: np.stack([rgb_lab(c if v == "normal" else simula(c, v)) for v in visao])
    cand, cores = ve(rgb), [np.array(inicio)]
    d = np.full(len(rgb), np.inf)
    while len(cores) < n:
        nova = ve(cores[-1])
        d = np.minimum(d, np.linalg.norm(cand - nova[:, None], axis=2).min(0))
        cores.append(rgb[d.argmax()])
    return np.array(cores)


def passos(escala):
    """Diferença de cor entre vizinhos: constante em uma escala uniforme."""
    return delta_e(escala[:-1], escala[1:])


def interpola(escala, t):
    """Cor da escala para t em [0, 1]."""
    x = np.clip(t, 0, 1) * (len(escala) - 1)
    return np.stack([np.interp(x, np.arange(len(escala)), escala[:, k]) for k in range(3)], -1)
