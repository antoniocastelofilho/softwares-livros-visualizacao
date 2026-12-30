"""Dados reais usados nos estudos de caso. Fontes e licenças em dados/LEIAME.md."""
import pathlib
import numpy as np
from .grades import Grade

PASTA = pathlib.Path(__file__).resolve().parents[1] / "dados"
CENTRO = np.array([-46.25, -29.25])      # longitude e latitude da origem das coordenadas do Catarina


def joelho(k=1):
    """Tomografia de um joelho (Visible Human), em unidades Hounsfield e milímetros. x vai da direita
    para a esquerda do corpo, y da frente para trás e z para cima. k > 1 faz a média de k^3 voxels."""
    d = np.load(PASTA / "joelho.npz")
    f, h = d["f"].astype("f4"), d["h"].astype(float)
    if k > 1:
        n = [m // k for m in f.shape]
        f = f[:n[0]*k, :n[1]*k, :n[2]*k].reshape(n[0], k, n[1], k, n[2], k).mean((1, 3, 5))
    return Grade(h * (k - 1) / 2, h * k, f)


def para_km(lonlat):
    """Longitude e latitude para o plano, em centenas de km a partir de CENTRO."""
    return (np.asarray(lonlat, float) - CENTRO) * 1.112 * [np.cos(np.radians(CENTRO[1])), 1]


def catarina(campo="p", hora=84, nivel=850):
    """Furacão Catarina na reanálise ERA5, com passo de 0,25 grau, no plano de para_km.
    'p': pressão ao nível do mar (hPa), 'hora' horas depois de 24/3/2004, 0 h UTC (0 a 119).
    'vento': (u, v) em m/s no nível de pressão 'nivel', em 27/3/2004, 12 h UTC (hora 84)."""
    d = np.load(PASTA / "catarina.npz")
    if campo == "p":
        f = d["p"][hora] / 20
    else:
        k = list(d["nivel"]).index(nivel)
        f = np.stack([d["u"][..., k], d["v"][..., k]], -1) / 100
    o = para_km([d["lon"][0], d["lat"][0]])
    return Grade(o, para_km(CENTRO + .25), f)


def costa():
    """Linha da costa (Natural Earth, 1:50 milhões) no plano de para_km; NaN separa os trechos."""
    return para_km(np.load(PASTA / "catarina.npz")["costa"])


def rota(minimo=1010.):
    """Posição e valor do mínimo de pressão perto do Catarina, hora a hora: (n, 2) e (n,)."""
    x, X, p = para_km([-38.5, -29.5]), [], []
    for t in range(120):
        g = catarina(hora=t)
        d = np.linalg.norm(g.pontos() - x, axis=-1)
        i = np.unravel_index(np.where(d < 1.5, g.f, np.inf).argmin(), g.f.shape)      # junto do anterior
        if g.f[i] > minimo:
            break
        x = g.pontos()[i]; X.append(x); p.append(g.f[i])
    return np.array(X), np.array(p)
