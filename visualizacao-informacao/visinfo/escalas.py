"""Escalas: do valor ao pixel, e as marcas dos eixos."""
import math
import numpy as np


def linear(dominio, imagem):
    (a, b), (c, d) = dominio, imagem
    return lambda x: c + (np.asarray(x, float) - a) / (b - a) * (d - c)


def logaritmica(dominio, imagem):
    f = linear(np.log10(dominio), imagem)
    return lambda x: f(np.log10(x))


def simlog(dominio, imagem, c=1.0):
    """Quase linear perto de zero e logarítmica longe; aceita negativos."""
    g = lambda x: np.sign(x) * np.log1p(np.abs(np.asarray(x, float)) / c)
    f = linear(g(np.array(dominio)), imagem)
    return lambda x: f(g(x))


def bonito(x, arredonda):
    """Número da forma 1, 2 ou 5 vezes potência de 10, próximo de x (Heckbert, 1990)."""
    e = math.floor(math.log10(x))
    f = x / 10**e
    if arredonda:
        n = 1 if f < 1.5 else 2 if f < 3 else 5 if f < 7 else 10
    else:
        n = 1 if f <= 1 else 2 if f <= 2 else 5 if f <= 5 else 10
    return n * 10.0**e


def marcas(a, b, n=5):
    """Marcas de eixo em números redondos que cobrem [a, b]."""
    passo = bonito(bonito(b - a, False) / (n - 1), True)
    i, j = math.floor(a / passo + 1e-9), math.ceil(b / passo - 1e-9)
    casas = max(0, -math.floor(math.log10(passo)))
    return [round(k * passo, casas) for k in range(i, j + 1)]


def sqrt_area(dominio_max, raio_max):
    """Raio de um círculo cuja ÁREA é proporcional ao valor."""
    return lambda x: raio_max * np.sqrt(np.asarray(x, float) / dominio_max)
