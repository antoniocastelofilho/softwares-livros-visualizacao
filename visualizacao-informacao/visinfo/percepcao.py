"""Leis psicofísicas e medidas de fidelidade gráfica."""
import numpy as np

# expoentes típicos da lei de Stevens (Stevens, 1975)
EXPOENTES = {"comprimento": 1.0, "área": 0.7, "brilho": 0.5}


def stevens(I, a, k=1.0):
    """Magnitude percebida de um estímulo de intensidade I."""
    return k * np.asarray(I, float)**a


def ajusta_stevens(I, S):
    """Estima (k, a) por mínimos quadrados em escala log-log."""
    a, b = np.polyfit(np.log(I), np.log(S), 1)
    return float(np.exp(b)), float(a)


def niveis_weber(I0, I1, w):
    """Quantos passos de uma diferença mínima perceptível cabem entre I0 e I1."""
    return int(np.log(I1 / I0) / np.log1p(w))


def fator_mentira(v0, v1, g0, g1):
    """Tufte: efeito no gráfico dividido pelo efeito nos dados."""
    return ((g1 - g0) / g0) / ((v1 - v0) / v0)


def erro_cm(verdadeiro, julgado):
    """Erro de Cleveland e McGill, log2(|julgado - verdadeiro| + 1/8), em pontos percentuais."""
    return np.log2(np.abs(np.asarray(julgado, float) - verdadeiro) + .125)


def pixels(angulo_min, distancia_cm, ppi):
    """Pixels cobertos por um ângulo visual em minutos de arco."""
    cm = 2 * distancia_cm * np.tan(np.radians(angulo_min / 60) / 2)
    return cm / 2.54 * ppi
