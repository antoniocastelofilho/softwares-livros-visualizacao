"""Descritores de imagem, som e vídeo: o que transforma mídia em tabela."""
import numpy as np


def histograma_cor(I, k=4):
    """Fração dos pixels em cada um dos k^3 cubos de cor; I tem forma (..., 3), com valores em [0, 1]."""
    c = np.minimum((I.reshape(-1, 3) * k).astype(int), k - 1)
    return np.bincount(c @ [k * k, k, 1], minlength=k**3) / len(c)


def espectrograma(x, taxa, janela=1024, passo=256):
    """Tempos, frequências e potência em dB: Fourier de trechos que se sobrepõem."""
    i = np.arange(0, len(x) - janela + 1, passo)
    T = x[i[:, None] + np.arange(janela)] * np.hanning(janela)
    P = np.abs(np.fft.rfft(T))**2
    dB = 10 * np.log10(P / P.max() + 1e-10).T
    return (i + janela / 2) / taxa, np.fft.rfftfreq(janela, 1 / taxa), dB


def cortes(quadros, limiar=.3):
    """Diferença de cores entre quadros seguidos, de 0 a 1, e onde a cena muda."""
    H = np.array([histograma_cor(q) for q in quadros])
    d = np.abs(np.diff(H, axis=0)).sum(1) / 2
    return d, np.flatnonzero(d > limiar) + 1


def som_de_teste(taxa=8000, dur=6., semente=0):
    """Motor simulado: zumbido de 120 Hz com harmônicos e, depois de 3 s, um assobio que sobe de 1 a 2 kHz."""
    t = np.arange(int(taxa * dur)) / taxa; rng = np.random.default_rng(semente)
    zumbido = sum(np.sin(2 * np.pi * 120 * h * t) / h for h in range(1, 6))
    u = np.maximum(t - 3, 0)
    return zumbido + .15 * (t > 3) * np.sin(2 * np.pi * (1000 * u + 500 / 3 * u**2)) + .05 * rng.normal(size=len(t))


def video_de_teste(cenas=(40, 25, 55, 30), lado=48, semente=0):
    """Vídeo simulado: um disco anda sobre um fundo cuja cor muda a cada cena."""
    rng = np.random.default_rng(semente); y, x = np.mgrid[:lado, :lado] / lado; Q = []
    fundos = [(.15, .35, .65), (.85, .8, .6), (.2, .5, .3), (.8, .4, .1)]
    for n, f in zip(cenas, fundos):
        for s in np.linspace(.2, .8, n):
            I = np.ones((lado, lado, 3)) * f
            I[(x - s)**2 + (y - .5)**2 < .03] = (.95, .95, .95)
            Q.append((I + rng.normal(0, .02, I.shape)).clip(0, 1))
    return np.array(Q)
