"""Séries temporais: suavização, decomposição, redução e proporção do gráfico."""
import numpy as np


def media_movel(y, k):
    """Média móvel centrada de janela ímpar k; as bordas usam a janela disponível."""
    y = np.asarray(y, float); m = k // 2
    s = np.concatenate([[0], np.cumsum(y)])
    i = np.arange(len(y)); a, b = np.maximum(i - m, 0), np.minimum(i + m + 1, len(y))
    return (s[b] - s[a]) / (b - a)


def decompoe(y, periodo):
    """Decomposição aditiva clássica: tendência, sazonalidade e resto."""
    y = np.asarray(y, float)
    tend = media_movel(y, periodo + 1 - periodo % 2)
    saz = np.array([(y - tend)[i::periodo].mean() for i in range(periodo)])
    saz -= saz.mean()
    s = np.resize(saz, len(y))
    return tend, s, y - tend - s


def lttb(x, y, m):
    """Largest Triangle Three Buckets (Steinarsson, 2013): índices de m pontos que mantêm a forma."""
    n = len(x)
    lim = np.linspace(1, n - 1, m - 1).astype(int)       # fronteiras das m - 2 cestas
    escolhidos, a = [0], 0
    for k in range(m - 2):
        i0, i1 = lim[k], lim[k + 1]
        j1 = lim[k + 2] if k + 2 < len(lim) else n
        cx, cy = x[i1:j1].mean(), y[i1:j1].mean()        # centro da cesta seguinte
        area = np.abs((x[a] - cx) * (y[i0:i1] - y[a]) - (x[a] - x[i0:i1]) * (cy - y[a]))
        a = i0 + int(area.argmax())
        escolhidos.append(a)
    return np.array(escolhidos + [n - 1])


def minmax_por_pixel(y, largura):
    """Mínimo e máximo de cada coluna de pixels."""
    partes = np.array_split(np.asarray(y, float), largura)
    return np.array([(p.min(), p.max()) for p in partes])


def proporcao_45(x, y):
    """Razão altura/largura que leva a inclinação mediana a 45 graus (Cleveland)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    s = np.abs(np.diff(y) / np.diff(x)); s = s[s > 0]
    return float((np.ptp(y) / np.ptp(x)) / np.median(s))


def horizonte(y, faixas):
    """Dobra uma série não negativa em camadas de mesma altura, para um gráfico de horizonte."""
    h = np.max(y) / faixas
    return np.array([np.clip(y - k * h, 0, h) / h for k in range(faixas)])


def autocorrelacao(y, atraso):
    z = np.asarray(y, float) - np.mean(y)
    return float((z[atraso:] * z[:len(z) - atraso]).sum() / (z**2).sum())
