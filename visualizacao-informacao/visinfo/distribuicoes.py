"""Uma e duas variáveis: histograma, densidade, caixa e regressão local."""
import numpy as np


def num_classes(x, regra="fd"):
    """Número de classes pelas regras de Sturges, Scott ou Freedman e Diaconis."""
    x = np.asarray(x, float); n = len(x)
    if regra == "sturges":
        return int(np.ceil(np.log2(n))) + 1
    if regra == "scott":
        h = 3.49 * x.std(ddof=1) * n**(-1/3)
    else:
        q1, q3 = np.quantile(x, [.25, .75]); h = 2 * (q3 - q1) * n**(-1/3)
    return int(np.ceil((x.max() - x.min()) / h))


def silverman(x):
    q1, q3 = np.quantile(x, [.25, .75])
    return .9 * min(np.std(x, ddof=1), (q3 - q1) / 1.34) * len(x)**(-.2)


def kde(x, grade, h=None):
    """Estimativa de densidade com núcleo gaussiano de largura h."""
    x = np.asarray(x, float); h = h or silverman(x)
    u = (np.asarray(grade, float)[:, None] - x) / h
    return np.exp(-u**2 / 2).sum(1) / (len(x) * h * np.sqrt(2 * np.pi))


def caixa(x):
    """Resumo do boxplot de Tukey: quartis, bigodes e pontos fora deles."""
    x = np.sort(np.asarray(x, float))
    q1, q2, q3 = np.quantile(x, [.25, .5, .75])
    dentro = x[(x >= q1 - 1.5 * (q3 - q1)) & (x <= q3 + 1.5 * (q3 - q1))]
    return {"q1": q1, "mediana": q2, "q3": q3, "bigodes": (dentro[0], dentro[-1]),
            "fora": x[(x < dentro[0]) | (x > dentro[-1])]}


def ecdf(x):
    x = np.sort(x)
    return x, np.arange(1, len(x) + 1) / len(x)


def loess(x, y, grade, alfa=.5, robusto=2):
    """Regressão local linear com pesos tricúbicos e iterações robustas (Cleveland, 1979)."""
    x, y, grade = (np.asarray(v, float) for v in (x, y, grade))
    k = max(3, int(np.ceil(alfa * len(x))))
    g = np.ones(len(x))

    def ajusta(x0):
        d = np.abs(x - x0); h = max(np.partition(d, k - 1)[k - 1], 1e-12)
        w = g * (1 - np.minimum(d / h, 1)**3)**3
        xm, ym = np.average(x, weights=w), np.average(y, weights=w)
        var = (w * (x - xm)**2).sum()
        b = (w * (x - xm) * (y - ym)).sum() / var if var > 1e-12 else 0.
        return ym + b * (x0 - xm)

    for _ in range(robusto):
        r = np.abs(y - np.array([ajusta(v) for v in x]))
        g = (1 - np.minimum(r / (6 * np.median(r) + 1e-12), 1)**2)**2 + 1e-9
    return np.array([ajusta(v) for v in grade])


def hexagonos(x, y, r):
    """Conta pontos em uma malha de hexágonos de raio r; devolve centros e contagens."""
    dx, dy = r * 3**.5, r * 1.5
    P = np.column_stack([x, y])
    a = np.round(P / [dx, 2 * dy]) * [dx, 2 * dy]                       # duas redes retangulares
    b = (np.floor(P / [dx, 2 * dy]) + .5) * [dx, 2 * dy]
    perto = ((P - a)**2).sum(1) <= ((P - b)**2).sum(1)
    C, n = np.unique(np.where(perto[:, None], a, b).round(9), axis=0, return_counts=True)
    return C, n
