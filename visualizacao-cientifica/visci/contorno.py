"""Isolinhas de campos no plano."""
import numpy as np
from .cor import interpola


def _pontos(g, i, j, e, c):
    """Ponto de valor c na aresta e = 0 (baixo), 1 (direita), 2 (cima), 3 (esquerda) da célula (i, j)."""
    A = np.array([[0, 0], [1, 0], [0, 1], [0, 0]])[e]      # sempre do índice menor ao maior,
    B = np.array([[1, 0], [1, 1], [1, 1], [0, 1]])[e]      # para vizinhos calcularem o mesmo ponto
    ij = np.column_stack([i, j])
    fa, fb = g.f[tuple((ij + A).T)], g.f[tuple((ij + B).T)]
    t = ((c - fa) / (fb - fa))[:, None]
    return g.o + g.h * (ij + A + t * (B - A))


def marching_squares(g, c, decide=True):
    """Segmentos (m, 2, 2) da isolinha g = c, com os valores maiores à esquerda.
    decide=False separa sempre os cantos positivos nas células ambíguas."""
    s = g.f > c
    v = [s[:-1, :-1], s[1:, :-1], s[1:, 1:], s[:-1, 1:]]   # cantos em sentido anti-horário
    caso = sum(q.astype(int) << k for k, q in enumerate(v))
    f = g.f - c
    f0, f1, f2, f3 = f[:-1, :-1], f[1:, :-1], f[1:, 1:], f[:-1, 1:]
    sela = f0 * f2 - f1 * f3                               # sinal do valor na sela (vezes o denominador)
    saida = []
    for k in range(1, 15):
        i, j = np.nonzero(caso == k)
        if not len(i):
            continue
        pos = [k >> q & 1 for q in range(4)]
        entra = [q for q in range(4) if not pos[q] and pos[(q + 1) % 4]]
        sai = [q for q in range(4) if pos[q] and not pos[(q + 1) % 4]]
        if len(entra) == 1:
            grupos = [(slice(None), [(sai[0], entra[0])])]
        else:                                              # casos 5 e 10
            separa = [((e + 1) % 4, e) for e in entra]     # contorna cada canto positivo
            junta = [((e - 1) % 4, e) for e in entra]      # contorna cada canto negativo
            d = f0 + f2 - f1 - f3
            une = (sela / np.where(d == 0, 1, d))[i, j] > 0 if decide else np.zeros(len(i), bool)
            grupos = [(~une, separa), (une, junta)]
        for m, pares in grupos:
            for a, b in pares:
                saida.append(np.stack([_pontos(g, i[m], j[m], a, c), _pontos(g, i[m], j[m], b, c)], 1))
    return np.concatenate(saida) if saida else np.zeros((0, 2, 2))


def encadeia(seg):
    """Une os segmentos orientados em polilinhas."""
    chave = lambda p: (round(p[0], 10), round(p[1], 10))
    prox = {chave(a): (a, b) for a, b in seg}
    chegada = {chave(b) for _, b in seg}
    linhas = []
    for k in [k for k in prox if k not in chegada] + list(prox):   # abertas primeiro
        if k not in prox:
            continue
        a, b = prox.pop(k)
        l = [a, b]
        while chave(l[-1]) in prox:
            l.append(prox.pop(chave(l[-1]))[1])
        linhas.append(np.array(l))
    return linhas


def marching_triangles(P, T, f, c):
    """Segmentos da isolinha f = c em uma malha de triângulos; não há casos ambíguos."""
    F = f[T] - c
    s = F > 0
    m = s.any(1) & ~s.all(1)
    T, F, s = T[m], F[m], s[m]
    so = np.where(s.sum(1) == 1, s.argmax(1), (~s).argmax(1))      # o canto isolado
    l = np.arange(len(T))
    pts = []
    for d in (1, 2):
        o = (so + d) % 3
        t = F[l, so] / (F[l, so] - F[l, o])
        pts.append(P[T[l, so]] + t[:, None] * (P[T[l, o]] - P[T[l, so]]))
    return np.stack(pts, 1)


def relevo(g, escala=1.):
    """Superfície z = escala*f(x, y) como malha de triângulos."""
    nx, ny = g.n
    X = g.pontos().reshape(-1, 2)
    i = np.arange(nx * ny).reshape(nx, ny)
    a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
    return np.column_stack([X, escala * g.f.ravel()]), np.vstack([np.c_[a, b, c], np.c_[a, c, d]])
