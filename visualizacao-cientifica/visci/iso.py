"""Isossuperfícies: Marching Cubes com tabela calculada e estruturas de aceleração."""
from functools import lru_cache
import numpy as np

# O canto c da célula tem deslocamento (c&1, c>>1&1, c>>2&1).
CANTO = np.array([[c & 1, c >> 1 & 1, c >> 2 & 1] for c in range(8)])
ARESTAS = [(a, a | 1 << e) for e in range(3) for a in range(8) if not a >> e & 1]
NUM = {frozenset(e): k for k, e in enumerate(ARESTAS)}
# Cantos de cada face em sentido anti-horário para quem olha de fora.
FACES = [(0, 4, 6, 2), (1, 3, 7, 5), (0, 1, 5, 4), (2, 6, 7, 3), (0, 2, 3, 1), (4, 5, 7, 6)]


@lru_cache(None)
def lacos(caso, une=0):
    """Polígonos da célula, como ciclos de arestas. O bit c de caso diz se o canto c é positivo;
    o bit k de une diz se os cantos positivos da face ambígua k se ligam por dentro dela."""
    pos = lambda c: caso >> c & 1
    prox = {}
    for k, F in enumerate(FACES):
        ar = [NUM[frozenset((F[i], F[(i + 1) % 4]))] for i in range(4)]
        entra = [i for i in range(4) if not pos(F[i]) and pos(F[(i + 1) % 4])]
        sai = [i for i in range(4) if pos(F[i]) and not pos(F[(i + 1) % 4])]
        for i in entra:                      # cada entrada se liga a uma saída
            passo = -1 if len(entra) == 2 and une >> k & 1 else 1
            j = (i + passo) % 4
            while j not in sai:
                j = (j + passo) % 4
            prox[ar[i]] = ar[j]
    ciclos = []
    while prox:
        a, b = prox.popitem()
        c = [a]
        while b != a:
            c.append(b); b = prox.pop(b)
        ciclos.append(c)
    return ciclos


@lru_cache(None)
def triangulos_do_caso(caso, une=0):
    """Tabela do Marching Cubes: triângulos como trios de arestas. O número 12 indica o centro do
    polígono 'longo', usado quando não há triangulação sem diagonais nas faces do cubo."""
    na_face = lambda a, b: any(set(ARESTAS[a]) | set(ARESTAS[b]) <= set(F) for F in FACES)
    T, longo = [], []
    for c in lacos(caso, une):
        @lru_cache(None)
        def melhor(i, j):                    # triangula c[i..j] com o mínimo de diagonais nas faces
            if j - i < 2:
                return 0, ()
            op = []
            for k in range(i + 1, j):
                (p, A), (q, B) = melhor(i, k), melhor(k, j)
                p += (k - i > 1 and na_face(c[i], c[k])) + (j - k > 1 and na_face(c[k], c[j]))
                op.append((p + q, A + ((c[i], c[k], c[j]),) + B))
            return min(op, key=lambda o: o[0])
        custo, S = melhor(0, len(c) - 1)
        if custo:                            # só com faces unidas, e no máximo uma vez por célula
            longo, S = c, [(12, a, b) for a, b in zip(c, c[1:] + c[:1])]
        T += S
    return np.array(T, int).reshape(-1, 3), longo


def faces_unidas(F):
    """Decisor assintótico: para cada célula, com cantos F (m, 8), bits das faces que se unem."""
    une = np.zeros(len(F), int)
    for k, (a, b, c, d) in enumerate(FACES):
        fa, fb, fc, fd = F[:, a], F[:, b], F[:, c], F[:, d]
        amb = (fa > 0) & (fc > 0) & (fb <= 0) & (fd <= 0) | (fa <= 0) & (fc <= 0) & (fb > 0) & (fd > 0)
        den = fa + fc - fb - fd
        sela = (fa * fc - fb * fd) / np.where(amb, den, 1)
        une |= (amb & (sela > 0)).astype(int) << k
    return une


def marching_cubes(g, c, celulas=None, decide=True):
    """Isossuperfície g = c: vértices P (n, 3) e triângulos T (m, 3), orientados para os valores
    menores. celulas, se dado, é a lista (k, 3) das células a visitar."""
    f = g.f - c
    if celulas is None:
        s = f > 0
        n = sum(s[tuple(slice(o, o + m - 1) for o, m in zip(q, g.n))].astype(np.int8) for q in CANTO)
        celulas = np.argwhere((n > 0) & (n < 8))
    F = np.stack([f[tuple((celulas + q).T)] for q in CANTO], 1)
    caso = ((F > 0) << np.arange(8)).sum(1)
    une = faces_unidas(F) if decide else np.zeros(len(F), int)
    chave, qual = np.unique(caso | une << 8, return_inverse=True)
    ordem = np.argsort(qual, kind="stable")
    partes = np.split(ordem, np.cumsum(np.bincount(qual, minlength=len(chave)))[:-1])
    base, eixo = np.array([a for a, _ in ARESTAS]), np.repeat(np.arange(3), 4)
    total, ids, centros, aneis = 3 * f.size, [], [], []
    for k, m in zip(chave.tolist(), partes):
        t, longo = triangulos_do_caso(k & 255, k >> 8)
        v = celulas[m][:, None] + CANTO[base]                       # canto inferior de cada aresta
        num = np.ravel_multi_index(np.moveaxis(v, -1, 0), g.n) * 3 + eixo      # aresta global
        num = np.column_stack([num, total + np.ravel_multi_index(celulas[m].T, g.n)])
        ids.append(num[:, t].reshape(-1, 3))
        if longo:
            centros.append(num[:, 12]); aneis += list(num[:, longo])
    u, T = np.unique(np.concatenate(ids or [np.zeros((0, 3), int)]), return_inverse=True)
    w = u[u < total]                                               # um vértice por aresta da grade
    a = np.stack(np.unravel_index(w // 3, g.n), 1)
    e = np.eye(3, dtype=int)[w % 3]
    fa, fb = f[tuple(a.T)], f[tuple((a + e).T)]
    P = g.o + g.h * (a + (fa / (fa - fb))[:, None] * e)
    if centros:
        C = np.array([P[np.searchsorted(w, r)].mean(0) for r in aneis])
        P = np.vstack([P, C[np.argsort(np.concatenate(centros))]])
    return P, T.reshape(-1, 3)


def euler(T):
    """V - E + F e número de arestas de bordo; erro se alguma aresta tem mais de dois triângulos."""
    ar = np.sort(T[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
    u, n = np.unique(ar, axis=0, return_counts=True)
    if n.max() > 2:
        raise ValueError("aresta com mais de dois triângulos")
    return len(np.unique(T)) - len(u) + len(T), int((n == 1).sum())


def area_volume(P, T):
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    n = np.cross(b - a, c - a)
    return np.linalg.norm(n, axis=1).sum() / 2, (a * n).sum() / 6


class Blocos:
    """Pirâmide de mínimos e máximos sobre as células de uma grade (uma octree implícita)."""
    def __init__(self, g):
        lo = hi = g.f
        for e in range(3):                                         # extremos por célula
            t = [slice(None)] * 3; q = list(t)
            t[e], q[e] = slice(None, -1), slice(1, None)
            lo, hi = np.minimum(lo[tuple(t)], lo[tuple(q)]), np.maximum(hi[tuple(t)], hi[tuple(q)])
        self.nivel = [(lo, hi)]
        while max(lo.shape) > 1:
            p = [(0, m % 2) for m in lo.shape]
            lo, hi = np.pad(lo, p, "edge"), np.pad(hi, p, "edge")
            s = [x for m in lo.shape for x in (m // 2, 2)]
            lo, hi = lo.reshape(s).min((1, 3, 5)), hi.reshape(s).max((1, 3, 5))
            self.nivel.append((lo, hi))

    def ativas(self, c):
        """Células cortadas por c, descendo da raiz; guarda em self.visitas os nós consultados."""
        cel = np.zeros((1, 3), int); self.visitas = 0
        for lo, hi in reversed(self.nivel):
            cel = cel[np.all(cel < lo.shape, 1)]
            self.visitas += len(cel)
            i = tuple(cel.T)
            cel = cel[(lo[i] <= c) & (hi[i] > c)]
            if lo is not self.nivel[0][0]:
                cel = (2 * cel[:, None] + CANTO).reshape(-1, 3)
        return cel
