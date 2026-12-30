"""Grades, interpolação, derivadas e gravação em VTK."""
import numpy as np


class Grade:
    """Grade uniforme em 2 ou 3 dimensões; dados[i, j, k, ...] está em origem + passo*(i, j, k)."""
    def __init__(self, origem, passo, dados):
        self.o, self.h = np.array(origem, float), np.array(passo, float)
        self.f, self.d = np.asarray(dados), len(self.o)
        self.n = np.array(self.f.shape[:self.d])

    @classmethod
    def amostra(cls, f, a, b, n):
        """Amostra a função f em n pontos por eixo na caixa de cantos a e b."""
        eixos = [np.linspace(*t) for t in zip(a, b, n)]
        X = np.stack(np.meshgrid(*eixos, indexing="ij"), -1)
        return cls(a, [e[1] - e[0] for e in eixos], f(X))

    def pontos(self):
        return self.o + self.h * np.stack(np.indices(self.n), -1)

    def dentro(self, x):
        u = (np.asarray(x) - self.o) / self.h
        return np.all((u >= 0) & (u <= self.n - 1), -1)

    def __call__(self, x):
        """Interpolação multilinear; pontos de fora recebem o valor do bordo."""
        u = np.clip((np.asarray(x, float) - self.o) / self.h, 0, self.n - 1)
        i = np.minimum(u.astype(int), self.n - 2)
        u = u - i
        s = 0.
        for c in np.ndindex(*[2] * self.d):                    # os 2^d cantos da célula
            peso = np.prod(np.where(c, u, 1 - u), -1)
            v = self.f[tuple(np.moveaxis(i + c, -1, 0))]
            s = s + peso.reshape(peso.shape + (1,) * (v.ndim - peso.ndim)) * v
        return s

    def gradiente(self):
        """Grade com as derivadas no último eixo (diferenças centradas; laterais no bordo)."""
        g = np.gradient(self.f, *self.h, axis=tuple(range(self.d)), edge_order=2)
        return Grade(self.o, self.h, np.stack(g, -1))


def cubica(g, x):
    """Convolução cúbica (Catmull-Rom) separável em uma grade escalar."""
    u = np.clip((np.asarray(x, float) - g.o) / g.h, 0, g.n - 1)
    i = np.minimum(u.astype(int), g.n - 2)
    t = u - i
    w = .5 * np.stack([-t + 2*t**2 - t**3, 2 - 5*t**2 + 3*t**3, t + 4*t**2 - 3*t**3, -t**2 + t**3])
    s = 0.
    for c in np.ndindex(*[4] * g.d):
        j = np.clip(i + np.array(c) - 1, 0, g.n - 1)
        s = s + np.prod([w[c[e], ..., e] for e in range(g.d)], 0) * g.f[tuple(np.moveaxis(j, -1, 0))]
    return s


def baricentricas(tri, x):
    """Coordenadas baricêntricas de x (m, d) nos simplexos tri (m, d+1, d)."""
    A = np.moveaxis(tri[:, 1:] - tri[:, :1], 1, 2)
    l = np.linalg.solve(A, (x - tri[:, 0])[..., None])[..., 0]
    return np.column_stack([1 - l.sum(1), l])


def gradiente_triangulos(P, T, f):
    """Gradiente, constante por triângulo, do interpolante linear."""
    A = P[T[:, 1:]] - P[T[:, :1]]
    return np.linalg.solve(A, (f[T[:, 1:]] - f[T[:, :1]])[..., None])[..., 0]


def inverte_bilinear(Q, x, it=20, tol=1e-12):
    """Coordenadas (u, v) de x no quadrilátero Q = (q00, q10, q11, q01), por Newton."""
    a, b, c, d = Q[0], Q[1] - Q[0], Q[3] - Q[0], Q[0] - Q[1] + Q[2] - Q[3]
    p = np.array([.5, .5])
    for _ in range(it):
        r = a + b * p[0] + c * p[1] + d * p[0] * p[1] - x
        if np.abs(r).max() < tol:
            break
        p -= np.linalg.solve(np.column_stack([b + d * p[1], c + d * p[0]]), r)
    return p


def shepard(P, f, x, p=2., k=12):
    """Interpolação de dados espalhados por inverso da distância, com k vizinhos."""
    from scipy.spatial import cKDTree
    d, i = cKDTree(P).query(x, k)
    w = 1 / np.maximum(d, 1e-12)**p
    return (w * f[i]).sum(-1) / w.sum(-1)


def rbf(P, f, x, c=None):
    """Interpolação por placas finas (2D) ou r^3 (3D), com parte linear."""
    from scipy.interpolate import RBFInterpolator
    nucleo = "thin_plate_spline" if P.shape[1] == 2 else "cubic"
    return RBFInterpolator(P, f, kernel=nucleo, smoothing=c or 0.)(x)


def grava_vtk(arq, g, **campos):
    """Grava uma grade uniforme com campos escalares ou vetoriais (formato VTK legado)."""
    n = list(g.n) + [1] * (3 - g.d)
    o, h = list(g.o) + [0.] * (3 - g.d), list(g.h) + [1.] * (3 - g.d)
    with open(arq, "wb") as a:
        esc = lambda s: a.write((s + "\n").encode())
        esc("# vtk DataFile Version 3.0\nvisci\nBINARY\nDATASET STRUCTURED_POINTS")
        esc("DIMENSIONS %d %d %d" % tuple(n))
        esc("ORIGIN %.17g %.17g %.17g" % tuple(o))
        esc("SPACING %.17g %.17g %.17g" % tuple(h))
        esc("POINT_DATA %d" % np.prod(n))
        for nome, f in campos.items():
            vetor = f.ndim > g.d
            f = f.reshape(-1, order="F") if not vetor else np.column_stack(
                [f[..., e].reshape(-1, order="F") if e < f.shape[-1] else np.zeros(np.prod(n)) for e in range(3)])
            esc(f"VECTORS {nome} float" if vetor else f"SCALARS {nome} float 1\nLOOKUP_TABLE default")
            a.write(f.astype(">f4").tobytes()); a.write(b"\n")


def grava_vtk_malha(arq, P, T, **campos):
    """Grava triângulos ou linhas (lista de índices) com campos escalares por vértice, em texto."""
    tipo = "POLYGONS" if len(T[0]) == 3 and isinstance(T, np.ndarray) else "LINES"
    with open(arq, "w") as a:
        a.write(f"# vtk DataFile Version 3.0\nvisci\nASCII\nDATASET POLYDATA\nPOINTS {len(P)} double\n")
        np.savetxt(a, P, fmt="%.17g")
        a.write(f"{tipo} {len(T)} {sum(len(t) + 1 for t in T)}\n")
        a.writelines(" ".join(map(str, [len(t), *t])) + "\n" for t in T)
        if campos:
            a.write(f"POINT_DATA {len(P)}\n")
        for nome, f in campos.items():
            a.write(f"SCALARS {nome} double 1\nLOOKUP_TABLE default\n")
            np.savetxt(a, f, fmt="%.9g")
