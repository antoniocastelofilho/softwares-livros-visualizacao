import numpy as np
from visci.grades import Grade
from visci.iso import marching_cubes, euler
from visci.imagem import normais

def erros(n):
    f = lambda x: 1 - np.linalg.norm(x, axis=-1)
    g = Grade.amostra(f, [-1.3]*3, [1.31]*3, [n]*3)
    P, T = marching_cubes(g, 0)
    N = P / np.linalg.norm(P, axis=1)[:, None]
    ang = lambda A: np.degrees(np.arccos(np.clip((A * N).sum(1), -1, 1))).max()
    G = -g.gradiente()(P); G /= np.linalg.norm(G, axis=1)[:, None]
    face = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    ok = np.linalg.norm(face, axis=1) > 1e-12
    M = P[T].mean(1)[ok]; nf = face[ok] / np.linalg.norm(face[ok], axis=1)[:, None]
    ef = np.degrees(np.arccos(np.clip((nf * M).sum(1) / np.linalg.norm(M, axis=1), -1, 1))).max()
    assert euler(T) == (2, 0)
    return abs(np.linalg.norm(P, axis=1) - 1).max(), ef, ang(normais(P, T)), ang(G)

E = np.array([erros(n) for n in (11, 21, 41, 81)])
print(np.array2string(E, formatter={"float": "{:.5f}".format}))
# [[0.00634 8.01589 10.79793 0.67781]
#  [0.00210 4.45320 6.03903 0.19441]
#  [0.00053 2.50230 3.19513 0.05304]
#  [0.00013 1.22728 1.60609 0.01333]]
print(np.log2(E[:-1] / E[1:]).round(2))
# [[1.6  0.85 0.84 1.8 ]
#  [1.99 0.83 0.92 1.87]
#  [1.99 1.03 0.99 1.99]]
