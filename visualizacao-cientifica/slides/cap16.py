import numpy as np
from visci import Grade
from visci.iso import marching_cubes, euler

# ---- a partir daqui, o que está no slide ----
def erro(n):
    f = lambda x: 1 - np.linalg.norm(x, axis=-1)
    g = Grade.amostra(f, [-1.3]*3, [1.31]*3, [n]*3)
    P, T = marching_cubes(g, 0)
    assert euler(T) == (2, 0)
    return abs(np.linalg.norm(P, axis=1) - 1).max()

E = np.array([erro(n) for n in (11, 21, 41, 81)])
print(E, np.log2(E[:-1] / E[1:]))
