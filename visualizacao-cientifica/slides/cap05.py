import numpy as np
from visci import Grade
from visci.iso import marching_cubes, euler, area_volume

# ---- a partir daqui, o que está no slide ----
esfera = lambda x: 1 - np.linalg.norm(x, axis=-1)
for N in (10, 20, 40, 80):
    g = Grade.amostra(esfera, [-1.3]*3, [1.31]*3, [N + 1]*3)
    P, T = marching_cubes(g, 0)
    A, V = area_volume(P, T)
    print(N, len(T), euler(T), 1 - A / (4*np.pi), 1 - V / (4*np.pi/3))
