import numpy as np
from scipy.ndimage import label
from visci.reais import joelho
from visci.iso import marching_cubes, area_volume

g = joelho()                                  # valores em HU, posições em milímetros
print(g.n, g.f.min(), g.f.max())   # [158 165 180] -1024.0 1568.0
voxel = np.prod(g.h) / 1000                   # em cm^3
for c in (150, 200, 250, 300, 400):           # os quatro maiores pedaços acima de c
    q, n = label(g.f > c)
    print(c, *(np.sort(np.bincount(q.ravel())[1:])[::-1][:4] * voxel).round(1))
# 150 209.8 112.9 11.5 0.3
# 200 155.2 91.4 22.1 9.0
# 250 127.4 73.7 19.9 7.3
# 300 100.7 58.9 17.5 5.7
# 400 63.0 39.1 13.9 3.6
P, T = marching_cubes(g, -300)
print(round(area_volume(P, T)[0] / 100), len(T))   # 666 212223
