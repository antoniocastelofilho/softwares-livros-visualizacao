import numpy as np
from scipy.ndimage import label
from visci.reais import joelho

g = joelho()                                  # valores em HU, posições em milímetros
voxel = np.prod(g.h) / 1000                   # em cm^3
for c in (150, 200, 250, 300, 400):
    q, n = label(g.f > c)
    print(c, np.sort(np.bincount(q.ravel())[1:])[::-1][:4] * voxel)
