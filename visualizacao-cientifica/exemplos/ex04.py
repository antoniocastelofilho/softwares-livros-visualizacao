import numpy as np
from visci import Grade
from visci.contorno import marching_squares, encadeia

r = np.random.default_rng(3).random((24, 24))                  # o pior caso: ruído puro
g = Grade((0, 0), (1, 1), r)
for decide in (False, True):
    s = marching_squares(g, .5, decide)
    L = encadeia(s)
    fechadas = sum(np.allclose(l[0], l[-1]) for l in L)
    print(len(s), len(L), fechadas, abs(g(s.reshape(-1, 2)) - .5).max() < 1e-12)
# 540 51 29 True
# 540 38 16 True
