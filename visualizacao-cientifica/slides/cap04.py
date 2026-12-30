import numpy as np
from visci import Grade
from visci.contorno import marching_squares, encadeia

# ---- a partir daqui, o que está no slide ----
r = np.random.default_rng(3).random((24, 24))          # ruído puro
g = Grade((0, 0), (1, 1), r)
for decide in (False, True):
    s = marching_squares(g, .5, decide)
    L = encadeia(s)
    fechadas = sum(np.allclose(l[0], l[-1]) for l in L)
    print(len(s), len(L), fechadas)
