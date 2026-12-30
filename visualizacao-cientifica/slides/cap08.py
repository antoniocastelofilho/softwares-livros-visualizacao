import numpy as np
from visci.linhas import integra

# ---- a partir daqui, o que está no slide ----
giro = lambda x, t: np.stack([-x[..., 1], x[..., 0]], -1)
for n in (50, 100, 200):
    for m in ("euler", "rk2", "rk4"):
        X = integra(giro, [1., 0], 2*np.pi/n, n, metodo=m)
        print(n, m, "%.1e" % np.linalg.norm(X[-1] - [1, 0]))
