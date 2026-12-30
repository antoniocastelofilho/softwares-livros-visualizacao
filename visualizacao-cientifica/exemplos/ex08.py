import numpy as np
from visci.linhas import integra, adaptativo

giro = lambda x, t: np.stack([-x[..., 1], x[..., 0]], -1)       # rotação: a órbita é um círculo
for n in (50, 100, 200):
    e = [abs(np.linalg.norm(integra(giro, [1., 0], 2*np.pi/n, n, metodo=m)[-1] - [1, 0])) for m in ("euler", "rk2", "rk4")]
    print(n, " ".join("%.1e" % x for x in e))
# 50 4.8e-01 1.7e-02 1.3e-05
# 100 2.2e-01 4.1e-03 8.2e-07
# 200 1.0e-01 1.0e-03 5.1e-08
t, X = adaptativo(giro, [1., 0], 2*np.pi, tol=1e-5)
print(len(t) - 1, "%.1e" % np.linalg.norm(X[-1] - [1, 0]))   # 90 9.1e-05
