import numpy as np
from visci.campos import marschner_lobb
from visci.grades import Grade, cubica

x = np.random.default_rng(0).uniform(-.8, .8, (20000, 3))
f = lambda p: np.exp(-np.sum(p**2, -1))                 # um campo suave
for n in (11, 21, 41):
    g = Grade.amostra(f, [-1]*3, [1]*3, [n]*3)
    print(n, abs(g(x) - f(x)).max().round(5), abs(cubica(g, x) - f(x)).max().round(6))
# 11 0.02807 0.001351
# 21 0.00713 0.000137
# 41 0.0018 1.6e-05
g = Grade.amostra(marschner_lobb, [-1]*3, [1]*3, [40]*3)      # no limite de Nyquist
print([float(np.sqrt(np.mean((q(x) - marschner_lobb(x))**2)).round(3)) for q in (g, lambda x: cubica(g, x))])   # [0.033, 0.023]
