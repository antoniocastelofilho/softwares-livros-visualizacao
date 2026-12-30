import numpy as np
from visinfo.avaliacao import quadrado_latino, bootstrap, permutacao, participantes

print(quadrado_latino(4).tolist())  # [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]]
a = np.array([12.1, 9.8, 15.2, 11.0, 13.7, 10.4, 18.9, 12.5, 9.9, 14.1, 11.6, 13.0])      # tempo com a versão A (s)
b = np.array([10.9, 9.1, 12.8, 11.4, 11.2, 9.6, 14.0, 11.9, 9.3, 12.2, 11.8, 11.1])       # tempo com a versão B
d = np.log(b / a)
print([round(float(np.exp(v)), 3) for v in bootstrap(d)])  # [0.898, 0.852, 0.943]
print(round(permutacao(a, b), 4), round(float(d.mean() / d.std(ddof=1)), 2))  # 0.003 -1.15
print([participantes(v) for v in (.2, .5, .8)])  # [196, 32, 13]
