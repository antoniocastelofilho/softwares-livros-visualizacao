import numpy as np
from visci import Furacao, Grade
from visci.topologia import pontos_criticos, indice, jacobiano, criterio_q, lambda2
from visci.campos import abc

v = Furacao().vento
g = Grade.amostra(v, (-3, -3), (3, 3), (121, 121))
for x, J, tipo in pontos_criticos(g):
    print(x.round(3), tipo, np.linalg.eigvals(J).round(1))
# [0.054 1.346] sela [-9.7+0.j 18.9+0.j]
# [-0.013  0.036] foco repulsor [4.5+163.8j 4.5-163.8j]
a = np.linspace(0, 2*np.pi, 400, endpoint=False)
c = np.column_stack([np.cos(a), np.sin(a)])
print(indice(v, .3 * c), indice(v, [.05, 1.35] + .3 * c), indice(v, 3 * c))   # 1 -1 0
G = Grade.amostra(abc, [0]*3, [2*np.pi]*3, [48]*3)
J = jacobiano(G)
print((criterio_q(J) > 0).mean().round(3), (lambda2(J) < 0).mean().round(3), ((criterio_q(J) > 0) == (lambda2(J) < 0)).mean().round(3))   # 0.5 0.53 0.962
