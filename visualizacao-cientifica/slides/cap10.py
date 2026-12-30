import numpy as np
from visci import Furacao, Grade
from visci.topologia import pontos_criticos, indice

# ---- a partir daqui, o que está no slide ----
v = Furacao().vento
g = Grade.amostra(v, (-3, -3), (3, 3), (121, 121))
for x, J, tipo in pontos_criticos(g):
    print(x.round(3), tipo, np.linalg.eigvals(J))

a = np.linspace(0, 2*np.pi, 400, endpoint=False)
c = np.column_stack([np.cos(a), np.sin(a)])
print(indice(v, .3 * c), indice(v, [.05, 1.35] + .3 * c), indice(v, 3 * c))
