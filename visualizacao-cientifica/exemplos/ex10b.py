import numpy as np
from visci.reais import catarina
from visci.topologia import pontos_criticos, jacobiano, indice

perto = lambda g: np.linalg.norm(g.pontos(), axis=-1) < 3      # a menos de 300 km do centro
for nivel in (1000, 850, 700, 500, 300):
    g = catarina("vento", nivel=nivel)
    c = [x.round(2) for x, _, t in pontos_criticos(g) if np.linalg.norm(x) < 1]
    print(nivel, np.linalg.norm(g.f, axis=-1)[perto(g)].max().round(1), *c)
# 1000 13.7 [0.06 0.08]
# 850 15.2 [-0.06  0.18]
# 700 16.6 [-0.15  0.16]
# 500 16.6 [0.08 0.05]
# 300 12.7
g = catarina("vento")                                      # 850 hPa
x, J, tipo = min(pontos_criticos(g), key=lambda c: np.linalg.norm(c[0]))
print(tipo, np.trace(J).round(2), np.sqrt(np.linalg.det(J)).round(1))   # -0.06 13.1
a = np.linspace(0, 2 * np.pi, 400, endpoint=False)
print(indice(g, x + .5 * np.column_stack([np.cos(a), np.sin(a)])))   # 1
J = jacobiano(g)
z = (J[..., 1, 0] - J[..., 0, 1])[perto(g)] * 1e-5         # m/s por 100 km para 1/s
print("%.1e" % z.min(), "%.1e" % z.max())   # -3.1e-04 1.5e-05
