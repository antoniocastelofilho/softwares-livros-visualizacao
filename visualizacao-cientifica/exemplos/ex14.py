import numpy as np
from visci import Furacao, Grade
from visci.grandes import piramide, quantiza, recupera, seleciona_quadros

F = Furacao()
g = Grade.amostra(F.nuvem, (-3, -3, 0), (3, 3, 1.5), (128, 128, 32))
f = g.f.astype(np.float32)
print([a.shape for a in piramide(f)][:4])   # [(128, 128, 32), (64, 64, 16), (32, 32, 8), (16, 16, 4)]
for eps in (1e-1, 1e-2, 1e-3):
    b, info = quantiza(f, eps)
    print(eps, round(f.nbytes / len(b), 1), abs(recupera(b, info) - f).max() <= eps * (1 + 1e-3))
# 0.1 26.7 True
# 0.01 13.2 True
# 0.001 8.7 True
X = Grade.amostra(F.pressao, (-3, -3), (3, 3), (41, 41)).pontos()
D = np.array([F.pressao(X, 12 * (np.sin(np.pi * s / 2)**6)) for s in np.linspace(0, 1, 40)])
q, e = seleciona_quadros(D, 6)
print(q, round(e, 3))   # [0, 16, 23, 28, 32, 39] 0.776
