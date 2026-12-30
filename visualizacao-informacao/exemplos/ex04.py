import numpy as np
from visinfo.cores import (rgb_lab, lab_rgb, contraste, delta_e, simula, categorica, sequencial, passos)

vermelho, verde = np.array([.84, .15, .16]), np.array([.17, .63, .17])
print(rgb_lab(vermelho).round(1), rgb_lab(verde).round(1))  # [46.8 65.4 44. ] [ 58.1 -54.5  49.2]
print(round(float(delta_e(vermelho, verde)), 1),
      round(float(delta_e(simula(vermelho, "deutan"), simula(verde, "deutan"))), 1))  # 120.5 6.9
print(round(contraste([1, 1, 1], [.5, .5, .5]), 2), round(contraste([1, 1, 1], [0, 0, 0]), 1))
# 3.98 21.0
P = categorica(6)
print(["#%02x%02x%02x" % tuple(int(round(255 * v)) for v in c) for c in P])
# ['#1f5ea8', '#d4cb1c', '#466133', '#73d6d8', '#a8d389', '#9f841f']
s = passos(sequencial(64))
print(round(float(s.max() / s.min()), 2))  # 1.4
