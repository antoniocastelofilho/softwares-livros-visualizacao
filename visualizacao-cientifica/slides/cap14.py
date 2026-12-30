import numpy as np
from visci import Furacao, Grade
from visci.grandes import quantiza, recupera

# ---- a partir daqui, o que está no slide ----
g = Grade.amostra(Furacao().nuvem,
                  (-3, -3, 0), (3, 3, 1.5), (128, 128, 32))
f = g.f.astype(np.float32)
for eps in (1e-1, 1e-2, 1e-3):
    b, info = quantiza(f, eps)
    erro = abs(recupera(b, info) - f).max()
    print(eps, f.nbytes / len(b), erro)
