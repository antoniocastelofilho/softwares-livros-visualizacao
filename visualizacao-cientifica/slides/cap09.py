import numpy as np
from visci import Furacao
from visci.textura import ruido, direcoes, lic

def correlacao(I, passo, ortogonal=False):      # entre pixels vizinhos no escoamento
    from scipy.ndimage import map_coordinates
    D = V / np.linalg.norm(V, axis=-1, keepdims=True)
    d = np.stack([-D[..., 1], D[..., 0]]) if ortogonal else np.moveaxis(D, -1, 0)
    J = map_coordinates(I, np.indices(n) + passo * d, order=1, mode="nearest")
    return np.corrcoef(I[9:-9, 9:-9].ravel(), J[9:-9, 9:-9].ravel())[0, 1]

# ---- a partir daqui, o que está no slide ----
n = (300, 300)
V = direcoes(Furacao().vento, (-3, -3), (3, 3), n)
R = ruido(n)
for L in (0, 5, 15):
    I = lic(V, R, L)
    print(L, I.std(), correlacao(I, 3), correlacao(I, 3, True))
