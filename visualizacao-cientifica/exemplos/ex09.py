import numpy as np
from visci import Furacao
from visci.textura import ruido, direcoes, lic, contraste

n = (300, 300)
V = direcoes(Furacao().vento, (-3, -3), (3, 3), n)
R = ruido(n)
D = V / np.linalg.norm(V, axis=-1, keepdims=True)
def correlacao(I, passo, ortogonal=False):                     # entre pixels vizinhos no escoamento
    from scipy.ndimage import map_coordinates
    d = np.stack([-D[..., 1], D[..., 0]]) if ortogonal else np.moveaxis(D, -1, 0)
    J = map_coordinates(I, np.indices(n) + passo * d, order=1, mode="nearest")
    return np.corrcoef(I[9:-9, 9:-9].ravel(), J[9:-9, 9:-9].ravel())[0, 1].round(2)
for L in (0, 5, 15):
    I = lic(V, R, L)
    print(L, I.std().round(3), correlacao(I, 3), correlacao(I, 3, True))
# 0 0.288 0.0 -0.0
# 5 0.071 0.73 -0.01
# 15 0.042 0.89 -0.02
