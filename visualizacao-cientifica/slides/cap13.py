import numpy as np
from visci import Grade
from visci.iso import marching_cubes
from visci.imagem import Camera
from visci.ilustra import silhueta

# ---- a partir daqui, o que está no slide ----
f = lambda x: 1 - np.linalg.norm(x, axis=-1)
P, T = marching_cubes(
    Grade.amostra(f, [-1.3]*3, [1.31]*3, [61]*3), 0)
cam = Camera((0, 0, 4), (0, 0, 0), cima=(0, 1, 0), abertura=30)

N = P / np.linalg.norm(P, axis=1)[:, None]
S, _ = silhueta(cam, P, T, N=N)
print(S[..., 2].mean(), S[..., 2].std())
