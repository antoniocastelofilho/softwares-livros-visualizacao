import numpy as np
from visci.grades import Grade
from visci.iso import marching_cubes
from visci.imagem import Camera, normais
from visci.ilustra import silhueta, curvatura_radial, zero_malha

f = lambda x: 1 - np.linalg.norm(x, axis=-1)
P, T = marching_cubes(Grade.amostra(f, [-1.3]*3, [1.31]*3, [61]*3), 0)
cam = Camera((0, 0, 4), (0, 0, 0), cima=(0, 1, 0), abertura=30)
S, _ = silhueta(cam, P, T, N=P / np.linalg.norm(P, axis=1)[:, None])
print(len(S), S[..., 2].mean().round(4), S[..., 2].std().round(4))   # 345 0.2499 0.0
k, _ = curvatura_radial(cam, P, T)
print((k > 0).mean().round(3))   # 1.0
