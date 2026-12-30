import numpy as np
from visci.grades import Grade
from visci.iso import marching_cubes
from visci.imagem import Camera, desenha, rasteriza, grava_png

toro = lambda x: .4 - np.hypot(np.hypot(x[..., 0], x[..., 1]) - 1, x[..., 2])
P, T = marching_cubes(Grade.amostra(toro, [-1.6]*3, [1.61]*3, [48]*3), 0)
cam = Camera(olho=(3, -4, 3.2), alvo=(0, 0, 0), abertura=32, tam=(400, 320))
print(cam.projeta(np.zeros(3))[0], cam.projeta(np.array([0, 0, 1.]))[0].round(1))   # [200. 160.] [200.   72.9]
quem, bar, prof = rasteriza(cam, P, T)
print(len(T), len(np.unique(quem)) - 1, (quem >= 0).mean().round(3), prof.min().round(2))   # 9868 3846 0.286 4.7
grava_png("toro.png", desenha(cam, P, T, cor=(.86, .6, .35)))
