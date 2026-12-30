import numpy as np
from visci import Grade
from visci.iso import marching_cubes
from visci.imagem import Camera, rasteriza, desenha, grava_png

# ---- a partir daqui, o que está no slide ----
toro = lambda x: .4 - np.hypot(np.hypot(x[..., 0], x[..., 1]) - 1, x[..., 2])
P, T = marching_cubes(Grade.amostra(toro, [-1.6]*3, [1.61]*3, [48]*3), 0)
cam = Camera(olho=(3, -4, 3.2), alvo=(0, 0, 0), abertura=32, tam=(400, 320))

quem, bar, prof = rasteriza(cam, P, T)          # triângulo, baricêntricas, profundidade
print(len(T), len(np.unique(quem)) - 1)
grava_png("toro.png", desenha(cam, P, T, cor=(.86, .6, .35)))
