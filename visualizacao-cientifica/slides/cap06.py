import numpy as np
from visci import Furacao, Grade
from visci.imagem import Camera, grava_png
from visci.volume import transferencia, lanca

# ---- a partir daqui, o que está no slide ----
g = Grade.amostra(lambda x: np.ones(x.shape[:-1]), [-1]*3, [1]*3, [3]*3)
cam = Camera((0, -5, 0), (0, 0, 0), abertura=0, altura=1, tam=(3, 3))
ft = transferencia([(0, 1, 1, 1, 2), (2, 1, 1, 1, 2)])
print(lanca(cam, g, ft, .1, corte=1.)[1][1, 1], 1 - np.exp(-4))

nuvem = Grade.amostra(Furacao().nuvem, (-3, -3, 0), (3, 3, 1.5), (97, 97, 33))
ft = transferencia([(0, 1, 1, 1, 0), (.15, 1, 1, 1, 0),
                    (.6, .95, .95, 1, 4), (2, 1, 1, 1, 12)])
I, A = lanca(Camera((5, -8, 7), (0, 0, .5)), nuvem, ft, .04, nuvem.gradiente())
grava_png("nuvens.png", I)
