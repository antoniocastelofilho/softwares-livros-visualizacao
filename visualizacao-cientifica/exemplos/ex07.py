import numpy as np
from visci.campos import cabeca
from visci.grades import Grade
from visci.imagem import Camera
from visci.volume import transferencia, lanca, lanca_pre

g = Grade([-1]*3, [2/63]*3, cabeca(64))
osso = [(-1000, 1, 1, 1, 0), (300, 1, 1, 1, 0), (330, .95, .9, .8, 60), (370, .95, .9, .8, 60), (400, 1, 1, 1, 0), (1100, 1, 1, 1, 0)]
ft = transferencia(osso)                               # um pico estreito em 350 HU
cam = Camera((2, 4, 1.5), (0, 0, 0), abertura=30, tam=(80, 80))
ref = lanca(cam, g, ft, .002, corte=1.)[0]
for dt in (.04, .02, .01):
    e = [np.sqrt(np.mean((I - ref)**2)).round(4) for I in (lanca(cam, g, ft, dt, corte=1.)[0], lanca_pre(cam, g, ft, dt, n=512)[0])]
    print(dt, *e)
# 0.04 0.0301 0.0022
# 0.02 0.0178 0.0011
# 0.01 0.0086 0.0007
