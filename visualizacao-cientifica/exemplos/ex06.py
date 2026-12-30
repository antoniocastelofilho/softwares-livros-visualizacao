import numpy as np
from visci import Furacao, Grade
from visci.imagem import Camera, grava_png
from visci.volume import transferencia, lanca, compoe, opaco

# esfera homogênea: a opacidade do raio central tem fórmula
g = Grade.amostra(lambda x: np.ones(x.shape[:-1]), [-1]*3, [1]*3, [3]*3)
cam = Camera((0, -5, 0), (0, 0, 0), abertura=0, altura=1, tam=(3, 3))
ft = transferencia([(0, 1, 1, 1, 2), (2, 1, 1, 1, 2)])
print(lanca(cam, g, ft, .1, corte=1.)[1][1, 1].round(6), (1 - np.exp(-4)).round(6))   # 0.981684 0.981684
for dt in (.1, .05):                                    # sem corrigir, a opacidade muda com o passo
    n = round(2 / dt)
    print(compoe(np.ones((n, 3)), np.full(n, .2))[1].round(4), compoe(np.ones((n, 3)), np.full(n, opaco(2, dt)))[1].round(4))
# 0.9885 0.9817
# 0.9999 0.9817
nuvem = Grade.amostra(Furacao().nuvem, (-3, -3, 0), (3, 3, 1.5), (97, 97, 33))
ft = transferencia([(0, 1, 1, 1, 0), (.15, 1, 1, 1, 0), (.6, .95, .95, 1, 4), (2, 1, 1, 1, 12)])
cam = Camera((5, -8, 7), (0, 0, .5), tam=(320, 240))
I, A = lanca(cam, nuvem, ft, .04, nuvem.gradiente(), fundo=np.array([.3, .45, .65]))
grava_png("nuvens.png", I)
print(A.max().round(3), lanca.amostras)   # 0.993 2118684
