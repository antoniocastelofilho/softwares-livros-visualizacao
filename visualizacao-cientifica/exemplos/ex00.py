import numpy as np
from visci import Furacao, Grade, grava_vtk
from visci.contorno import marching_squares, encadeia
from visci.iso import marching_cubes
from visci.imagem import Camera, desenha, grava_png
from visci.topologia import pontos_criticos

F = Furacao()
g = Grade.amostra(F.pressao, (-3, -3), (3, 3), (121, 121))              # o dado, em uma grade
print(g.f.min().round(1), g.f.max().round(1))   # 970.9 1010.0
linhas = encadeia(marching_squares(g, 1000))                           # uma isóbara
print(len(linhas), len(linhas[0]))   # 1 93
nuvem = Grade.amostra(F.nuvem, (-3, -3, 0), (3, 3, 1.5), (97, 97, 33))
P, T = marching_cubes(nuvem, .6)                                       # a parede de nuvens
print(len(T))   # 22352
cam = Camera((4, -6, 5), (0, 0, .6), abertura=30, tam=(480, 360))
grava_png("furacao.png", desenha(cam, P, T, cor=(.85, .88, .92)))      # a imagem
vento = Grade.amostra(F.vento, (-3, -3), (3, 3), (121, 121))
print([(x.round(2).tolist(), t) for x, _, t in pontos_criticos(vento)])   # [([0.05, 1.35], 'sela'), ([-0.01, 0.04], 'foco repulsor')]
grava_vtk("furacao.vtk", nuvem, nuvem=nuvem.f, vento=F.vento(nuvem.pontos()))   # abra no ParaView
