from visci import Furacao, Grade, grava_vtk

F = Furacao()
g = Grade.amostra(F.nuvem, (-3, -3, 0), (3, 3, 1.5), (97, 97, 33))
X = g.pontos()
grava_vtk("furacao.vtk", g, nuvem=g.f, pressao=F.pressao(X), vento=F.vento(X))
print(g.n, X.shape)   # [97 97 33] (97, 97, 33, 3)
