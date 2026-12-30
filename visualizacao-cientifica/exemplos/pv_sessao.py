"""A sessão guiada do capítulo 15, em script. Rode o ex15c.py e depois: pvpython pv_sessao.py"""
from paraview.simple import *

dado = LegacyVTKReader(FileNames=["furacao.vtk"])
vista = CreateView("RenderView")
vista.ViewSize = [800, 600]
vista.OrientationAxesVisibility = 0
vista.UseColorPaletteForBackground, vista.Background = 0, [.32, .47, .66]


def camera():
    vista.CameraPosition, vista.CameraFocalPoint, vista.CameraViewUp = [4, -7, 6], [0, 0, .5], [0, 0, 1]
    vista.CameraViewAngle = 30


# Corte horizontal, colorido pela pressão
corte = Slice(Input=dado)
corte.SliceType.Origin, corte.SliceType.Normal = [0, 0, .05], [0, 0, 1]
q = Show(corte, vista)
ColorBy(q, ("POINTS", "pressao"))
escala = GetColorTransferFunction("pressao")
escala.ApplyPreset("Viridis", True)
escala.RescaleTransferFunction(970, 1010)

# Contorno das nuvens, translúcido
nuvem = Contour(Input=dado, ContourBy=["POINTS", "nuvem"], Isosurfaces=[.6])
q = Show(nuvem, vista)
ColorBy(q, None)
q.Opacity = .5
camera()
SaveScreenshot("pv_contorno.png", vista)

# Linhas de corrente com sementes em uma esfera junto ao mar, e tubos (Laboratório 4)
Hide(nuvem, vista)
linhas = StreamTracer(Input=dado, Vectors=["POINTS", "vento"], SeedType="Point Cloud")
linhas.SeedType.Center, linhas.SeedType.Radius, linhas.SeedType.NumberOfPoints = [0, 0, .1], .8, 30
linhas.MaximumStreamlineLength = 60
tubos = Tube(Input=linhas, Radius=.015)
q = Show(tubos, vista)
ColorBy(q, ("POINTS", "vento", "Magnitude"))
SaveScreenshot("pv_linhas.png", vista)

# Volume, com a função de transferência do capítulo 6 (Laboratório 3)
Hide(tubos, vista); Hide(corte, vista)
q = Show(dado, vista)
q.SetRepresentationType("Volume")
ColorBy(q, ("POINTS", "nuvem"))
cor, opacidade = GetColorTransferFunction("nuvem"), GetOpacityTransferFunction("nuvem")
cor.RGBPoints = [0, .6, .7, .85, 2, 1, 1, 1]
opacidade.Points = [0, 0, .5, 0, .12, 0, .5, 0, .6, .33, .5, 0, 2, .7, .5, 0]   # valor, opacidade, ponto médio, forma
q.OpacityTransferFunction, q.LookupTable = opacidade, cor
q.ScalarOpacityUnitDistance = .1                           # a distância a que a opacidade se refere
SaveScreenshot("pv_volume.png", vista)

# Os números para conferir com o pacote
contagem = lambda f: f.GetDataInformation().GetNumberOfPoints()
UpdatePipeline(proxy=nuvem)
print("vértices do contorno:", contagem(nuvem))
print("linhas de corrente:", linhas.GetDataInformation().GetNumberOfCells())
