import vtk
from vtk.util.numpy_support import numpy_to_vtk
from visci import Furacao, Grade
from visci.iso import marching_cubes, area_volume

g = Grade.amostra(Furacao().nuvem, (-3, -3, 0), (3, 3, 1.5), (97, 97, 33))
dado = vtk.vtkImageData()                                  # a grade uniforme do VTK
dado.SetOrigin(*g.o); dado.SetSpacing(*g.h); dado.SetDimensions(*[int(n) for n in g.n])
s = numpy_to_vtk(g.f.ravel(order="F"), deep=True); s.SetName("nuvem")   # x varia mais depressa
dado.GetPointData().SetScalars(s)

iso = vtk.vtkFlyingEdges3D(); iso.SetInputData(dado); iso.SetValue(0, .6)
massa = vtk.vtkMassProperties(); massa.SetInputConnection(iso.GetOutputPort())
massa.Update()                                             # só agora o encadeamento executa
P, T = marching_cubes(g, .6)
print(iso.GetOutput().GetNumberOfPoints(), len(P))   # 11176 11176
print(round(massa.GetSurfaceArea(), 3), area_volume(P, T)[0].round(3))   # 24.09 24.091
iso.SetValue(0, .9); massa.Update()                        # muda um parâmetro e pede de novo
print(iso.GetOutput().GetNumberOfPoints(), round(massa.GetSurfaceArea(), 3))   # 7120 15.221
