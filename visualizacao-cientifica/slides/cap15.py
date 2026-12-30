import vtk
from vtk.util.numpy_support import numpy_to_vtk
from visci import Furacao, Grade

g = Grade.amostra(Furacao().nuvem, (-3, -3, 0), (3, 3, 1.5), (97, 97, 33))

# ---- a partir daqui, o que está no slide ----
dado = vtk.vtkImageData()
dado.SetOrigin(*g.o); dado.SetSpacing(*g.h)
dado.SetDimensions(*[int(n) for n in g.n])
s = numpy_to_vtk(g.f.ravel(order="F"), deep=True)
dado.GetPointData().SetScalars(s)

iso = vtk.vtkFlyingEdges3D()
iso.SetInputData(dado); iso.SetValue(0, .6)
iso.Update()
print(iso.GetOutput().GetNumberOfPoints())
