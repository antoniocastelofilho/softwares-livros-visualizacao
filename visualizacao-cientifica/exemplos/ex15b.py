import pyvista as pv
from visci import Furacao, Grade

g = Grade.amostra(Furacao().nuvem, (-3, -3, 0), (3, 3, 1.5), (97, 97, 33))
m = pv.ImageData(dimensions=g.n, spacing=g.h, origin=g.o)
m["nuvem"] = g.f.ravel(order="F")
m["vento"] = Furacao().vento(g.pontos()).reshape(-1, 3, order="F")
s = m.contour([.6], scalars="nuvem")
linhas = m.streamlines("vento", source_center=(0, 0, .1), source_radius=.8, n_points=30, max_length=60)
print(s.n_points, linhas.n_lines)   # 11176 34
c = pv.Plotter(off_screen=True, window_size=(800, 600))
c.add_mesh(s, color="white", opacity=.6)
c.add_mesh(linhas.tube(radius=.015), scalars="vento", cmap="viridis")
c.camera_position = [(4, -7, 6), (0, 0, .5), (0, 0, 1)]
c.screenshot("furacao_vtk.png")
