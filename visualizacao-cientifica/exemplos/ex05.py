import numpy as np
from visci.grades import Grade
from visci.iso import marching_cubes, triangulos_do_caso, lacos, euler, area_volume, Blocos

print(sum(len(triangulos_do_caso(c)[0]) for c in range(256)), lacos(0b00000001))   # 820 [[0, 4, 8]]
esfera = lambda x: 1 - np.linalg.norm(x, axis=-1)
for N in (10, 20, 40, 80):
    P, T = marching_cubes(Grade.amostra(esfera, [-1.3]*3, [1.31]*3, [N + 1]*3), 0)
    A, V = area_volume(P, T)
    print(N, len(T), euler(T), "%.2e %.2e" % (1 - A / (4*np.pi), 1 - V / (4*np.pi/3)))
# 10 536 (2, 0) 2.15e-02 4.06e-02
# 20 2192 (2, 0) 5.32e-03 1.01e-02
# 40 8888 (2, 0) 1.33e-03 2.53e-03
# 80 35432 (2, 0) 3.34e-04 6.36e-04
g = Grade.amostra(esfera, [-1.3]*3, [1.31]*3, [81]*3)
b = Blocos(g); cel = b.ativas(0)
print(len(cel), b.visitas, 80**3, len(marching_cubes(g, 0, cel)[1]))   # 17720 47293 512000 35432
