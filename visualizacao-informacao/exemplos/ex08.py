import numpy as np
from visinfo.dados import carrega, estados, agrega
from visinfo.geo import mercator, albers, area_km2, classes, variancia_explicada

pop = agrega(carrega("municipios")["uf"], carrega("municipios")["pop"], np.sum)
area = {s: sum(area_km2(a) for a in aneis) for s, aneis in estados().items()}
ufs = sorted(pop)
dens = np.array([pop[s] / area[s] for s in ufs])
print([(ufs[i], round(float(dens[i]), 1)) for i in np.argsort(dens)[[0, 1, -2, -1]]])
# [('AM', 2.7), ('RR', 2.8), ('RJ', 398.8), ('DF', 532.1)]
for modo in ("iguais", "quantis", "naturais"):
    lim = classes(dens, 5, modo)
    n = np.bincount(np.searchsorted(lim, dens), minlength=5)
    print(modo, n, round(variancia_explicada(dens, lim), 3))
# iguais [23  2  0  1  1] 0.929
# quantis [6 5 5 5 6] 0.567
# naturais [15  9  1  1  1] 0.985
