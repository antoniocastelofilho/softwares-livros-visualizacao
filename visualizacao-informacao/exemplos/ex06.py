import numpy as np
from visinfo.dados import carrega
from visinfo.distribuicoes import num_classes, silverman, caixa, loess

t = carrega("autos")
x = t["km_l"]
print([num_classes(x, r) for r in ("sturges", "scott", "fd")])  # [10, 11, 13]
print(round(float(silverman(x)), 2))  # 0.9
c = caixa(x)
print([round(float(c[k]), 2) for k in ("q1", "mediana", "q3")], c["fora"])
# [7.44, 9.78, 12.33] [19.81]
print(loess(t["peso"], x, [800, 1200, 1600, 2000]).round(1))  # [14.6 10.5  7.6  5.9]
