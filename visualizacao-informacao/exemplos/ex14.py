import numpy as np
from visinfo.dados import carrega
from visinfo.interacao import Filtro, olho_de_peixe, fitts, cubo

print(olho_de_peixe([0, .25, .45, .5, .55, 1], .5).round(3))
# [0.    0.1   0.346 0.5   0.654 1.   ]
print(fitts(600, [10, 40, 160]).round(2))  # [0.99 0.7  0.44]
m = carrega("maquinas")
f = Filtro({c: m[c] for c in ("rotacao", "torque", "desgaste", "falha")}, 10)
f.filtra("falha", (1, 1))
f.filtra("desgaste", (0, 150))
print(f.histograma("torque"), f.histograma("desgaste"))
# [11 15  0  1  0 15 39 25 37 12] [32 20 26 30 26 22 26 44 93 20]
C = cubo(f.b["torque"], f.b["desgaste"], 10)
print(C[:, 6] - C[:, 0])  # [  11   93  432 1167 1818 1887 1125  370   83   14]
