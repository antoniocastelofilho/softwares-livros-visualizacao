import numpy as np
from visinfo.dados import carrega, matriz, normaliza, imputa_knn, agrega

t = carrega("autos")
cols = ["km_l", "cilindrada", "potencia", "peso", "aceleracao"]
X = matriz(t, cols)
print(np.isnan(X).sum(0))  # [0 0 6 0 0]
Y = imputa_knn(X, 5)
print(Y[np.isnan(X)].round(0), round(float(np.nanmean(X[:, 2])), 1))
# [ 71.  90.  64. 104.  73.  84.] 104.5
Z = normaliza(Y)
print(Z.mean(0).round(9) + 0, Z.std(0).round(9))  # [0. 0. 0. 0. 0.] [1. 1. 1. 1. 1.]
print({k: round(v, 1) for k, v in agrega(t["origem"], t["km_l"]).items()})
# {'EUA': 8.5, 'Europa': 11.9, 'Japão': 12.9}
