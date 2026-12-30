from visinfo.dados import carrega, matriz
from visinfo.projecao import *

t = carrega("digitos")
X = matriz(t, [f"p{k}" for k in range(64)])[:900]
D = distancias(X)
for k in (5, 15, 50):
    Y = umap(X, k)
    print(k, *(round(m(D, Y), 3) for m in (estresse, preservacao, confiabilidade, continuidade)))
# 5 0.381 0.601 0.99 0.978
# 15 0.409 0.595 0.988 0.984
# 50 0.461 0.556 0.988 0.984
