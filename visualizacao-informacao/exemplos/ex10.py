import numpy as np
from visinfo.dados import carrega, matriz, normaliza
from visinfo.projecao import *

t = carrega("vinhos")
X = normaliza(matriz(t, [c for c in t if c != "cultivar"]))
D = distancias(X)
Y, dirs, var = pca(X)
C, _ = mds_classico(D)
print(var[:3].round(3), round(float(np.abs(distancias(Y) - distancias(C)).max()), 9))
# [0.362 0.192 0.111] 0.0
S, hist = smacof(D, Y)
T, kl = tsne(X)
for nome, P in [("PCA", Y), ("SMACOF", S), ("Isomap", isomap(X)), ("t-SNE", T)]:
    print(nome, *(round(m(D, P), 3) for m in (estresse, preservacao, confiabilidade, continuidade)))
# PCA 0.287 0.37 0.888 0.941
# SMACOF 0.225 0.426 0.918 0.945
# Isomap 0.349 0.398 0.89 0.946
# t-SNE 0.387 0.616 0.957 0.953
