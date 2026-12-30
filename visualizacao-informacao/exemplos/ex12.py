import numpy as np
from visinfo.grafos import *
from visinfo.texto import romance, coocorrencia

nomes = {"Bento": ["bentinho", "bento"], "Capitu": ["capitu"], "Escobar": ["escobar"], "Glória": ["glória"],
         "José Dias": ["josé"], "Justina": ["justina"], "Cosme": ["cosme"], "Pádua": ["pádua"],
         "Sancha": ["sancha"], "Ezequiel": ["ezequiel"], "Cabral": ["cabral"], "Gurgel": ["gurgel"], "Fortunata": ["fortunata"]}
C, rot = coocorrencia(romance(8), nomes)
A = (C >= 2).astype(float)
E = [(i, j) for i in range(len(A)) for j in range(i) if A[i, j]]
print(len(rot), len(E))  # 13 54
b = intermediacao(A)
print([(rot[i], int(A[i].sum()), round(float(b[i]), 1)) for i in np.argsort(-b)[:4]])
# [('Capitu', 12, 6.9), ('Justina', 11, 5.5), ('Cosme', 10, 2.2), ('Bento', 10, 2.2)]
g = comunidades(C)
print(round(modularidade(C, g), 3), [[rot[i] for i in np.flatnonzero(g == k)] for k in range(g.max() + 1)])
# 0.109 [['Bento', 'Glória', 'José Dias', 'Justina', 'Cosme', 'Pádua', 'Cabral', 'Fortunata'], ['Capitu', 'Escobar', 'Sancha', 'Ezequiel', 'Gurgel']]
rng = np.random.default_rng(1)
print(cruzamentos(rng.random((len(A), 2)), E), cruzamentos(forcas(A), E), cruzamentos(por_estresse(A), E))
# 232 142 153
