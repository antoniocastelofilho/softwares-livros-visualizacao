import numpy as np
from visinfo import dados, geo, texto, distribuicoes

m = dados.carrega("municipios")
print(len(m["pop"]), int(m["pop"].sum()))  # 5570 211755692
print(int(np.median(m["pop"])), int(m["pop"].mean()))  # 11665 38017
ordem = np.argsort(-m["pop"])
metade = np.searchsorted(np.cumsum(m["pop"][ordem]), m["pop"].sum() / 2) + 1
print(int(metade), [str(s) for s in m["nome"][ordem[:3]]])
# 195 ['São Paulo', 'Rio de Janeiro', 'Brasília']
print(dados.agrega(m["regiao"], m["pop"], np.sum))
# {'Centro-Oeste': 16504303.0, 'Nordeste': 57374243.0, 'Norte': 18672591.0, 'Sudeste': 89012240.0, 'Sul': 30192315.0}
nomes = [texto.palavras(n, texto.VAZIAS) for n in m["nome"]]
N, vocab = texto.matriz_termos(nomes)
print([(vocab[i], int(N[:, i].sum())) for i in np.argsort(-N.sum(0))[:4]])
# [('santa', 161), ('nova', 135), ('sul', 115), ('rio', 94)]
