import numpy as np
from visinfo.texto import *

docs = [palavras(romance(k), VAZIAS) for k in ROMANCES]
N, vocab = matriz_termos(docs)
print(N.shape, int(N.sum()))  # (10, 31203) 247707
W = tfidf(N)
for k in (5, 8):
    print(ROMANCES[k][0], [vocab[i] for i in np.argsort(-N[k-1])[:5]], [vocab[i] for i in np.argsort(-W[k-1])[:5]])
# Memórias Póstumas ['virgília', 'olhos', 'vida', 'tempo', 'homem'] ['virgília', 'marcela', 'lobo', 'neves', 'borba']
# Dom Casmurro ['capitu', 'mãe', 'casa', 'olhos', 'josé'] ['capitu', 'escobar', 'seminário', 'bentinho', 'justina']
S = cosseno(tfidf(N)); np.fill_diagonal(S, 0)
i, j = np.unravel_index(S.argmax(), S.shape)
print(ROMANCES[i + 1][0], "/", ROMANCES[j + 1][0], round(float(S[i, j]), 3))
# Ressurreição / Casa Velha 0.218
print(impressao(romance(8))[:5].round(1), concordancia(romance(8), "ressaca")[0])
# [14.4 15.7 18.4 13.1 14.3] lá... CAPÍTULO XXXII OLHOS DE RESSACA Tudo era matéria às curiosida
