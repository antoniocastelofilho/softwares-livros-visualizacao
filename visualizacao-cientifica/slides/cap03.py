import numpy as np
from visci.cor import lab, SEQ, DIV, arco_iris, velocidade

jet = arco_iris(np.linspace(0, 1, 256))
for nome, m in [("arco-íris", jet), ("sequencial", SEQ), ("divergente", DIV)]:
    v, L = velocidade(m), lab(m)[:, 0]
    trocas = (np.diff(np.sign(np.diff(L))) != 0).sum()
    print(nome, v.max() / v.min(), trocas, L[[0, -1]])
