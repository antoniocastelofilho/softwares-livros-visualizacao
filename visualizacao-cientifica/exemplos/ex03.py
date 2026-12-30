import numpy as np
from visci.cor import lab, SEQ, DIV, arco_iris, velocidade, deuteranopia

print(lab([[1, 1, 0], [0, 0, 1], [0, 1, 0]]).round(0))
# [[  97.  -22.   94.]
#  [  32.   79. -108.]
#  [  88.  -86.   83.]]
jet = arco_iris(np.linspace(0, 1, 256))
for nome, m in [("arco-íris", jet), ("sequencial", SEQ), ("divergente", DIV)]:
    v, L = velocidade(m), lab(m)[:, 0]
    print(nome, (v.max() / v.min()).round(1), int((np.diff(np.sign(np.diff(L))) != 0).sum()), L[[0, -1]].round())
# arco-íris 11.2 3 [13. 25.]
# sequencial 1.6 0 [16. 93.]
# divergente 1.3 1 [30. 32.]
a, b = np.array([.8, .3, .2]), np.array([.45, .5, .1])         # um vermelho e um verde
d = lambda p, q: np.linalg.norm(lab(p) - lab(q)).round(1)
print(d(a, b), d(deuteranopia(a), deuteranopia(b)))   # 67.8 3.5
