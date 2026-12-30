import numpy as np
from visci import Grade
from visci.arvore import vizinhos_grade, persistencia, arvore_contorno, simplifica

e = np.linspace(-2, 2, 81)
X, Y = np.meshgrid(e, e, indexing="ij")
morro = lambda a, b, h, s: h * np.exp(-((X - a)**2 + (Y - b)**2) / s)
f = morro(-1, -.6, 1, .3) + morro(.9, .8, .8, .25) + morro(.6, -.9, .6, .2)
g = f + .03 * np.random.default_rng(0).standard_normal(f.shape)
ar = vizinhos_grade(f.shape)
for h in (f, g):
    p = persistencia(h, ar)
    print(len(p), [round(q[2], 2) for q in p[:5]], len(arvore_contorno(h, ar)))
# 3 [1.0, 0.75, 0.49] 17
# 713 [1.18, 0.77, 0.54, 0.1, 0.09] 2809
s = simplifica(g, ar, .2)
print(sum(q[2] > 1e-12 for q in persistencia(s, ar)), abs(s - g).max().round(3))   # 3 0.1
