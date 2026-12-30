import numpy as np
from visci.arvore import vizinhos_grade, persistencia, simplifica

e = np.linspace(-2, 2, 81)
X, Y = np.meshgrid(e, e, indexing="ij")
morro = lambda a, b, h, s: h * np.exp(-((X - a)**2 + (Y - b)**2) / s)
f = morro(-1, -.6, 1, .3) + morro(.9, .8, .8, .25) + morro(.6, -.9, .6, .2)

# ---- a partir daqui, o que está no slide ----
ar = vizinhos_grade(f.shape)
g = f + .03 * np.random.default_rng(0).standard_normal(f.shape)
for h in (f, g):
    p = persistencia(h, ar)
    print(len(p), [round(q[2], 2) for q in p[:5]])

s = simplifica(g, ar, .2)
print(sum(q[2] > 1e-12 for q in persistencia(s, ar)))
print(abs(s - g).max())
