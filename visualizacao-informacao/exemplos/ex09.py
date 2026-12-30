import numpy as np
from scipy.stats import kendalltau
from visinfo.dados import carrega, matriz, normaliza, imputa_knn
from visinfo.multivariada import discordantes, ordem_eixos, andrews, radviz

t = carrega("autos")
cols = ["km_l", "cilindrada", "potencia", "peso", "aceleracao", "ano"]
X = imputa_knn(matriz(t, cols))
n = len(X)
rng = np.random.default_rng(0)
Z = X + rng.normal(0, 1e-6, X.shape)                              # desfaz os empates
c = discordantes(Z[:, 0], Z[:, 3])
print(c, round(1 - 4 * c / (n * (n - 1)), 3), round(float(kendalltau(Z[:, 0], Z[:, 3])[0]), 3))
# 66717 -0.689 -0.689
print([cols[i] for i in ordem_eixos(X)])
# ['ano', 'km_l', 'cilindrada', 'peso', 'potencia', 'aceleracao']
s = np.linspace(-np.pi, np.pi, 4001)
N = normaliza(X); f = andrews(N[:2], s)
print(round(float(np.trapezoid((f[0] - f[1])**2, s)), 4), round(float(np.pi * ((N[0] - N[1])**2).sum()), 4))
# 3.8767 3.8767
P, _ = radviz(np.array([[.1, .1, .1], [1, 1, 1], [1, 0, 0]]))
print(P.round(3).tolist())  # [[-0.0, 0.0], [-0.0, 0.0], [1.0, 0.0]]
