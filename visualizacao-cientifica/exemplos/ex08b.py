import numpy as np
from visci import Furacao
from visci.campos import HORA
from visci.linhas import integra, linha_corrente, linha_emissao

F = Furacao(passa=(6, 2))
v = lambda x, t: HORA * F.vento(x, t)                          # 100 km por hora
x0, T = np.array([.6, 0.]), 12.
traj = integra(v, x0, .05, 240)                                # onde a partícula vai
emis = linha_emissao(v, x0, T, .05, 240)                       # onde está a fumaça solta em x0
corr = linha_corrente(lambda x: v(x, T), x0, .01, 200)         # linha de corrente no instante T
print(traj[-1].round(3), emis[0].round(3), len(corr))   # [2.453 1.075] [2.453 1.075] 401
