import numpy as np
from visci import Furacao, Grade
from visci.reais import catarina, rota

X, p = rota()                                 # posição e pressão do centro, hora a hora
print(len(p), p.min().round(1), p[-1].round(1))   # 107 1006.5 1009.4
s = np.linspace(-6, 6, 241)                   # reta oeste-leste pelo olho, em 100 km
perfil = catarina(hora=84)(np.column_stack([s, 0 * s]))
print(perfil.min().round(1), s[perfil.argmin()].round(2))   # 1008.4 0.0
print(perfil[[0, -1]].round(1))   # [1016.2 1016.3]
for h in (.05, .25, .5, 1.):                  # o furacão sintético em células de lado h
    m = np.arange(-h/2 + h/40, h/2, h/20)
    x = np.stack(np.meshgrid(m, m), -1)
    print(h, Furacao(passa=(0, 0)).pressao(x).mean().round(1))
# 0.05 971.0
# 0.25 972.5
# 0.5 976.7
# 1.0 988.2
