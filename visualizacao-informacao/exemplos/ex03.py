from visinfo.percepcao import stevens, ajusta_stevens, niveis_weber, fator_mentira, pixels
import numpy as np

print(round(float(stevens(4, .7)), 2), round(4**(1 / .7), 2))  # 2.64 7.25
I = np.array([1, 2, 4, 8, 16.])                                   # áreas mostradas
S = np.array([1, 1.7, 2.5, 4.4, 6.9])                             # respostas de um participante
print([round(v, 2) for v in ajusta_stevens(I, S)])  # [1.01, 0.69]
print(niveis_weber(1, 100, .02), niveis_weber(1, 100, .10))  # 232 48
print(round(fator_mentira(18, 27.5, .6, 5.3), 1))  # 14.8
print(round(float(pixels(1, 60, 96)), 2))  # 0.66
