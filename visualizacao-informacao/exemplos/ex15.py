import numpy as np
from visinfo.dados import carrega, matriz, normaliza
from visinfo.mineracao import *
from visinfo.projecao import distancias

m = carrega("maquinas")
y = m["falha"].astype(int)
print(int(y.sum()), round(float(y.mean()), 4))  # 339 0.0339
B = matriz(m, ["temp_ar", "temp_proc", "rotacao", "torque", "desgaste"])
pot = m["torque"] * m["rotacao"] * 2 * np.pi / 60                 # potência mecânica, em W
F = np.column_stack([pot < 3500, pot > 9000, m["desgaste"] * m["torque"] > 11000,
                     (m["temp_proc"] - m["temp_ar"] < 8.6) & (m["rotacao"] < 1380)])
treino = np.arange(len(y)) % 2 == 0
for nome, X in [("bruto", normaliza(B)), ("com o que se viu", np.column_stack([normaliza(B), F]))]:
    w = logistica(X[treino], y[treino])
    p = 1 / (1 + np.exp(-np.column_stack([X, np.ones(len(X))]) @ w))[~treino]
    C = confusao(y[~treino], (p > .5).astype(int), 2)
    print(nome, round(curva_roc(y[~treino], p)[2], 3), C.tolist())
# bruto 0.879 [[4817, 10], [138, 35]]
# com o que se viu 0.985 [[4817, 10], [29, 144]]
