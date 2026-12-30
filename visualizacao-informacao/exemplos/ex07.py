import numpy as np
from visinfo.dados import carrega
from visinfo.series import decompoe, lttb, proporcao_45, autocorrelacao

d = carrega("dengue")
y = d["casos"]; x = np.arange(len(y))
i = int(y.argmax())
print(str(d["data"][i]), int(y[i]), int(y.sum()))  # 2025-03-30 2553 102536
z = np.log1p(y)
tend, saz, resto = decompoe(z, 52)
print(int(saz.argmax()) + 1, int(saz.argmin()) + 1, round(float(np.exp(np.ptp(saz))), 1))
# 15 31 10.0
print(round(autocorrelacao(z, 1), 2), round(autocorrelacao(z, 26), 2), round(autocorrelacao(z, 52), 2))
# 0.96 0.2 0.47
k = lttb(x, y, 60)
print(len(k), int(y[k].max()), round(proporcao_45(x, z), 3))  # 60 2473 0.053
