import numpy as np
from visinfo.dados import ANSCOMBE as A

def gemeo(x, z, media, desvio, r):
    u, w = x - x.mean(), z - z.mean()
    w = w - (w @ u) / (u @ u) * u  # tira de z a parte alinhada com x
    u, w = u / u.std(ddof=1), w / w.std(ddof=1)
    return media + desvio * (r * u + np.sqrt(1 - r**2) * w)

x, y = A[:, 0], A[:, 1]
r = np.corrcoef(x, y)[0, 1]
for z in (abs(x - 9), 1.0 * (x > 9), (-1) ** x):  # um V, um degrau, um zigue-zague
    g = gemeo(x, z, y.mean(), y.std(ddof=1), r)
    print(f"{g.mean():.2f} {g.var(ddof=1):.2f} {np.corrcoef(x, g)[0, 1]:.2f}", g.round(1))
