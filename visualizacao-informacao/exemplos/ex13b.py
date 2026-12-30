import numpy as np
from visinfo.midia import *

t, f, S = espectrograma(som_de_teste(), 8000)
print(S.shape, f[1], round(float(t[1] - t[0]), 3))
alta = f > 800
for s in (1, 3.5, 5.5):                    # frequência mais forte acima de 800 Hz
    c = np.abs(t - s).argmin()
    print(s, int(f[alta][S[alta, c].argmax()]), round(float(S[alta, c].max())))
d, c = cortes(video_de_teste())
print(len(d) + 1, c.tolist(), d.max().round(2), np.delete(d, c - 1).max().round(3))
# (513, 184) 7.8125 0.032
# 1 3109 -39
# 3.5 1164 -18
# 5.5 1835 -18
# 150 [40, 65, 120] 0.91 0.049
