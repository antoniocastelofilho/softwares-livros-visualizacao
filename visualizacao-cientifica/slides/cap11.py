import numpy as np
from visci import Grade
from visci.campos import feixes
from visci.tensores import autos, fa, westin, fibra

# ---- a partir daqui, o que está no slide ----
for D in ([1.7, .3, .3], [1.2, 1.2, .3], [.8, .8, .8]):
    l, _ = autos(np.diag(D))
    print(fa(l).round(3), westin(l).round(3))

G = Grade((0, 0, 0), (4/39, 4/39, .1), feixes())
curva, reta = fibra(G, (2.8, .15, .55)), fibra(G, (.3, 1., .55))
print(curva[[0, -1]], reta[[0, -1]])
