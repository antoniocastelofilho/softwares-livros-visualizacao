import numpy as np
from visci.campos import feixes
from visci.grades import Grade
from visci.tensores import autos, fa, westin, fibra

for D in ([1.7, .3, .3], [1.2, 1.2, .3], [.8, .8, .8]):
    l, _ = autos(np.diag(D))
    print(fa(l).round(3), westin(l).round(3))
# 0.799 [0.609 0.    0.391]
# 0.522 [0.    0.667 0.333]
# 0.0 [0. 0. 1.]
G = Grade((0, 0, 0), (4/39, 4/39, .1), feixes())
curva, reta = fibra(G, (2.8, .15, .55)), fibra(G, (.3, 1., .55))
print(len(curva), curva[[0, -1]].round(2).tolist())   # 70 [[2.8, 0.0, 0.55], [0.01, 0.99, 0.55]]
print(len(reta), reta[[0, -1]].round(2).tolist())   # 70 [[0.0, 1.0, 0.55], [2.81, 0.01, 0.55]]
