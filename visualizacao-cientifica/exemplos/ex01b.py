import numpy as np
from visci.grades import inverte_bilinear, baricentricas

Q = np.array([[0, 0], [2, .2], [2.5, 1.8], [-.3, 1]])          # q00, q10, q11, q01
u, v = inverte_bilinear(Q, np.array([1.2, .9]))
print(u.round(4), v.round(4))   # 0.557 0.5911
N = np.array([(1-u)*(1-v), u*(1-v), u*v, (1-u)*v])
print(N @ Q, N @ [10, 20, 40, 30])   # [1.2 0.9] 27.391274788900162
print(baricentricas(Q[None, :3], np.array([[1.4, .5]])).round(3))   # [[0.358 0.41  0.232]]
