import numpy as np
from visinfo.dados import ANSCOMBE as A

for i, j in [(0, 1), (0, 2), (0, 3), (4, 5)]:
    x, y = A[:, i], A[:, j]
    b, a = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    print(*(f"{v:.2f}" for v in (x.mean(), y.mean(), x.var(ddof=1), y.var(ddof=1), a, b, r)))
# 9.00 7.50 11.00 4.13 3.00 0.50 0.82
# 9.00 7.50 11.00 4.13 3.00 0.50 0.82
# 9.00 7.50 11.00 4.12 3.00 0.50 0.82
# 9.00 7.50 11.00 4.12 3.00 0.50 0.82
