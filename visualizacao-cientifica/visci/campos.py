"""Campos analíticos usados nos exemplos. Pontos são matrizes (..., d)."""
import numpy as np

HORA = .036      # 1 m/s em unidades de 100 km por hora


class Furacao:
    """Furacão sintético em [-3, 3]^2 x [0, 1.5]; comprimentos em 100 km, vento em m/s.
    O vento tem divergência nula, e a pressão está em equilíbrio com o giro."""
    def __init__(self, V=50., R=.5, H=1.5, a=40., s=.45, r0=.25, passa=(6., 2.)):
        self.V, self.R, self.H, self.a, self.s, self.r0 = V, R, H, a, s, r0
        self.passa = np.array(passa, float)

    def _local(self, x, t):
        x = np.asarray(x, float)
        c = self.passa * HORA * t                       # o centro acompanha a corrente
        X, Y = x[..., 0] - c[0], x[..., 1] - c[1]
        z = x[..., 2] if x.shape[-1] == 3 else np.zeros(X.shape)
        return X, Y, z, X**2 + Y**2

    def pressao(self, x, t=0.):
        """Pressão em hPa, descontada a variação hidrostática."""
        X, Y, z, r2 = self._local(x, t)
        k = 1 - .6 * z / self.H
        return 1010 - .5 * 1.15 * self.V**2 * np.e * np.exp(-r2 / self.R**2) * k**2 / 100

    def vento(self, x, t=0.):
        X, Y, z, r2 = self._local(x, t)
        giro = self.V / self.R * np.exp(.5 - r2 / (2 * self.R**2)) * (1 - .6 * z / self.H)
        g = self.a * np.exp(-r2 / (2 * self.s**2))
        m = np.pi / self.H
        rad = -g * (r2 - self.r0**2) * m * np.cos(m * z)    # u_r / r: fora do olho, entra embaixo
        u = -giro * Y + rad * X + self.passa[0]
        v = giro * X + rad * Y + self.passa[1]
        if np.shape(x)[-1] == 2:
            return np.stack([u, v], -1)
        w = g * (4 * r2 - 2 * self.r0**2 - r2 * (r2 - self.r0**2) / self.s**2) * np.sin(m * z)
        return np.stack([u, v, w], -1)

    def nuvem(self, x, t=0.):
        """Água condensada (g/kg): parede do olho, dois braços espirais e a capa superior."""
        X, Y, z, r2 = self._local(x, t)
        r = np.sqrt(r2) + 1e-9
        alto = np.clip(z / self.H, 0, 1)
        perfil = np.sin(np.pi * np.clip(alto * .92 + .06, 0, 1))
        olho = 1.6 * np.exp(-((r - .55 - .25 * alto) / .17)**2)
        fase = 2 * (np.arctan2(Y, X) - 2.2 * np.log(r))
        braco = np.exp(3 * (np.cos(fase) - 1)) * np.exp(-((r - 1.4) / .75)**2) * (r > .3)
        capa = .5 * np.exp(-((alto - .85) / .1)**2) * np.exp(-(r / 1.5)**4) * (1 - np.exp(-(r / .55)**4))
        return perfil * (olho + 1.1 * braco) + capa


def marschner_lobb(x, alfa=.25, fm=6.):
    """Sinal de teste de Marschner e Lobb em [-1, 1]^3, com valores em [0, 1]."""
    r = np.hypot(x[..., 0], x[..., 1])
    rho = np.cos(2 * np.pi * fm * np.cos(np.pi * r / 2))
    return (1 - np.sin(np.pi * x[..., 2] / 2) + alfa * (1 + rho)) / (2 * (1 + alfa))


def giro_duplo(x, t=0., A=.1, eps=.25, w=2 * np.pi / 10):
    """Giro duplo dependente do tempo em [0, 2] x [0, 1]."""
    a = eps * np.sin(w * t)
    X, Y = x[..., 0], x[..., 1]
    f = a * X**2 + (1 - 2 * a) * X
    df = 2 * a * X + 1 - 2 * a
    return np.stack([-np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * Y),
                     np.pi * A * np.cos(np.pi * f) * np.sin(np.pi * Y) * df], -1)


def abc(x, A=3**.5, B=2**.5, C=1.):
    """Escoamento de Arnold, Beltrami e Childress, periódico em [0, 2 pi]^3."""
    X, Y, Z = x[..., 0], x[..., 1], x[..., 2]
    return np.stack([A * np.sin(Z) + C * np.cos(Y), B * np.sin(X) + A * np.cos(Z),
                     C * np.sin(Y) + B * np.cos(X)], -1)


def cabeca(n=96):
    """Tomografia sintética em [-1, 1]^3, em unidades Hounsfield: ar, pele, osso, cérebro e tumor."""
    e = np.linspace(-1, 1, n)
    X, Y, Z = np.meshgrid(e, e, e, indexing="ij")
    elip = lambda a, b, c, x0=0., y0=0., z0=0.: np.sqrt(((X-x0)/a)**2 + ((Y-y0)/b)**2 + ((Z-z0)/c)**2)
    liso = lambda d: 1 / (1 + np.exp(np.clip(d, -1, 1) * 1.1 * n))      # borda de um a dois voxels
    fora, osso, dentro = elip(.72, .88, .92), elip(.64, .80, .84), elip(.56, .72, .76)
    f = np.full(X.shape, -1000.)
    f += 1040 * liso(.8 * (fora - 1))                          # pele e músculo: 40
    f += 960 * (liso(.7 * (osso - 1)) - liso(.6 * (dentro - 1)))      # crânio: 1000
    f -= 30 * liso(.2 * (elip(.12, .30, .16, .16, 0, .1) - 1)) + 30 * liso(.2 * (elip(.12, .30, .16, -.16, 0, .1) - 1))
    f += 50 * liso(.15 * (elip(.15, .15, .15, .25, -.35, .25) - 1))          # tumor: 90
    for s in (-1, 1):                                                  # órbitas
        f -= 900 * liso(.16 * (elip(.16, .18, .15, .27 * s, .80, -.05) - 1)) * (f > 300)
    return f


def feixes(n=(40, 40, 12)):
    """Campo de tensores de difusão (1e-3 mm^2/s): um feixe reto e um curvo que se cruzam.
    Devolve os tensores (nx, ny, nz, 3, 3) na caixa [0, 4] x [0, 4] x [0, 1.1]."""
    x, y, z = np.meshgrid(*[np.linspace(0, b, m) for b, m in zip((4, 4, 1.1), n)], indexing="ij")
    D = np.zeros(x.shape + (3, 3)) + .8 * np.eye(3)
    def soma(dentro, d):
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        F = .3 * np.eye(3) + 1.4 * d[..., :, None] * d[..., None, :]
        D[dentro] = F[dentro]
        return F
    r = np.hypot(x, y)
    arco = (abs(r - 2.8) < .45) & (abs(z - .55) < .4)
    reto = (abs(y - 1.) < .4) & (abs(z - .55) < .4)
    A = soma(arco, np.stack([-y, x, 0 * x], -1) + 1e-12)
    B = soma(reto, np.stack([1 + 0 * x, 0 * x, 0 * x], -1))
    D[arco & reto] = (.5 * (A + B))[arco & reto]
    return D
