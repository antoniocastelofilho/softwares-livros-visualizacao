"""Campos de tensores simétricos de ordem 2."""
import numpy as np


def autos(D):
    """Autovalores em ordem decrescente e autovetores nas colunas."""
    l, E = np.linalg.eigh(D)
    return l[..., ::-1], E[..., ::-1]


def fa(l):
    """Anisotropia fracionária a partir dos três autovalores."""
    m = l.mean(-1, keepdims=True)
    return np.sqrt(1.5 * ((l - m)**2).sum(-1) / np.maximum((l**2).sum(-1), 1e-300))


def westin(l):
    """Medidas linear, planar e esférica, que somam 1."""
    a, b, c = np.moveaxis(l, -1, 0)
    return np.stack([a - b, 2 * (b - c), 3 * c], -1) / (a + b + c)[..., None]


def superquadrica(cl, cp, gama=3., m=24):
    """Superquádrica de Kindlmann, com eixo de simetria em x (caso linear) ou z (planar)."""
    te, fi = np.meshgrid(np.linspace(0, 2 * np.pi, 2 * m, endpoint=False), np.linspace(0, np.pi, m), indexing="ij")
    pot = lambda s, e: np.sign(s) * abs(s)**e
    linear = cl >= cp
    a, b = ((1 - cp)**gama, (1 - cl)**gama) if linear else ((1 - cl)**gama, (1 - cp)**gama)
    s = pot(np.sin(fi), b)
    c1, c2, c3 = pot(np.cos(te), a) * s, pot(np.sin(te), a) * s, pot(np.cos(fi), b)
    P = np.stack([c3, c1, c2] if linear else [c1, c2, c3], -1).reshape(-1, 3)
    i = np.arange(2 * m)[:, None] * m + np.arange(m - 1)
    j = (np.arange(2 * m)[:, None] + 1) % (2 * m) * m + np.arange(m - 1)
    T = np.concatenate([np.stack([i, i + 1, j + 1], -1), np.stack([i, j + 1, j], -1)]).reshape(-1, 3)
    return P, T


def glifo(D, centro, escala, gama=3., m=24):
    """Glifo de um tensor: gama = 0 dá o elipsoide."""
    l, E = autos(D)
    E = E * np.where(np.arange(3) == 2, np.linalg.det(E), 1)       # base direta
    cl, cp, _ = westin(l)
    P, T = superquadrica(cl, cp, gama, m)
    return np.asarray(centro) + escala * (P * l) @ E.T, T


def fibra(D, x0, ds=.05, n=400, corte=.25, angulo=45.):
    """Trajetória do autovetor principal por x0. D é uma Grade de tensores. Para quando a
    anisotropia cai abaixo de corte ou a curva vira mais que 'angulo' por passo."""
    def e1(x, ref):
        l, E = autos(D(x))
        e = E[:, 0]
        return (e if e @ ref >= 0 else -e), fa(l)              # o sinal vem do passo anterior
    ini, a = e1(np.asarray(x0, float), np.ones(3))
    if a < corte:
        return np.array([x0])
    partes = []
    for s in (-1, 1):
        x, d, L = np.array(x0, float), s * ini, []
        for _ in range(n):
            m, _ = e1(x + ds / 2 * d, d)                       # ponto médio
            y = x + ds * m
            if not D.dentro(y):
                break
            novo, a = e1(y, m)
            if a < corte or novo @ d < np.cos(np.radians(angulo)):
                break
            L.append(y); x, d = y, novo
        partes.append(L)
    return np.array(partes[0][::-1] + [np.array(x0, float)] + partes[1])


def degenerados(g):
    """Pontos em que os dois autovalores de um campo 2x2 se igualam: zeros de (D11 - D22, 2 D12).
    Devolve (posição, delta), com delta > 0 na cunha e delta < 0 no trissetor."""
    from .grades import Grade
    from .topologia import pontos_criticos
    w = np.stack([(g.f[..., 0, 0] - g.f[..., 1, 1]) / 2, g.f[..., 0, 1]], -1)
    return [(x, float(np.linalg.det(J))) for x, J, _ in pontos_criticos(Grade(g.o, g.h, w))]
