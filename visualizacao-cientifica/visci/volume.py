"""Visualização volumétrica direta por lançamento de raios."""
import numpy as np
from scipy.ndimage import map_coordinates


def caixa(o, d, a, b):
    """Parâmetros de entrada e saída dos raios o + t d na caixa [a, b]; entrada >= saída se não há."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t0, t1 = (a - o) / d, (b - o) / d
    return np.maximum(np.nanmax(np.fmin(t0, t1), -1), 0), np.nanmin(np.fmax(t0, t1), -1)


def amostra(g, x):
    """Interpolação trilinear pela SciPy, mais rápida que a da classe Grade."""
    return map_coordinates(g.f, np.moveaxis((x - g.o) / g.h, -1, 0), order=1, mode="nearest")


def transferencia(nos):
    """Tabela (4096, 4) a partir de nós (valor, r, g, b, extinção). Devolve a função valor -> RGBtau."""
    nos = np.array(nos, float)
    v = np.linspace(nos[0, 0], nos[-1, 0], 4096)
    tab = np.stack([np.interp(v, nos[:, 0], nos[:, e]) for e in range(1, 5)], -1)
    def ft(s):
        i = np.clip((s - v[0]) / (v[-1] - v[0]) * 4095 + .5, 0, 4095)
        return tab[np.asarray(i).astype(int)]
    ft.tabela, ft.v = tab, v
    return ft


def com_gradiente(ft, a, b, m0):
    """Função de transferência de duas variáveis: nos valores entre a e b, a extinção é atenuada
    por exp(-(m/m0)^2), em que m é o módulo do gradiente. Assim as fronteiras somem."""
    def ft2(s, m):
        q = ft(s).copy()
        q[..., 3] *= np.where((s > a) & (s < b), np.exp(-(m / m0)**2), 1)
        return q
    ft2.duas = True
    return ft2


def opaco(tau, dt):
    """Opacidade de um trecho de comprimento dt com extinção tau."""
    return 1 - np.exp(-tau * dt)


def lanca(cam, g, ft, dt, grad=None, luz=None, fundo=1., corte=.99, mat=(.35, .65, .25, 25)):
    """Imagem do volume g com a função de transferência ft, da frente para trás.
    grad: grade do gradiente, para iluminação. corte: opacidade em que o raio termina."""
    from .imagem import phong, unit
    o, d = cam.raios()
    H, W = o.shape[:2]
    o, d = o.reshape(-1, 3), d.reshape(-1, 3)
    t0, t1 = caixa(o, d, g.o, g.o + g.h * (g.n - 1))
    C, A = np.zeros((len(o), 3)), np.zeros(len(o))
    vivo = np.flatnonzero(t1 > t0)
    luz = unit(cam.w + .5 * cam.v - .5 * cam.u) if luz is None else unit(np.array(luz, float))
    k = 0; lanca.amostras = 0
    while len(vivo):
        t = t0[vivo] + (k + .5) * dt
        vivo = vivo[(t < t1[vivo]) & (A[vivo] < corte)]
        t = t0[vivo] + (k + .5) * dt
        x = o[vivo] + t[:, None] * d[vivo]
        lanca.amostras += len(vivo)
        s = amostra(g, x)
        if getattr(ft, "duas", False):
            v = np.stack([map_coordinates(grad.f[..., e], ((x - g.o) / g.h).T, order=1) for e in range(3)], -1)
            q = ft(s, np.linalg.norm(v, axis=1))
        else:
            q = ft(s)
        cor, a = q[:, :3], opaco(q[:, 3], dt)
        ver = a > 1e-4
        if grad is not None and ver.any():
            n = -np.stack([map_coordinates(grad.f[..., e], ((x[ver] - g.o) / g.h).T, order=1) for e in range(3)], -1)
            cor = cor.copy(); cor[ver] = phong(unit(n), -d[vivo][ver], luz, cor[ver], *mat)
        peso = (1 - A[vivo]) * a
        C[vivo] += peso[:, None] * cor
        A[vivo] += peso
        k += 1
    return (C + (1 - A)[:, None] * fundo).reshape(H, W, 3), A.reshape(H, W)


def projecao(cam, g, dt, modo="max"):
    """Projeção de intensidade máxima ('max') ou média ('media')."""
    o, d = cam.raios()
    t0, t1 = caixa(o, d, g.o, g.o + g.h * (g.n - 1))
    n = max(int(np.ceil((t1 - t0).max() / dt)), 1)
    S = np.full(t0.shape, g.f.min(), float) if modo == "max" else np.zeros(t0.shape)
    for k in range(n):
        t = t0 + (k + .5) * dt
        m = t < t1
        s = amostra(g, o[m] + t[m][:, None] * d[m])
        S[m] = np.maximum(S[m], s) if modo == "max" else S[m] + s * dt
    if modo == "media":
        S = np.where(t1 > t0, S / np.maximum(t1 - t0, dt), g.f.min())
    return S


def compoe(cor, a):
    """Composição da frente para trás de amostras (n, 3) com opacidades (n,)."""
    C, A = np.zeros(3), 0.
    for c, x in zip(cor, a):
        C = C + (1 - A) * x * c
        A = A + (1 - A) * x
    return C, A


def pre_integra(ft, dt, n=128, m=64):
    """Tabela (n, n, 4) de cor associada e opacidade de um trecho em que o valor vai de
    v[i] a v[j] linearmente."""
    v = np.linspace(ft.v[0], ft.v[-1], n)
    w = (np.arange(m) + .5) / m
    s = v[:, None, None] * (1 - w) + v[None, :, None] * w
    q = ft(s)
    a = opaco(q[..., 3], dt / m)
    T = np.cumprod(np.concatenate([np.ones((n, n, 1)), 1 - a], -1), -1)      # transparência acumulada
    return np.concatenate([(q[..., :3] * (T[..., :-1] * a)[..., None]).sum(2), 1 - T[..., -1:]], -1), v


def lanca_pre(cam, g, ft, dt, fundo=1., n=256):
    """Lançamento de raios com pré-integração, sem iluminação."""
    tab, v = pre_integra(ft, dt, n)
    ind = lambda s: np.clip((s - v[0]) / (v[-1] - v[0]) * (n - 1) + .5, 0, n - 1).astype(int)
    o, d = cam.raios()
    t0, t1 = caixa(o, d, g.o, g.o + g.h * (g.n - 1))
    C, A = np.zeros(t0.shape + (3,)), np.zeros(t0.shape)
    antes = ind(amostra(g, o + np.where(t1 > t0, t0, 0)[..., None] * d))
    for k in range(int(np.ceil(max((t1 - t0).max(), 0) / dt))):
        t = np.minimum(t0 + (k + 1) * dt, t1)
        m = t0 + k * dt < t1
        depois = antes.copy(); depois[m] = ind(amostra(g, o[m] + t[m][:, None] * d[m]))
        q = tab[antes[m], depois[m]]
        C[m] += (1 - A[m])[:, None] * q[:, :3]
        A[m] += (1 - A[m]) * q[:, 3]
        antes = depois
    return C + (1 - A)[..., None] * fundo, A


def splatting(g, ft, tam, raio=1.5):
    """Projeção ortográfica por fatias: cada plano z da grade é ampliado por um núcleo gaussiano
    e composto de trás para a frente (o observador está em z maior)."""
    from scipy.ndimage import zoom, gaussian_filter
    esc = tam / g.n[0]
    img = np.ones((tam, int(round(g.n[1] * esc)), 3))
    for k in range(g.n[2]):
        q = ft(g.f[..., k]); a = opaco(q[..., 3], g.h[2])
        Q = np.concatenate([q[..., :3] * a[..., None], a[..., None]], -1)
        Q = np.stack([gaussian_filter(zoom(Q[..., e], esc, order=0), raio * esc / 3) for e in range(4)], -1)
        img = Q[..., :3] + (1 - Q[..., 3:]) * img
    return np.swapaxes(img, 0, 1)[::-1]
