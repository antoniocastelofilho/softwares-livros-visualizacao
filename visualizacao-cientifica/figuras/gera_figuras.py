"""Gera as figuras do livro e imprime os números citados no texto.
Uso: python figuras/gera_figuras.py [cap0 cap1 ...]
Grava em figuras/saida."""
import logging, pathlib, sys, time
logging.disable(logging.WARNING)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from visci import (Furacao, Grade, arvore as ar, campos, contorno as ct, cor, grades as gd, grandes as gr,
                   ilustra as il, imagem as im, iso, linhas as li, reais, tensores as tn, textura as tx, topologia as tp,
                   volume as vo)
from visci.imagem import Camera, desenha, unit

SAIDA = pathlib.Path(__file__).resolve().parent / "saida"
AZUL, LAR, VERM, CINZA, CLARO = "#1f5fa8", "#c96a10", "#b3202a", "#6b6b6b", "#dce8f5"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.frameon": False, "image.interpolation": "none",
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 3,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "savefig.dpi": 300})
LARG = 6.2
SEQ, DIV = ListedColormap(cor.SEQ), ListedColormap(cor.DIV)
JET = ListedColormap(cor.arco_iris(np.linspace(0, 1, 256)))
F = Furacao()
CX = (-3, 3, -3, 3)
NUV = Grade.amostra(F.nuvem, (-3, -3, 0), (3, 3, 1.5), (129, 129, 41))
FTN = vo.transferencia([(0, 1, 1, 1, 0), (.12, 1, 1, 1, 0), (.6, .95, .95, 1, 4), (2, 1, 1, 1, 12)])


class Virgula(matplotlib.ticker.ScalarFormatter):
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", "{,}")


def salva(fig, nome):
    for a in fig.axes:
        for e in (a.xaxis, a.yaxis):
            if type(e.get_major_formatter()) is matplotlib.ticker.ScalarFormatter:
                e.set_major_formatter(Virgula())
    fig.savefig(SAIDA / f"{nome}.pdf")
    plt.close(fig)


def limpa(ax, titulo=None):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if titulo:
        ax.set_title(titulo)


def quadro(ax, I, titulo=None, **k):
    ax.imshow(np.clip(I, 0, 1) if I.ndim == 3 else I, **k); limpa(ax, titulo)


def paineis(n, alt, lin=1, larg=LARG, **k):
    return plt.subplots(lin, n, figsize=(larg, alt), layout="constrained", **k)


def segmentos(ax, s, cor_=AZUL, lw=.8, **k):
    ax.add_collection(LineCollection(s, colors=cor_, linewidths=lw, **k))


def setas(ax, L, cor_="k", esc=9, cada=1):
    """Uma seta no meio de cada linha."""
    for l in L[::cada]:
        m = len(l) // 2
        if m > 1:
            ax.annotate("", l[m + 1], l[m - 1], arrowprops=dict(arrowstyle="-|>", color=cor_, lw=.5, mutation_scale=esc, shrinkA=0, shrinkB=0))


def campo(ax, f, a=(-3, -3), b=(3, 3), n=300, **k):
    x, y = np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)
    Z = f(np.stack(np.meshgrid(x, y), -1))
    h = ax.imshow(Z, origin="lower", extent=(a[0], b[0], a[1], b[1]), interpolation="bilinear", **k)
    return h


def caixa3(ax, P0, P1, cam, **k):
    c = np.array([[P0[e] if not q >> e & 1 else P1[e] for e in range(3)] for q in range(8)], float)
    p, _ = cam.projeta(c)
    for a, b in iso.ARESTAS:
        ax.plot(*p[[a, b]].T, **{"color": CINZA, "lw": .5, **k})


# --------------------------------------------------------------------------------------- capítulo 0
def cap0():
    pr = F.pressao
    g = Grade.amostra(pr, (-1.5, -1.5), (1.5, 1.5), (25, 25))
    fig, ax = paineis(3, 2.1)
    X = g.pontos().reshape(-1, 2)
    ax[0].scatter(*X.T, c=g.f.ravel(), s=5, cmap=SEQ); ax[0].set_aspect("equal"); limpa(ax[0], "625 números")
    gg = Grade.amostra(pr, (-1.5, -1.5), (1.5, 1.5), (25, 25))
    campo(ax[1], gg, (-1.5, -1.5), (1.5, 1.5), cmap=SEQ); limpa(ax[1], "um campo, por interpolação")
    h = campo(ax[2], pr, (-1.5, -1.5), (1.5, 1.5), cmap=SEQ)
    f = Grade.amostra(pr, (-1.5, -1.5), (1.5, 1.5), (121, 121))
    for c in range(975, 1010, 5):
        segmentos(ax[2], ct.marching_squares(f, c), "w", .8)
    limpa(ax[2], "cores e isolinhas")
    cb = fig.colorbar(h, ax=ax[2], shrink=.8); cb.set_label("pressão (hPa)"); cb.outline.set_visible(False)
    salva(fig, "cap0_processo")

    fig, ax = paineis(3, 1.75)
    P, T = iso.marching_cubes(NUV, .6)
    cam = Camera((4.4, -7, 6), (0, 0, .45), abertura=26, tam=(520, 400))
    ceu = np.array([.32, .47, .66])
    quadro(ax[0], desenha(cam, P, T, cor=(.85, .88, .93)), "isossuperfície, 0,6 g/kg")
    I, _ = vo.lanca(cam, NUV, FTN, .03, NUV.gradiente(), fundo=ceu)
    quadro(ax[1], I, "volume direto")
    k = np.abs(NUV.pontos()[0, :, 0, 1]).argmin()
    corte = NUV.f[:, k].T
    ax[2].imshow(corte, origin="lower", extent=(-3, 3, 0, 1.5), cmap=SEQ, interpolation="bilinear", aspect=2.6)
    limpa(ax[2], "corte vertical")
    print("cap0 triângulos", len(T), "chi", iso.euler(T))
    salva(fig, "cap0_volume")

    v = F.vento
    fig, ax = paineis(4, 1.85)
    e = np.linspace(-2.7, 2.7, 15); XX = np.stack(np.meshgrid(e, e), -1); V = v(XX); m = np.linalg.norm(V, axis=-1)
    ax[0].quiver(XX[..., 0], XX[..., 1], V[..., 0], V[..., 1], m, cmap=SEQ, clim=(0, 65), scale=330, width=.012)
    L = li.semeia(v, (-3, -3), (3, 3), .22)
    for l in L:
        ax[1].plot(*l.T, color=AZUL, lw=.6)
    setas(ax[1], [l for l in L if len(l) > 20], AZUL, 6, 2)
    n = (420, 420); V = tx.direcoes(v, (-3, -3), (3, 3), n)
    I = tx.contraste(tx.lic(V, tx.ruido(n), 18))
    ax[2].imshow(I.T, origin="lower", cmap="gray", extent=CX)
    gv = Grade.amostra(v, (-3, -3), (3, 3), (121, 121)); cr = tp.pontos_criticos(gv)
    for s, sai in tp.separatrizes(v, cr, 1e-3, .02, 900, lambda y: np.all(abs(y) < 3)):
        ax[3].plot(*s.T, color=LAR if sai else AZUL, lw=.9)
    for x, _, t in cr:
        ax[3].plot(*x, "X" if t == "sela" else "o", color=VERM if t != "sela" else "k", ms=5)
    for a, t in zip(ax, ("setas", "linhas de corrente", "textura (LIC)", "esqueleto")):
        a.set_aspect("equal"); a.set_xlim(-3, 3); a.set_ylim(-3, 3); limpa(a, t)
    salva(fig, "cap0_vento")

    fig, ax = paineis(2, 2.3, width_ratios=(1, 1))
    malhas, cores = [], []
    e = np.linspace(-1.3, 1.3, 9)
    for x in e:
        for y in e:
            p = np.array([x, y, .05]); d = 1e-4
            J = np.stack([(v(p + d * k) - v(p - d * k)) / (2 * d) for k in np.eye(3)], -1)
            S = (J + J.T) / 2; D = np.eye(3) + 2.2 * S / 200; D = (D + D.T) / 2
            l, E = np.linalg.eigh(D); l = np.maximum(l, .15)
            D = E @ np.diag(l) @ E.T
            malhas.append(tn.glifo(D, p, .085)); cores.append(np.linalg.norm(S))
    P, T, q = li.junta(malhas)
    cam = Camera((0, -3.5, 5.2), (0, 0, 0), abertura=30, tam=(560, 440))
    quadro(ax[0], desenha(cam, P, T, cor=cor.aplica(np.array(cores)[q], cor.SEQ)), "deformação do vento perto do solo")
    ini = [[.55 * np.cos(a), .55 * np.sin(a), z] for z in (.08,) for a in np.linspace(0, 2 * np.pi, 7)[:-1]]
    ini += [[1.6 * np.cos(a), 1.6 * np.sin(a), 1.3] for a in np.linspace(0, 2 * np.pi, 5)[:-1]]
    F0 = Furacao(passa=(0, 0)); tubos, vel = [], []
    for s in ini:
        l = li.linha_corrente(F0.vento, s, .03, 420, lambda y: np.all(abs(y[:2]) < 2.6) and .01 < y[2] < 1.49)
        if len(l) > 5:
            tubos.append(li.tubo(l, .018, 7)); vel.append(np.repeat(np.linalg.norm(F0.vento(l), axis=1), 7))
    P, T, _ = li.junta(tubos)
    cam = Camera((3, -6, 3.6), (0, 0, .65), abertura=30, tam=(560, 440))
    quadro(ax[1], desenha(cam, P, T, cor=cor.aplica(np.concatenate(vel), cor.SEQ, 0, 60)), "tubos de corrente no espaço")
    salva(fig, "cap0_espaco")
    mapa()


def mapa():
    fig, ax = plt.subplots(figsize=(LARG, 2.9)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 48)
    def cx(x, y, w, t, c=CLARO, h=5.6):
        ax.add_patch(plt.matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.3,rounding_size=1", fc=c, ec="none"))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.5)
        return x, y + h / 2, x + w
    def seta(a, b, c=CINZA, **k):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=c, lw=.8, mutation_scale=8, **k))
    d = cx(0, 22, 14, "dados e\ngrades (1)", h=8)
    lin = [("escalar no plano", "cores (3), isolinhas, relevo (4)"),
           ("escalar no espaço", "isossuperfícies (5), volume (6, 7)"),
           ("vetorial", "linhas (8), texturas (9)"),
           ("tensorial", "glifos e fibras (11)")]
    for i, (a, b) in enumerate(lin):
        y = 38 - i * 9.6
        p = cx(18.5, y, 19, a); q = cx(41.5, y, 36, b)
        seta((d[2] + .5, d[1]), (p[0] - .5, p[1])); seta((p[2] + .5, p[1]), (q[0] - .5, q[1]))
        seta((q[2] + .5, q[1]), (83, 26))
    cx(84, 21, 16, "imagem (2)\ne sistemas\n(15)", h=10)
    cx(18.5, 0, 59, "estrutura: topologia vetorial (10) e escalar (12)", "#f6e3d0")
    ax.text(91, 36.5, "ilustração (13)\ntempo e escala (14)", ha="center", fontsize=8, color=CINZA)
    ax.text(91, 14, "validação (16)", ha="center", fontsize=8, color=LAR)
    ax.plot([91, 91, 7], [12.5, -3.5, -3.5], color=LAR, lw=.8); seta((7, -3.6), (7, 21), LAR); ax.set_ylim(-4.5, 48)
    salva(fig, "cap0_mapa")


# --------------------------------------------------------------------------------------- capítulo 1
def cap1():
    fig, ax = paineis(4, 1.75)
    n = 9; e = np.linspace(0, 1, n)
    def grade(a, X, c=AZUL):
        for i in range(X.shape[0]): a.plot(*X[i].T, color=c, lw=.7)
        for j in range(X.shape[1]): a.plot(*X[:, j].T, color=c, lw=.7)
    U = np.stack(np.meshgrid(e, e, indexing="ij"), -1); grade(ax[0], U)
    s = e**1.8; grade(ax[1], np.stack(np.meshgrid(s, s, indexing="ij"), -1))
    r, t = np.meshgrid(1 + e, np.pi / 2 * e, indexing="ij"); grade(ax[2], np.stack([r * np.cos(t), r * np.sin(t)], -1) / 2)
    from scipy.spatial import Delaunay
    rng = np.random.default_rng(4); a = np.linspace(0, 2 * np.pi, 21)[:-1]
    c = np.column_stack([.5 + .5 * np.cos(a), .5 + .5 * np.sin(a)])
    P = [q for q in rng.random((900, 2)) if np.linalg.norm(q - .5) < .42]
    Q = list(c)
    for q in P:
        if min(np.linalg.norm(np.array(Q) - q, axis=1)) > .13: Q.append(q)
    Q = np.array(Q); D = Delaunay(Q)
    ax[3].triplot(*Q.T, D.simplices, color=AZUL, lw=.7)
    for a, t in zip(ax, ("uniforme", "retilínea", "curvilínea", "não estruturada")):
        a.set_aspect("equal"); limpa(a, t); a.set_xlim(-.03, 1.03); a.set_ylim(-.03, 1.03)
    salva(fig, "cap1_grades")

    m = campos.marschner_lobb; g = Grade.amostra(m, [-1]*3, [1]*3, [40]*3)
    e = np.linspace(-1, 1, 420); S = np.stack([*np.meshgrid(e, e), np.zeros((420, 420))], -1)
    perto = lambda x: g.f[tuple(np.moveaxis(np.rint((x - g.o) / g.h).astype(int), -1, 0))]
    fig, ax = paineis(4, 1.8)
    ref = m(S)
    for a, q, t in zip(ax, (m, perto, g, lambda x: gd.cubica(g, x)), ("exato", "vizinho mais próximo", "trilinear", "cúbico")):
        I = q(S); print("ML", t, np.sqrt(np.mean((I - ref)**2)).round(4)); quadro(a, I, t, cmap="gray", vmin=ref.min(), vmax=ref.max())
    salva(fig, "cap1_interp")

    fig, ax = paineis(2, 1.7); x = np.linspace(0, 1, 1000)
    f = lambda k: lambda x: np.cos(2 * np.pi * k * x)
    for a, n, t in ((ax[0], 25, "24 intervalos: a onda aparece"), (ax[1], 11, "10 intervalos: aparece outra onda")):
        a.plot(x, f(9)(x), color="#a9a9a9", lw=.8); s = np.linspace(0, 1, n)
        a.plot(s, f(9)(s), "o-", color=LAR, lw=1.2, ms=3.5); a.set_title(t, loc="left"); a.set_xlabel("$x$"); a.set_yticks([-1, 0, 1]); a.set_ylim(-1.15, 1.15)
    salva(fig, "cap1_alias")

    rng = np.random.default_rng(2); P = rng.uniform(-3, 3, (60, 2)); fp = F.pressao(P)
    e = np.linspace(-3, 3, 160); X = np.stack(np.meshgrid(e, e), -1)
    D = Delaunay(P)
    def linear(x):
        q = D.find_simplex(x); T = D.transform[np.maximum(q, 0)]
        b = np.einsum("...ij,...j->...i", T[..., :2, :], x - T[..., 2, :]); b = np.concatenate([b, 1 - b.sum(-1, keepdims=True)], -1)
        r = (fp[D.simplices[np.maximum(q, 0)]] * b).sum(-1); r[q < 0] = np.nan; return r
    fig, ax = paineis(4, 1.75, sharex=True, sharey=True); ex = F.pressao(X)
    for a, q, t in zip(ax, (F.pressao, linear, lambda x: gd.shepard(P, fp, x), lambda x: gd.rbf(P, fp, x.reshape(-1, 2)).reshape(x.shape[:-1])),
                       ("exato", "linear em triângulos", "Shepard", "placas finas")):
        I = q(X); print("espalhados", t, np.sqrt(np.nanmean((I - ex)**2)).round(2))
        a.imshow(I, origin="lower", extent=CX, cmap=SEQ, vmin=970, vmax=1012)
        if t != "exato": a.plot(*P.T, "w.", ms=1.8)
        limpa(a, t)
    salva(fig, "cap1_espalhados")


# --------------------------------------------------------------------------------------- capítulo 2
def toro(n=48):
    f = lambda x: .4 - np.hypot(np.hypot(x[..., 0], x[..., 1]) - 1, x[..., 2])
    return iso.marching_cubes(Grade.amostra(f, [-1.6]*3, [1.61]*3, [n]*3), 0)


def cap2():
    fig, ax = plt.subplots(figsize=(LARG, 1.6)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 26)
    for i, (t, s) in enumerate((("aquisição", "medir, simular"), ("filtragem", "recortar, suavizar,\nreamostrar"),
                                ("mapeamento", "cores, isolinhas,\nglifos, volumes"), ("renderização", "câmera, luz,\nvisibilidade"))):
        x = 1 + i * 25.7
        ax.add_patch(plt.matplotlib.patches.FancyBboxPatch((x, 11), 18, 6, boxstyle="round,pad=.4", fc=CLARO, ec="none"))
        ax.text(x + 9, 14, t, ha="center", va="center", fontsize=9); ax.text(x + 9, 7.5, s, ha="center", va="top", fontsize=8, color=CINZA)
        if i < 3: ax.annotate("", (x + 25, 14), (x + 18.7, 14), arrowprops=dict(arrowstyle="-|>", color=CINZA, lw=.8, mutation_scale=8))
    ax.annotate("", (8, 18), (88, 18), arrowprops=dict(arrowstyle="-|>", color=LAR, lw=.8, mutation_scale=8, connectionstyle="arc3,rad=.05"))
    ax.set_ylim(0, 26); ax.text(48, 23.5, "o usuário pergunta de novo", ha="center", va="center", fontsize=8, color=LAR)
    salva(fig, "cap2_processo")

    P, T = toro(); cam = Camera((3, -4, 3.2), (0, 0, 0), abertura=32, tam=(400, 330)); c = (.86, .6, .35)
    fig, ax = paineis(4, 1.4)
    P0, T0 = toro(16)
    quadro(ax[0], desenha(cam, P0, T0, c, ka=1, kd=0, ks=0), "só ambiente")
    quadro(ax[1], desenha(cam, P0, T0, c, N=False), "normal da face")
    quadro(ax[2], desenha(cam, P0, T0, c), "normal interpolada")
    quadro(ax[3], desenha(cam, P, T, c), "malha 3 vezes mais fina")
    print("toro", len(T0), len(T)); salva(fig, "cap2_luz")

    cubos = [np.array([x, y, 0.]) for x in (-1.2, 0, 1.2) for y in np.arange(0, 7.2, 1.2)]
    K = np.array([[c & 1, c >> 1 & 1, c >> 2 & 1] for c in range(8)]) * .8
    fc = np.array([t for q in iso.FACES for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])
    P, T, _ = li.junta([(K + o, fc) for o in cubos])
    fig, ax = paineis(3, 1.45)
    for a, ab, t in zip(ax, (60, 20, 0), ("abertura de 60°", "abertura de 20°", "ortográfica")):
        alvo = np.array([.4, 3.4, .3]); d = unit(np.array([.35, -1, .55])); r = 0 if not ab else 3.7 / np.tan(np.radians(ab / 2))
        cam = Camera(alvo + d * (r or 12), alvo, abertura=ab, altura=6.6 if not ab else None, tam=(420, 290))
        quadro(a, desenha(cam, P, T, (.55, .68, .85), N=False), t)
    salva(fig, "cap2_projecao")


# --------------------------------------------------------------------------------------- capítulo 3
def cap3():
    mapas = [("arco-íris", JET), ("cinza", ListedColormap(np.repeat(np.linspace(0, 1, 256)[:, None], 3, 1))), ("sequencial", SEQ), ("divergente", DIV)]
    fig, ax = plt.subplots(2, 4, figsize=(LARG, 2.0), layout="constrained", height_ratios=(1, 4), sharex=True)
    for j, (t, m) in enumerate(mapas):
        c = m(np.linspace(0, 1, 256))[:, :3]; L = cor.lab(c)
        ax[0, j].imshow(c[None], aspect="auto", extent=(0, 1, 0, 1)); limpa(ax[0, j], t)
        ax[1, j].plot(np.linspace(0, 1, 256), L[:, 0], color="k", lw=1.2); ax[1, j].set_ylim(0, 105); ax[1, j].set_xticks([0, .5, 1], ["0", "0,5", "1"])
        if j: ax[1, j].set_yticklabels([])
    ax[1, 0].set_ylabel("luminosidade $L^*$"); fig.supxlabel("valor normalizado", fontsize=9)
    salva(fig, "cap3_mapas")

    e = np.linspace(-1, 1, 300); X, Y = np.meshgrid(e, e); f = np.exp(-(X**2 + 1.6 * Y**2) * 1.3) + .035 * np.sin(17 * X) * (abs(Y + .05) < .6)
    fig, ax = paineis(4, 1.7)
    for a, (t, m) in zip(ax, mapas[:3]): a.imshow(f, cmap=m, origin="lower"); limpa(a, t)
    a = ax[3]; c = cor.deuteranopia(JET(f / f.max())[..., :3]); quadro(a, c, "arco-íris, sem cones M", origin="lower")
    salva(fig, "cap3_erro")

    fig, ax = paineis(3, 1.75, width_ratios=(1, 1, 1.1))
    fig.get_layout_engine().set(wspace=.09)
    g = Grade.amostra(lambda x: F.vento(x)[..., 0], (-3, -3), (3, 3), (300, 300)); m = abs(g.f).max()
    for a, k, t in ((ax[0], dict(vmin=g.f.min(), vmax=g.f.max()), "branco no meio do intervalo"), (ax[1], dict(vmin=-m, vmax=m), "branco no zero")):
        h = a.imshow(g.f.T, origin="lower", extent=CX, cmap=DIV, **k); limpa(a, t)
    cb = fig.colorbar(h, ax=ax[1], shrink=.85); cb.set_label("vento para leste (m/s)"); cb.outline.set_visible(False)
    s = np.arange(0, 256); ax[2].plot(s, cor.linear(s / 255), color="k", lw=1.2); ax[2].plot([188] , [cor.linear(188 / 255)], "o", color=LAR, ms=4)
    ax[2].annotate("188 emite metade\nda luz de 255", (188, .5), (25, .72), fontsize=8, color=LAR, arrowprops=dict(arrowstyle="-", color=LAR, lw=.6))
    ax[2].set_xlabel("valor sRGB"); ax[2].set_ylabel("luz emitida"); ax[2].set_xticks([0, 64, 128, 192, 255]); ax[2].set_yticks([0, .25, .5, .75, 1], ["0", "0,25", "0,5", "0,75", "1"])
    print("linear 128, 188", cor.linear(np.array([128, 188]) / 255)); salva(fig, "cap3_zero")


# --------------------------------------------------------------------------------------- capítulo 4
def cap4():
    fig, ax = plt.subplots(2, 8, figsize=(LARG, 1.75), layout="constrained")
    for k, a in enumerate(ax.ravel()):
        f = np.array([1. if k >> q & 1 else -1. for q in range(4)])
        g = Grade((0, 0), (1, 1), np.array([[f[0], f[3]], [f[1], f[2]]]))
        a.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color=CINZA, lw=.6)
        s = ct.marching_squares(g, 0, False); segmentos(a, s, LAR, 1.6)
        for q, (x, y) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
            a.plot(x, y, "o", ms=4.5, mfc=AZUL if f[q] > 0 else "w", mec=AZUL, mew=.8)
        a.set_aspect("equal"); a.set_xlim(-.2, 1.2); a.set_ylim(-.2, 1.2); limpa(a); a.set_xlabel(str(k), fontsize=8, labelpad=1)
    salva(fig, "cap4_casos")

    fig, ax = paineis(3, 1.95)
    f0, f1, f2, f3 = 1., -.6, .7, -.8                 # valores nos cantos, em sentido anti-horário
    e = np.linspace(0, 1, 201); X, Y = np.meshgrid(e, e, indexing="ij")
    Z = f0*(1-X)*(1-Y) + f1*X*(1-Y) + f2*X*Y + f3*(1-X)*Y
    sela = (f0*f2 - f1*f3) / (f0 + f2 - f1 - f3); print("sela", sela, "em", (f0 - f3)/(f0+f2-f1-f3), (f0-f1)/(f0+f2-f1-f3))
    gz = Grade((0, 0), (1/200, 1/200), Z); fino = Grade((0, 0), (1, 1), np.array([[f0, f3], [f1, f2]]))
    ax[0].imshow(Z.T, origin="lower", extent=(0, 1, 0, 1), cmap=DIV, vmin=-1, vmax=1)
    segmentos(ax[0], ct.marching_squares(gz, 0), "k", 1.3)
    ax[0].plot((f0 - f3)/(f0+f2-f1-f3), (f0-f1)/(f0+f2-f1-f3), "kx", ms=5)
    for a, d in ((ax[1], False), (ax[2], True)):
        a.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color=CINZA, lw=.6); segmentos(a, ct.marching_squares(fino, 0, d), LAR, 1.6)
    for a, t in zip(ax, ("interpolação bilinear", "separa sempre", "decisor assintótico")):
        a.set_aspect("equal"); a.set_xlim(-.12, 1.12); a.set_ylim(-.12, 1.12); limpa(a, t)
        for (x, y), v in zip(((0, 0), (1, 0), (1, 1), (0, 1)), (f0, f1, f2, f3)):
            a.plot(x, y, "o", ms=5, mfc=AZUL if v > 0 else "w", mec=AZUL, mew=.8, clip_on=False)
    salva(fig, "cap4_ambigua")

    fig, ax = paineis(3, 1.95, width_ratios=(1, 1, 1.3)); g = Grade.amostra(F.pressao, (-3, -3), (3, 3), (121, 121))
    for a, N, t in ((ax[0], np.arange(972, 1010, 4), "de 4 em 4 hPa"), (ax[1], 1010 - 40 / 2.**np.arange(0.2, 9), "em progressão geométrica")):
        for c in N: segmentos(a, ct.marching_squares(g, c), AZUL, .8)
        a.set_aspect("equal"); a.set_xlim(-1.6, 1.6); a.set_ylim(-1.6, 1.6); limpa(a, t)
    P, T = ct.relevo(Grade(g.o, g.h, (g.f - 1010) / 25)); cam = Camera((3.6, -5, 3.4), (0, 0, -.55), abertura=36, tam=(520, 380))
    quadro(ax[2], desenha(cam, P, T, cor=cor.aplica(P[:, 2], cor.SEQ)), "relevo"); salva(fig, "cap4_linhas")

    fig, ax = paineis(3, 2.0); X, p = reais.rota()             # um campo em uma dimensão
    dia = np.arange(len(p)) / 24 + 24; ax[0].plot(dia, p, color=AZUL, lw=1.1); ax[0].plot([28], [972], "o", color=LAR, ms=4); ax[0].annotate("estimativa,\n972 hPa", (27.9, 973), (25.2, 976), fontsize=8, color=LAR, arrowprops=dict(arrowstyle="-", color=LAR, lw=.6))
    ax[0].set_title("no tempo"); ax[0].set_xticks([24, 25, 26, 27, 28]); ax[0].set_xlabel("dia de março de 2004 (UTC)"); ax[0].set_ylabel("pressão (hPa)"); ax[0].set_ylim(965, 1015)
    g = reais.catarina(); j = abs(g.pontos()[0, :, 1]).argmin(); x = g.pontos()[:, j, 0]; m = abs(x) < 6
    ax[1].plot(100 * x[m], g.f[m, j], "o-", color=AZUL, ms=1.8, lw=.9); ax[1].set_title("em uma reta pelo centro"); ax[1].set_xlabel("distância a leste do centro (km)"); ax[1].set_xticks([-500, 0, 500])
    x = np.linspace(-3, 3, 601); F0 = Furacao(passa=(0, 0)); f = F0.pressao(np.column_stack([x, 0 * x]))
    ax[2].plot(100 * x, f, color=LAR, lw=1.1); ax[2].text(80, 975, "ponto\na ponto", fontsize=8, color=LAR)
    h = 1.; c = np.arange(-2.5, 3); q = [F0.pressao(np.stack(np.meshgrid(k + h * (np.arange(20) + .5) / 20 - h / 2, h * (np.arange(20) + .5) / 20 - h / 2), -1)).mean() for k in np.arange(-3, 3.1)]
    ax[2].step(100 * np.arange(-3, 3.1), q, where="mid", color=AZUL, lw=1.1); ax[2].text(-300, 990, "células\nde 100 km", fontsize=8, color=AZUL); ax[2].set_title("o furacão sintético"); ax[2].set_xlabel("distância ao centro (km)"); ax[2].set_ylim(965, 1015); print("células", np.round(q, 1)); salva(fig, "cap4_perfil")

    fig, ax = paineis(2, 1.7); f = NUV.f.ravel(); 
    ax[0].hist(f, 100, color=AZUL); ax[0].set_yscale("log"); ax[0].set_xlabel("água condensada (g/kg)"); ax[0].set_ylabel("número de vértices")
    q = np.linspace(0, 1.9, 60); A = []
    for c in q[1:]:
        P, T = iso.marching_cubes(NUV, c); A.append(iso.area_volume(P, T)[0] if len(T) else 0)
    ax[1].plot(q[1:], A, color=AZUL, lw=1.3); ax[1].set_xlabel("isovalor (g/kg)"); ax[1].set_ylabel("área (10$^4$ km$^2$)"); ax[1].set_ylim(0)
    salva(fig, "cap4_hist")


# --------------------------------------------------------------------------------------- capítulo 5
def cap5():
    from itertools import permutations, product
    G = [np.eye(3, dtype=int)[list(p)] * np.array(s)[:, None] for p in permutations(range(3)) for s in product((1, -1), repeat=3)]
    G = [M for M in G if round(np.linalg.det(M)) == 1]
    vistos, rep = set(), []
    for c in sorted(range(256), key=lambda c: bin(c).count("1")):
        if c in vistos: continue
        rep.append(c)
        for M in G:
            q = ((iso.CANTO * 2 - 1) @ M.T + 1) // 2 @ [1, 2, 4]
            d = sum((c >> k & 1) << int(q[k]) for k in range(8)); vistos |= {d, 255 - d}
    print("classes", len(rep), rep)
    fig, ax = plt.subplots(2, 8, figsize=(LARG, 1.75), layout="constrained")
    cam = Camera((2.1, -2.6, 2.0), (.5, .5, .5), abertura=32, tam=(170, 170)); M = np.array([(iso.CANTO[a] + iso.CANTO[b]) / 2 for a, b in iso.ARESTAS])
    pc, _ = cam.projeta(iso.CANTO.astype(float))
    for k, a in enumerate(ax.ravel()):
        limpa(a)
        if k >= len(rep): continue
        t, _ = iso.triangulos_do_caso(rep[k])
        a.imshow(desenha(cam, M, t, (.95, .68, .35), N=False, ks=0, ka=.55, kd=.45) if len(t) else np.ones((170, 170, 3)))
        caixa3(a, (0, 0, 0), (1, 1, 1), cam)
        for q in range(8):
            if rep[k] >> q & 1: a.plot(*pc[q], "o", color=AZUL, ms=3)
        a.set_xlabel(str(len(t)), fontsize=8, labelpad=1); a.set_xlim(15, 155); a.set_ylim(155, 15)
    salva(fig, "cap5_casos")

    n = 128; g = Grade([-1]*3, [2/(n-1)]*3, campos.cabeca(n)); cam = Camera((2.2, 4.2, 1.2), (0, 0, 0), abertura=28, tam=(330, 380))
    fig, ax = paineis(4, 2.0)
    P1, T1 = iso.marching_cubes(g, -300); P2, T2 = iso.marching_cubes(g, 500)
    quadro(ax[0], desenha(cam, P1, T1, (.9, .7, .58)), "pele, $-300$ HU"); quadro(ax[1], desenha(cam, P2, T2, (.93, .9, .8)), "osso, 500 HU")
    print("cabeça", len(T1), len(T2), iso.euler(T1), iso.euler(T2))
    m = P1[T1].mean(1); fora = (m[:, 0] > 0) & (m[:, 1] > 0)
    P, T, q = li.junta([(P1, T1[~fora]), (P2, T2)]); quadro(ax[2], desenha(cam, P, T, np.where(q[:, None] == 0, (.9, .7, .58), (.93, .9, .8))), "pele recortada")
    ax[3].imshow(g.f[:, :, 78].T, origin="lower", cmap="gray", vmin=-150, vmax=250); limpa(ax[3], "corte, $-150$ a 250 HU"); salva(fig, "cap5_cabeca")

    fig, ax = paineis(3, 1.8); g = NUV; P, T = iso.marching_cubes(g, .6); cam = Camera((2.6, -3.6, 3.2), (0, 0, .5), abertura=26, tam=(460, 380))
    r = Grade.amostra(F.nuvem, (-3, -3, 0), (3, 3, 1.5), (49, 49, 17)); P, T = iso.marching_cubes(r, .6); N = -unit(r.gradiente()(P))
    for a, k, t in zip(ax, (False, None, N), ("normal da face", "média das faces", "gradiente do campo")): quadro(a, desenha(cam, P, T, (.75, .82, .92), N=k), t)
    print("nuvem grossa", len(T)); salva(fig, "cap5_normais")

    print("tabela de custo")
    for n in (33, 65, 129):
        g = Grade.amostra(F.nuvem, (-3, -3, 0), (3, 3, 1.5), (n, n, n)); t = time.perf_counter(); b = iso.Blocos(g); t1 = time.perf_counter()
        c = b.ativas(.6); t2 = time.perf_counter(); print(n - 1, (n-1)**3, len(c), b.visitas, "%.1f%%" % (100 * b.visitas / (n-1)**3), "tempo constr %.3f busca %.4f" % (t1 - t, t2 - t1), len(iso.marching_cubes(g, .6, c)[1]))


# --------------------------------------------------------------------------------------- capítulo 6
FTC = [(-1000, .9, .7, .58, 0), (-500, .9, .7, .58, 0), (-250, .9, .7, .58, 1.2), (0, .9, .62, .5, .5), (75, .9, .6, .5, .2),
       (85, .85, .2, .15, 0), (300, .95, .9, .8, 0), (600, .95, .92, .82, 20), (1100, 1, .98, .9, 60)]


def cap6():
    n = 128; g = Grade([-1]*3, [2/(n-1)]*3, campos.cabeca(n))
    fig, ax = paineis(3, 1.75); t = np.linspace(0, 2, 800); x = np.column_stack([np.full(800, .1), 1 - t, np.full(800, -.02)]); s = g(x)
    ft = vo.transferencia(FTC); q = ft(s); a = vo.opaco(q[:, 3], t[1]); A = 1 - np.cumprod(1 - a); peso = np.r_[0, (1 - A)[:-1]] * a / t[1]
    ax[0].plot(t, s, color="k", lw=1); ax[0].set_ylabel("valor (HU)"); ax[1].plot(t, q[:, 3], color=AZUL, lw=1); ax[1].set_ylabel(r"extinção $\tau$")
    ax[2].plot(t, A, color=LAR, lw=1.3, label="opacidade"); ax[2].plot(t, peso / peso.max(), color=AZUL, lw=1, label="peso da cor"); ax[2].legend(loc="center right")
    for z in ax: z.set_xlabel("distância no raio")
    print("raio", A[-1].round(4), "99% em", t[(A > .99).argmax()] if A[-1] > .99 else None); salva(fig, "cap6_raio")

    cam = Camera((2.2, 4.2, 1.2), (0, 0, 0), abertura=28, tam=(300, 340)); gr_ = g.gradiente()
    fig, ax = paineis(4, 1.95); quadro(ax[0], vo.projecao(cam, g, .01, "media"), "média", cmap="gray"); quadro(ax[1], vo.projecao(cam, g, .01), "máximo", cmap="gray", vmin=700)
    quadro(ax[2], vo.lanca(cam, g, ft, .008, fundo=.2)[0], "emissão e absorção"); quadro(ax[3], vo.lanca(cam, g, ft, .008, gr_, fundo=.2)[0], "com iluminação"); salva(fig, "cap6_modos")

    fig, ax = paineis(3, 1.6); cam = Camera((3.4, -6, 5), (0, 0, .45), abertura=24, tam=(360, 270)); ceu = np.array([.32, .47, .66]); G = NUV.gradiente()
    ref, _ = vo.lanca(cam, NUV, FTN, .01, G, fundo=ceu, corte=1.); total = vo.lanca.amostras
    for a, dt in zip(ax, (.3, .1, .03)):
        I, _ = vo.lanca(cam, NUV, FTN, dt, G, fundo=ceu); print("passo", dt, vo.lanca.amostras, np.sqrt(np.mean((I - ref)**2)).round(4)); quadro(a, I, f"passo {dt / NUV.h[0]:.1f} $h$".replace(".", ","))
    for c in (1., .99, .95, .9):
        I, _ = vo.lanca(cam, NUV, vo.transferencia([(0, 1, 1, 1, 0), (.12, 1, 1, 1, 0), (.6, .95, .95, 1, 20), (2, 1, 1, 1, 60)]), .02, None, fundo=ceu, corte=c)
        if c == 1.: r1, a1 = I, vo.lanca.amostras
        print("corte", c, (vo.lanca.amostras / a1).__round__(3), abs(I - r1).max().round(4))
    salva(fig, "cap6_passo")


# --------------------------------------------------------------------------------------- capítulo 7
def cap7():
    n = 112; g = Grade([-1]*3, [2/(n-1)]*3, campos.cabeca(n)); cam = Camera((2.2, 4.2, 2.0), (0, 0, 0), abertura=28, tam=(260, 280)); G = g.gradiente()
    fts = {"pele": [(-1000, .9, .7, .58, 0), (-600, .9, .7, .58, 0), (-300, .9, .7, .58, 40), (100, .9, .7, .58, 40), (1100, .9, .7, .58, 40)],
           "osso": [(-1000, 1, 1, 1, 0), (250, .95, .9, .8, 0), (600, .95, .9, .8, 40), (1100, 1, .98, .9, 60)],
           "tumor": [(-1000, .9, .7, .58, 0), (-500, .9, .7, .58, .0), (-300, .9, .7, .58, .35), (-100, .9, .7, .58, 0), (62, .8, .1, .1, 0), (85, .8, .1, .1, 14), (110, .8, .1, .1, 14), (135, .9, .9, .8, 0), (500, .85, .85, .75, 1.), (1100, .85, .85, .75, 1.)]}
    fig, ax = plt.subplots(2, 4, figsize=(LARG, 2.9), layout="constrained", height_ratios=(1, 1.9), sharey="row")
    for j, (t, f) in enumerate([*fts.items(), ("tumor, sem fronteiras", fts["tumor"])]):
        f_ = vo.transferencia(f); v = f_.v; y = f_.tabela[:, 3]
        ax[0, j].fill_between(v, y, color="none"); 
        for k in range(0, 4096, 32): ax[0, j].fill_between(v[k:k+33], y[k:k+33], color=f_.tabela[k, :3], lw=0)
        ax[0, j].plot(v, y, color="k", lw=.7); ax[0, j].set_yscale("symlog", linthresh=1); ax[0, j].set_yticks([0, 1, 10, 60], ["0", "1", "10", "60"]); ax[0, j].set_xticks([-1000, 0, 1000]); ax[0, j].set_title(t)
        quadro(ax[1, j], vo.lanca(cam, g, f_ if j < 3 else vo.com_gradiente(f_, 50, 140, 1500.), .01, G)[0])
    ax[0, 0].set_ylabel(r"extinção $\tau$"); [a.set_xlabel("valor (HU)") for a in ax[0]]; salva(fig, "cap7_ft")

    fig, ax = paineis(2, 2.2); m = np.linalg.norm(G.f, axis=-1); H, x, y = np.histogram2d(g.f.ravel(), m.ravel() / 1000, bins=(200, 120), range=((-1050, 1100), (0, 32)))
    ax[0].imshow(np.log1p(H).T, origin="lower", extent=(x[0], x[-1], y[0], y[-1]), aspect="auto", cmap="gray_r"); ax[0].set_xlabel("valor (HU)"); ax[0].set_ylabel("módulo do gradiente (10$^3$)")
    ax[0].text(-930, .6, "ar", fontsize=8, color=LAR); ax[0].text(5, .6, "tecidos moles", fontsize=8, color=LAR, ha="right"); ax[0].text(690, .6, "osso", fontsize=8, color=LAR)
    ax[0].annotate("ar e pele", (-480, 25.5), (-900, 29), fontsize=8, color=LAR); ax[0].annotate("pele e osso", (520, 25), (480, 28), fontsize=8, color=LAR)
    ln = Grade.amostra(lambda x: 1 / (1 + np.exp(-9 * x[..., 0])), [-1]*3, [1]*3, [201, 3, 3]); u = np.linspace(-1, 1, 201); f = ln.f[:, 0, 0]
    d1 = np.gradient(f, u); d2 = np.gradient(d1, u)
    for z, t, c, s in ((f, "$f$", "k", "-"), (d1 / d1.max(), "$f'$", AZUL, "--"), (d2 / d2.max(), "$f''$", LAR, ":")): ax[1].plot(u, z, s, color=c, lw=1.3, label=t)
    ax[1].legend(loc="lower right"); ax[1].set_xlabel("distância à fronteira"); ax[1].set_yticks([-1, 0, 1]); salva(fig, "cap7_hist2d")

    osso = vo.transferencia([(-1000, 1, 1, 1, 0), (300, 1, 1, 1, 0), (330, .95, .9, .8, 60), (370, .95, .9, .8, 60), (400, 1, 1, 1, 0), (1100, 1, 1, 1, 0)])
    fig, ax = paineis(3, 1.9); cam = Camera((2, 4, 1.5), (0, 0, 0), abertura=30, tam=(260, 270)); k = dict(fundo=0.)
    quadro(ax[0], vo.lanca(cam, g, osso, .02, **k)[0], "passo 0,02"); quadro(ax[1], vo.lanca_pre(cam, g, osso, .02, n=512, **k)[0], "passo 0,02, pré-integração"); quadro(ax[2], vo.lanca(cam, g, osso, .001, corte=1., **k)[0], "passo 0,001"); salva(fig, "cap7_pre")

    J = reais.joelho(); fig, ax = plt.subplots(1, 4, figsize=(LARG, 2.1), layout="constrained", width_ratios=(1, 1.15, 1, 1))
    ax[0].imshow(J.f[::-1, :, 110].T, cmap="gray", vmin=-200, vmax=1000, extent=(0, J.n[0] * J.h[0], J.n[1] * J.h[1], 0)); limpa(ax[0], "corte horizontal"); ax[0].plot([5, 55], [150, 150], color="w", lw=2); ax[0].text(30, 146, "5 cm", color="w", fontsize=8, ha="center")
    ax[1].hist(J.f.ravel(), np.arange(-1024, 1601, 16), color=AZUL); ax[1].set_yscale("log"); ax[1].set_xlabel("valor (HU)"); ax[1].set_ylabel("voxels"); ax[1].axvline(250, color=LAR, lw=1); ax[1].text(290, 3e5, "250", color=LAR, fontsize=8); ax[1].set_xticks([-1000, 0, 1000]); ax[1].set_title("histograma")
    from scipy.ndimage import label
    q, _ = label(J.f > 250); b = np.bincount(q.ravel()); b[0] = 0; maior = np.argsort(b)[::-1][:4]; c_ = (J.n * J.h) / 2; cam = Camera(c_ + np.array([150, -430, 110]), c_, abertura=21, tam=(330, 420)); ms, cs = [], []
    for k, c in zip(maior, ((.93, .9, .8), (.62, .74, .88), (.95, .68, .35), (.62, .8, .62))):      # um osso por vez
        g1 = Grade(J.o, J.h, np.where((q == k) | (J.f <= 250), J.f, 0)); ms.append(iso.marching_cubes(g1, 250)); cs.append(c)
    P, T, q_ = li.junta(ms); N_ = -unit(J.gradiente()(P)); quadro(ax[2], desenha(cam, P, T, np.array(cs)[q_], N=N_), "quatro ossos, 250 HU")
    ft = vo.transferencia([(-1024, .9, .7, .58, 0), (-600, .9, .7, .58, 0), (-300, .9, .7, .58, .035), (-100, .9, .7, .58, .004), (120, .85, .5, .4, .004), (250, .95, .85, .7, .05), (700, .97, .94, .85, .5), (1600, 1, 1, .95, 2)])
    G2 = reais.joelho(1); quadro(ax[3], vo.lanca(cam, G2, ft, .7, G2.gradiente(), fundo=1.)[0], "volume"); salva(fig, "cap7_joelho")

    def vazio(g, ft, B=8):                      # blocos em que a função de transferência é nula
        b = iso.Blocos(g).nivel[int(np.log2(B))]; ac = np.r_[0, np.cumsum(ft.tabela[:, 3] > 0)]
        i = lambda s: np.clip((s - ft.v[0]) / (ft.v[-1] - ft.v[0]) * 4095, 0, 4095)
        return (ac[np.ceil(i(b[1])).astype(int) + 1] - ac[np.floor(i(b[0])).astype(int)] == 0).mean()
    for t, f in fts.items(): print("vazio", t, [round(vazio(g, vo.transferencia(f), B), 3) for B in (4, 8, 16)])
    print("vazio nuvem", [round(vazio(NUV, FTN, B), 3) for B in (4, 8, 16)])


# --------------------------------------------------------------------------------------- capítulo 8
def cap8():
    v = F.vento; V = lambda x, t: campos.HORA * F.vento(x, t)
    fig, ax = paineis(3, 2.0, width_ratios=(1, 1, 1.25)); giro = lambda x, t: np.stack([-x[..., 1], x[..., 0]], -1); a = np.linspace(0, 2*np.pi, 200)
    for z, h, t in ((ax[0], .5, "Euler e RK2, $h=0{,}5$"), (ax[1], .1, "Euler e RK2, $h=0{,}1$")):
        z.plot(np.cos(a), np.sin(a), color="#a9a9a9", lw=2.5)
        z.plot(*li.integra(giro, [1., 0], h, int(2*np.pi/h) + 1, metodo="euler").T, "o-", color=LAR, ms=1.8, lw=.8); z.plot(*li.integra(giro, [1., 0], h, int(2*np.pi/h) + 1, metodo="rk2").T, "s-", color=AZUL, ms=1.8, lw=.8)
        z.set_aspect("equal"); z.set_xlim(-2.6, 2.3); z.set_ylim(-2.4, 2.6); limpa(z, t)
    N = np.array([25, 50, 100, 200, 400, 800])
    for m, c, s, p in (("euler", LAR, "o-", 1), ("rk2", AZUL, "s-", 2), ("rk4", "k", "^-", 4)):
        e = [np.linalg.norm(li.integra(giro, [1., 0], 2*np.pi/n, n, metodo=m)[-1] - [1, 0]) for n in N]; ax[2].loglog(p * N, e, s, color=c, ms=3, lw=1); ax[2].text(p * N[-1] * 1.2, e[-1], {"euler": "Euler", "rk2": "RK2", "rk4": "RK4"}[m], fontsize=8, color=c, va="center")
    ax[2].set_xlim(20, 14000); ax[2].set_xlabel("avaliações do campo por volta"); ax[2].set_ylabel("erro após uma volta"); salva(fig, "cap8_integra")

    fig, ax = paineis(4, 1.75)
    e = np.linspace(-2.8, 2.8, 12); s = [li.linha_corrente(v, (x, y), .03, 200, lambda q: np.all(abs(q) < 3)) for x in e for y in e]
    for l in s: ax[0].plot(*l.T, color=AZUL, lw=.4)
    for a, d in zip(ax[1:], (.4, .2, .1)):
        L = li.semeia(v, (-3, -3), (3, 3), d); print("semeia", d, len(L))
        for l in L: a.plot(*l.T, color=AZUL, lw=.6)
    for a, t in zip(ax, ("sementes em grade", "$d=0{,}4$", "$d=0{,}2$", "$d=0{,}1$")): a.set_aspect("equal"); a.set_xlim(-3, 3); a.set_ylim(-3, 3); limpa(a, t)
    salva(fig, "cap8_semeia")

    Fm = Furacao(passa=(6, 2)); W = lambda x, t: campos.HORA * Fm.vento(x, t); fig, ax = paineis(3, 2.1)
    for a, x0 in zip(ax, ((.6, 0.), (1.3, .2), (2., 1.2))):
        x0 = np.array(x0); T = 9.; tr = li.integra(W, x0, .02, int(T / .02)); em = li.linha_emissao(W, x0, T, .02, int(T / .02)); co = li.linha_corrente(lambda x: W(x, T), x0, .01, 260)
        a.plot(*co.T, color="#a9a9a9", lw=2.2, label="corrente"); a.plot(*tr.T, color=AZUL, lw=1, label="trajetória"); a.plot(*em.T, "--", color=LAR, lw=1, label="emissão"); a.plot(*x0, "ko", ms=3.5); a.set_aspect("equal", "datalim"); a.margins(.06); limpa(a, f"semente a {round(100 * np.hypot(*x0))} km do olho")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3); salva(fig, "cap8_tres")

    F0 = Furacao(passa=(0, 0)); u = lambda x, t=0: F0.vento(x); fig, ax = paineis(3, 1.75); cam = Camera((3.2, -5.4, 3.4), (0, 0, .7), abertura=30, tam=(460, 360))
    dentro = lambda y: np.all(abs(y[:2]) < 2.4) and .005 < y[2] < 1.495
    ini = [[.62*np.cos(a), .62*np.sin(a), .06] for a in np.linspace(0, 2*np.pi, 7)[:-1]]; Ls = [li.linha_corrente(u, s, .025, 520, dentro) for s in ini]
    limpa(ax[0], "linhas"); ax[0].set_aspect("equal")
    for l in Ls: ax[0].plot(*cam.projeta(l)[0].T, color=AZUL, lw=.5)
    ax[0].set_xlim(0, 460); ax[0].set_ylim(360, 0)
    P, T, _ = li.junta([li.tubo(l, .02, 8) for l in Ls]); vel = np.linalg.norm(u(P), axis=1); quadro(ax[1], desenha(cam, P, T, cor.aplica(vel, cor.SEQ, 0, 60)), "tubos, cor pela velocidade")
    c = np.column_stack([np.linspace(.35, .95, 24), np.zeros(24), np.full(24, .06)]); w = lambda x, t: u(x) / 50.
    P, T = li.superficie_corrente(w, c, .02, 560, .06); print("superfície", len(P), len(T)); cam = Camera((3.2, -5.4, 4.2), (0, 0, .75), abertura=17, tam=(460, 360)); quadro(ax[2], desenha(cam, P, T, (.55, .7, .88)), "superfície de corrente"); salva(fig, "cap8_espaco")


# --------------------------------------------------------------------------------------- capítulo 9
def cap9():
    v = F.vento; n = (300, 300); V = tx.direcoes(v, (-3, -3), (3, 3), n); R = tx.ruido(n); fig, ax = paineis(4, 1.75)
    for a, I, t in zip(ax, (R, tx.lic(V, R, 4), tx.lic(V, R, 16), tx.lic(V, tx.ruido(n, mancha=3), 24)), ("ruído", "$L=4$", "$L=16$", "manchas de 3 pixels, $L=24$")): quadro(a, tx.contraste(I).T, t, cmap="gray", origin="lower")
    ax[3].set_title("manchas de 3, $L=24$"); salva(fig, "cap9_lic")
    n = (420, 420); V = tx.direcoes(v, (-3, -3), (3, 3), n); I = tx.contraste(tx.lic(V, tx.ruido(n), 18)); m = np.linalg.norm(V, axis=-1) / 70; C = cor.aplica(m, cor.SEQ, 0, 65)
    fig, ax = paineis(3, 2.1); L = cor.lab(C); L[..., 0] = np.clip(L[..., 0] * (.55 + .75 * I), 0, 98); quadro(ax[0], np.swapaxes(cor.de_lab(L), 0, 1), "cor: velocidade", origin="lower")
    U = V / np.linalg.norm(V, axis=-1, keepdims=True) * (1.5 + 2.5 * m / m.max())[..., None]; J = tx.contraste(tx.ibfv(U, 80, .06), 1.6); quadro(ax[1], J.T, "advecção de imagens", cmap="gray", origin="lower")
    g = lambda x: campos.giro_duplo(x, 2.5); W = tx.direcoes(g, (0, 0), (2, 1), (420, 210)); quadro(ax[2], tx.contraste(tx.lic(W, tx.ruido((420, 210)), 18)).T, "giro duplo, $t=2{,}5$", cmap="gray", origin="lower"); salva(fig, "cap9_cor")
    x0 = (150, 150); R = tx.ruido((300, 300)); V = tx.direcoes(v, (-3, -3), (3, 3), (300, 300)); print("desvio padrão", [(L, tx.lic(V, R, L).std().round(4)) for L in (0, 2, 4, 8, 16, 32)], 1/12**.5)


# --------------------------------------------------------------------------------------- capítulo 10
def cap10():
    fig, ax = paineis(6, 1.3); e = 1.
    for a, (t, J) in zip(ax, (("nó atrator", [[-1, 0], [0, -1.8]]), ("nó repulsor", [[1, 0], [0, 1.8]]), ("sela", [[1, 0], [0, -1]]), ("foco atrator", [[-.35, -1], [1, -.35]]), ("foco repulsor", [[.35, -1], [1, .35]]), ("centro", [[0, -1], [1, 0]]))):
        J = np.array(J, float); L = li.semeia(lambda x: x @ J.T, (-1, -1), (1, 1), .19)
        for l in L: a.plot(*l.T, color=AZUL, lw=.6)
        setas(a, [l for l in L if len(l) > 8], AZUL, 6); a.plot(0, 0, "o", color=VERM, ms=3); a.set_aspect("equal"); a.set_xlim(-1, 1); a.set_ylim(-1, 1); limpa(a, t)
    salva(fig, "cap10_tipos")

    rng = np.random.default_rng(5); C = [(.25, .3, 1), (.75, .35, -1), (.5, .75, 1.2), (.85, .85, -.9), (.15, .8, -.8)]
    def psi(x): return sum(s * np.exp(-((x[..., 0]-a)**2 + (x[..., 1]-b)**2) / .025) for a, b, s in C)
    def v(x):
        h = 1e-5; dx = (psi(x + [h, 0]) - psi(x - [h, 0])) / (2*h); dy = (psi(x + [0, h]) - psi(x - [0, h])) / (2*h); return np.stack([dy - .25 * dx, -dx - .25 * dy], -1)
    g = Grade.amostra(v, (0, 0), (1, 1), (101, 101)); cr = tp.pontos_criticos(g); from collections import Counter; print(Counter(t for _, _, t in cr))
    fig, ax = paineis(3, 2.1); n = (420, 420); I = tx.contraste(tx.lic(tx.direcoes(v, (0, 0), (1, 1), n), tx.ruido(n), 18)); quadro(ax[0], I.T, "LIC", cmap="gray", origin="lower")
    S = tp.separatrizes(v, cr, 1e-3, .003, 2500, lambda y: np.all((y > 0) & (y < 1))); 
    def esq(a):
        for s, sai in S: a.plot(*s.T, color=LAR if sai else AZUL, lw=1)
        for x, _, t in cr: a.plot(*x, "X" if t == "sela" else "o", color="k" if t == "sela" else VERM if "rep" in t else "#0f7d6c", ms=5, mec="w", mew=.4)
        a.set_aspect("equal"); a.set_xlim(0, 1); a.set_ylim(0, 1); limpa(a)
    esq(ax[1]); ax[1].set_title("esqueleto")
    vf = lambda x: F.vento(x); gf = Grade.amostra(vf, (-1.2, -1.2), (1.2, 1.2), (161, 161))
    for r0, c in ((.03, AZUL), (1.05, LAR)):
        l = li.integra(lambda x, t: Furacao(passa=(0, 0)).vento(x) / 50, [r0, 0.], .02, 9000 if r0 < .5 else 9000); ax[2].plot(*l.T, color=c, lw=.35)
    r = np.linalg.norm(l[-1]); print("ciclo", r); a = np.linspace(0, 2*np.pi, 100); ax[2].plot(r*np.cos(a), r*np.sin(a), "k", lw=1.6); ax[2].set_aspect("equal"); limpa(ax[2], "ciclo limite no olho"); salva(fig, "cap10_esqueleto")

    def camada(x):                              # um vórtice acima de uma camada de cisalhamento
        X, Y = x[..., 0], x[..., 1] - .45; r2 = X**2 + Y**2 + 1e-12; g_ = .5 * (1 - np.exp(-r2 / .05)) / r2
        return np.stack([-g_ * Y + np.tanh((x[..., 1] + .55) / .1), g_ * X], -1)
    g = Grade.amostra(camada, (-1, -1), (1, 1), (201, 201)); J2 = tp.jacobiano(g); J3 = np.zeros(J2.shape[:2] + (3, 3)); J3[..., :2, :2] = J2
    fig, ax = paineis(4, 1.8); L = li.semeia(camada, (-1, -1), (1, 1), .1)
    for l in L: ax[0].plot(*l.T, color=AZUL, lw=.5)
    w = tp.vorticidade(J3)[..., 2]; Q = tp.criterio_q(J3); print("vort. na camada e no vórtice", abs(w[:, 45]).max(), abs(w[100, 145]), "Q", Q[100, 45], Q[100, 145])
    ax[1].imshow(abs(w).T, origin="lower", extent=(-1, 1, -1, 1), cmap=SEQ); m = abs(Q).max(); ax[2].imshow(Q.T, origin="lower", extent=(-1, 1, -1, 1), cmap=DIV, vmin=-m, vmax=m)
    for a, t in zip(ax, ("linhas de corrente", r"$|\omega|$", "$Q$")): a.set_aspect("equal"); a.set_xlim(-1, 1); a.set_ylim(-1, 1); limpa(a, t)
    G = Grade.amostra(campos.abc, [0]*3, [2*np.pi]*3, [72]*3); Q = Grade(G.o, G.h, tp.criterio_q(tp.jacobiano(G))); cam = Camera((16, -14, 12), (3.14,)*3, abertura=27, tam=(420, 400))
    P, T = iso.marching_cubes(Q, np.quantile(Q.f, .8)); quadro(ax[3], desenha(cam, P, T, (.62, .72, .88)), "$Q$ no campo ABC"); caixa3(ax[3], (0,)*3, (2*np.pi,)*3, cam)
    salva(fig, "cap10_vortices")
    X, p = reais.rota(); fig, ax = paineis(3, 2.25); cx = (-4, 4, -4, 4); g = reais.catarina(); w = reais.catarina("vento"); rot = lambda a, t: (a.plot(*reais.costa().T, color="k", lw=.8), a.set_aspect("equal"), a.set_xlim(-3.9, 3.9), a.set_ylim(-3.9, 3.9), limpa(a, t))
    e = np.linspace(-4, 4, 400); XX = np.stack(np.meshgrid(e, e), -1); h = ax[0].imshow(g(XX), origin="lower", extent=cx, cmap=SEQ, vmin=1006, vmax=1020)
    for c in range(1006, 1022, 2): segmentos(ax[0], ct.marching_squares(g, c), "w", .6)
    ax[0].plot(*X.T, color=LAR, lw=1); ax[0].plot(*X[::24].T, "o", color=LAR, ms=3)
    cb = fig.colorbar(h, ax=ax[0], shrink=.8, location="bottom", pad=.02); cb.outline.set_visible(False); cb.set_ticks([1006, 1012, 1018]); rot(ax[0], "pressão (hPa) e rota")
    n = (400, 400); V = tx.direcoes(w, (-4, -4), (4, 4), n); I = tx.contraste(tx.lic(V, tx.ruido(n), 16)); m = np.linalg.norm(w(XX), axis=-1); L = cor.lab(cor.aplica(m, cor.SEQ, 0, 16)); L[..., 0] = np.clip(L[..., 0] * (.55 + .75 * I.T), 0, 98); ax[1].imshow(cor.de_lab(L), origin="lower", extent=cx)
    for x, _, t in tp.pontos_criticos(w): ax[1].plot(*x, "X" if t == "sela" else "o", color="k" if t == "sela" else VERM, ms=5, mec="w", mew=.5)
    cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 16), SEQ), ax=ax[1], shrink=.8, location="bottom", pad=.02); cb.outline.set_visible(False); cb.set_ticks([0, 8, 16]); rot(ax[1], "vento em 850 hPa (m/s)")
    J_ = tp.jacobiano(w); z = Grade(w.o, w.h, (J_[..., 1, 0] - J_[..., 0, 1])); h = ax[2].imshow(z(XX), origin="lower", extent=cx, cmap=DIV, vmin=-30, vmax=30); cb = fig.colorbar(h, ax=ax[2], shrink=.8, location="bottom", pad=.02); cb.outline.set_visible(False); cb.set_ticks([-30, 0, 30]); rot(ax[2], "vorticidade ($10^{-5}$ s$^{-1}$)"); salva(fig, "cap10_catarina")

    fig, ax = paineis(2, 1.75)
    for a, T, t in ((ax[0], 15, "FTLE para a frente, 15 unidades"), (ax[1], -15, "FTLE para trás")):
        f = tp.ftle(campos.giro_duplo, (0, 0), (2, 1), (601, 301), 0, T, 150); h = a.imshow(f.T, origin="lower", extent=(0, 2, 0, 1), cmap=SEQ, vmin=0, vmax=.5); limpa(a, t)
    cb = fig.colorbar(h, ax=ax, shrink=.85); cb.outline.set_visible(False); salva(fig, "cap10_ftle")


# --------------------------------------------------------------------------------------- capítulo 11
def cap11():
    fig, ax = plt.subplots(2, 1, figsize=(LARG, 2.6), layout="constrained"); R = np.linalg.qr(np.random.default_rng(3).standard_normal((3, 3)))[0]; R *= np.linalg.det(R)
    esp = [(1, 1, 1), (1.6, 1, .8), (2.2, .9, .5), (2.2, 1.6, .5), (2.2, 2.2, .4), (1.8, 1.8, .8), (2.6, .5, .4)]; cam = Camera((0, -9, 0), (0, 0, 0), abertura=0, altura=3.2, tam=(1200, 200))
    for a, gama, t in ((ax[0], 0, "elipsoides"), (ax[1], 3, "superquádricas")):
        m = [tn.glifo(R @ np.diag(l) @ R.T, ((i - 3) * 2.55, 0, 0), .55, gama, 32) for i, l in enumerate(esp)]; P, T, q = li.junta(m); quadro(a, desenha(cam, P, T, (.6, .72, .88)), t)
    salva(fig, "cap11_glifos")
    D = campos.feixes((40, 40, 12)); G = Grade((0, 0, 0), (4/39, 4/39, .1), D); l, E = tn.autos(D); a_ = tn.fa(l); fig, ax = paineis(3, 2.2); k = 5
    ax[0].imshow(a_[:, :, k].T, origin="lower", cmap="gray", vmin=0, vmax=1, extent=(0, 4, 0, 4)); limpa(ax[0], "anisotropia fracionária")
    ax[1].imshow((abs(E[:, :, k, :, 0]) * a_[:, :, k, None] / .8).clip(0, 1).swapaxes(0, 1), origin="lower", extent=(0, 4, 0, 4)); limpa(ax[1], "direção em RGB")
    cam = Camera((2, 1.2, 9), (2, 1.95, .5), cima=(0, 1, 0), abertura=27, tam=(420, 420)); tb, cs = [], []
    for x0 in [(r, .1, z) for r in (2.5, 2.7, 2.9, 3.1) for z in (.35, .75)] + [(.1, y, z) for y in (.75, .95, 1.15) for z in (.35, .75)]:
        L = tn.fibra(G, x0); 
        if len(L) > 4: tb.append(li.tubo(L, .035, 7)); t = abs(unit(np.gradient(L, axis=0))); cs.append(np.repeat(t, 7, 0))
    P, T, _ = li.junta(tb); quadro(ax[2], desenha(cam, P, T, .15 + .8 * np.concatenate(cs)), "fibras"); print("FA cruz", a_[27, 10, 5], l[27, 10, 5], tn.westin(l[27, 10, 5])); print("fibras", len(tb)); salva(fig, "cap11_feixes")

    fig, ax = paineis(3, 2.1)
    def campo_t(x, s): X, Y = x[..., 0], x[..., 1] * s; return np.stack([np.stack([X, Y], -1), np.stack([Y, -X], -1)], -2)
    def linhas_t(D, a, b, d, e=0):
        # linhas do autovetor, com o sinal decidido pela direção anterior
        class C:
            ref = np.array([1., .1])
        def w(x):
            _, E = np.linalg.eigh(D(x)); u = E[..., :, 1 - e]
            return u
        rng = np.random.default_rng(0); L = []; pts = np.empty((0, 2))
        for p in a + (b - a) * rng.random((700, 2)):
            if len(pts) and np.min(((pts - p)**2).sum(1)) < d * d: continue
            lados = []
            for s in (1, -1):
                x, u, l_ = p.copy(), s * w(p), []
                for _ in range(400):
                    m = w(x + .5 * d / 6 * u); m = m if m @ u > 0 else -m; y = x + d / 6 * m
                    if np.any(y < a) or np.any(y > b) or (len(pts) and np.min(((pts - y)**2).sum(1)) < (.45 * d)**2): break
                    l_.append(y); x = y; n_ = w(y); u = n_ if n_ @ m > 0 else -n_
                lados.append(l_)
            l_ = np.array(lados[1][::-1] + [p] + lados[0])
            if len(l_) > 5: L.append(l_); pts = np.vstack([pts, l_])
        return L
    for a, s, t in ((ax[0], 1, "cunha, índice 1/2"), (ax[1], -1, "trissetor, índice $-1/2$")):
        for l_ in linhas_t(lambda x: campo_t(x, s), np.array([-1., -1]), np.array([1., 1]), .12): a.plot(*l_.T, color=AZUL, lw=.7)
        a.plot(0, 0, "o", color=VERM, ms=4)
    def S(x):
        h = 1e-4; J = np.stack([(F.vento(x + h * k) - F.vento(x - h * k)) / (2*h) for k in np.eye(2)], -1); return (J + np.swapaxes(J, -1, -2)) / 2
    for l_ in linhas_t(S, np.array([-1.2, -1.2]), np.array([1.2, 1.2]), .11): ax[2].plot(*l_.T, color=AZUL, lw=.6)
    g = Grade.amostra(S, (-1.2, -1.2), (1.2, 1.2), (71, 71)); dg = tn.degenerados(g); print("degenerados do furacão", [(x.round(3), round(d)) for x, d in dg])
    for x, d in dg: ax[2].plot(*x, "o" if d > 0 else "^", color=VERM, ms=4)
    for a, t in zip(ax, ("cunha, índice 1/2", "trissetor, índice $-1/2$", "deformação do furacão")): a.set_aspect("equal"); limpa(a, t)
    salva(fig, "cap11_degenerados")
    w = reais.catarina("vento"); J = tp.jacobiano(w); D = Grade(w.o, w.h, (J + np.swapaxes(J, -1, -2)) / 2); W = lambda x: np.stack([(D(x)[..., 0, 0] - D(x)[..., 1, 1]) / 2, D(x)[..., 0, 1]], -1)
    fig, ax = paineis(2, 2.5); e = np.linspace(-3, 3, 260); XX = np.stack(np.meshgrid(e, e), -1); m = 2 * np.linalg.norm(W(XX), axis=-1); h = ax[0].imshow(m, origin="lower", extent=(-3, 3, -3, 3), cmap=SEQ, vmin=0); cb = fig.colorbar(h, ax=ax[0], shrink=.8); cb.outline.set_visible(False); cb.set_label(r"$\lambda_1-\lambda_2$ ($10^{-5}$ s$^{-1}$)")
    for l_ in linhas_t(D, np.array([-3., -3]), np.array([3., 3]), .2): ax[1].plot(*l_.T, color=AZUL, lw=.6)
    dg = [(x, d) for x, d in tn.degenerados(D) if np.all(abs(x) < 2.95)]; print("degenerados do Catarina", len(dg), sum(np.sign(d) for _, d in dg) / 2, m.max(), [(x.round(2), np.sign(d)) for x, d in dg if np.linalg.norm(x) < 1])
    for a in ax:
        for x, d in dg: a.plot(*x, "o" if d > 0 else "^", color=VERM, ms=4, mec="w", mew=.4)
        a.set_aspect("equal"); a.set_xlim(-3, 3); a.set_ylim(-3, 3)
    limpa(ax[0], "diferença dos autovalores"); limpa(ax[1], "direção de maior esticamento"); salva(fig, "cap11_catarina")


# --------------------------------------------------------------------------------------- capítulo 12
def cap12():
    e = np.linspace(-2, 2, 81); X, Y = np.meshgrid(e, e, indexing="ij"); morro = lambda a, b, h, s: h * np.exp(-((X - a)**2 + (Y - b)**2) / s)
    f = morro(-1, -.6, 1, .3) + morro(.9, .8, .8, .25) + morro(.6, -.9, .6, .2) - morro(-.6, 1, .5, .3) - .02 * (X**2 + Y**2); E = ar.vizinhos_grade(f.shape); g = Grade((-2, -2), (.05, .05), f)
    fig, ax = paineis(3, 2.2, width_ratios=(1, 1, 1)); ax[0].imshow(f.T, origin="lower", extent=(-2, 2, -2, 2), cmap=SEQ)
    for c in np.arange(-.45, 1, .1): segmentos(ax[0], ct.marching_squares(g, c), "w", .5)
    limpa(ax[0], "campo e isolinhas")
    A = ar.arvore_contorno(f, E); print("arcos sem ruído", len(A)); fr = f.ravel(); xs = X.ravel(); ys = Y.ravel()
    # descarta arcos curtíssimos da fronteira
    for a, b in A: ax[1].plot([xs[a], xs[b]], [fr[a], fr[b]], color=AZUL, lw=1); ax[1].plot([xs[a], xs[b]], [fr[a], fr[b]], "o", color=AZUL, ms=2.6)
    ax[1].set_xlabel("$x$ do vértice"); ax[1].set_ylabel("$f$"); ax[1].set_title("árvore de contorno")
    h = f + .03 * np.random.default_rng(0).standard_normal(f.shape); p = ar.persistencia(h, E); print("ruído: máximos", len(p), [round(q[2], 2) for q in p[:6]])
    ps = np.array([q[2] for q in p]); ax[2].loglog(np.sort(ps), len(ps) - np.arange(len(ps)), color="k", lw=1.2); ax[2].axvspan(ps[3] * 1.0, ps[2], color=CLARO, lw=0); ax[2].text(np.sqrt(ps[3]*ps[2]), 30, "patamar", ha="center", fontsize=8, color=AZUL); ax[2].set_xlabel("persistência mínima"); ax[2].set_ylabel("máximos que restam"); ax[2].set_xlim(1e-3, 1.8); salva(fig, "cap12_arvore")
    s = ar.simplifica(h, E, .2); s = -ar.simplifica(-s, E, .2); s = ar.simplifica(s, E, .2)
    fig, ax = paineis(3, 2.0)
    for a, q, t in ((ax[0], h, "com ruído"), (ax[1], s, "simplificado, $\\varepsilon=0{,}2$"), (ax[2], None, "diagrama de persistência")):
        if q is not None:
            G = Grade((-2, -2), (.05, .05), q); P_, T_ = ct.relevo(G); niv = (-.31, -.11, -.05, .05, .15, .35, .55, .75)
            for c in niv: segmentos(a, ct.marching_triangles(P_[:, :2], T_, q.ravel(), c), AZUL, .55)
            a.set_aspect("equal"); a.set_xlim(-2, 2); a.set_ylim(-2, 2); limpa(a, t); print(t, "arcos", len(ar.arvore_contorno(q, E)), abs(q - h).max())
    H = h.ravel(); nas = np.array([H[a] for a, _, _ in p]); mor = np.array([H[b] for _, b, _ in p]); ax[2].plot([-.5, 1.1], [-.5, 1.1], color=CINZA, lw=.6); ax[2].plot(mor[3:], nas[3:], ".", color="#a9a9a9", ms=2); ax[2].plot(mor[:3], nas[:3], "o", color=LAR, ms=4); ax[2].set_xlabel("valor na sela"); ax[2].set_ylabel("valor no máximo"); ax[2].set_title("diagrama de persistência"); ax[2].set_aspect("equal"); salva(fig, "cap12_persistencia")


# --------------------------------------------------------------------------------------- capítulo 13
def peca():
    f = lambda x: -((x**4 - 5 * x**2).sum(-1) + 11.8)              # quártica de gênero 5
    g = Grade.amostra(f, [-2.6]*3, [2.61]*3, [96]*3); P, T = iso.marching_cubes(g, 0); return P, T, -unit(g.gradiente()(P))


def cap13():
    P, T, N = peca(); cam = Camera((5.4, -9.5, 5.6), (0, 0, -.1), abertura=33, tam=(480, 400)); q, b, z = im.rasteriza(cam, P, T); vis = q >= 0; n = np.zeros(q.shape + (3,)); n[vis] = unit((b[vis][..., None] * N[T[q[vis]]]).sum(1)); luz = unit(cam.w + .5 * cam.v - .5 * cam.u)
    S, _ = il.silhueta(cam, P, T, N); S = S[il.visivel(cam, S, z, .12)]; k, dk = il.curvatura_radial(cam, P, T, N); H, t = il.zero_malha(P, T, k); m = (dk[T[t]].mean(1) > np.quantile(abs(dk), .2)); H = H[m]; H = H[il.visivel(cam, H, z, .06)]
    def linhas(a, X, c, lw): a.add_collection(LineCollection(cam.projeta(X.reshape(-1, 3))[0].reshape(-1, 2, 2), colors=c, linewidths=lw)); a.set_xlim(0, 480); a.set_ylim(400, 0); a.set_aspect("equal"); limpa(a)
    fig, ax = paineis(4, 1.5); quadro(ax[0], desenha(cam, P, T, (.6, .7, .85), N=N), "iluminação comum"); linhas(ax[1], S, "k", .9); ax[1].set_title("silhuetas"); linhas(ax[2], S, "k", .9); linhas(ax[2], H, AZUL, .7); ax[2].set_title("e linhas sugestivas")
    I = np.ones(q.shape + (3,)); I[vis] = il.gooch(n[vis], luz); ax[3].imshow(I); linhas(ax[3], S, "k", .9); ax[3].set_title("tons frios e quentes"); ax[0].set_xlim(0, 480); ax[0].set_ylim(400, 0); print("silhueta", len(S), len(H)); salva(fig, "cap13_linhas")
    fig, ax = paineis(3, 1.75); I = np.ones(q.shape + (3,)); I[vis] = il.toon(n[vis], luz); ax[0].imshow(I); linhas(ax[0], S, "k", 1); ax[0].set_title("três tons")
    # hachura na direção perpendicular ao eixo de luz, projetada na tela
    k3 = 2; c3 = Camera((5.4, -9.5, 5.6), (0, 0, -.1), abertura=33, tam=(480 * k3, 400 * k3)); q, b, z = im.rasteriza(c3, P, T); vis = q >= 0; n = np.zeros(q.shape + (3,)); n[vis] = unit((b[vis][..., None] * N[T[q[vis]]]).sum(1))
    d = np.cross(n, luz); D = np.stack([-(d @ cam.v), d @ cam.u], -1); D[~vis] = (0, 1); tom = np.clip(.12 + 1.0 * np.clip(n @ luz, 0, 1), 0, 1); tom[~vis] = 1; h = il.hachura(tom, D, 9, 22); h[~vis] = 1; ax[1].imshow(gr_reduz(h, 2), cmap="gray"); linhas(ax[1], S, "k", 1); ax[1].set_title("hachura")
    g = Grade([-1]*3, [2/95]*3, campos.cabeca(96)); G = g.gradiente(); cam2 = Camera((2.2, 4.2, 1.2), (0, 0, 0), abertura=28, tam=(330, 330)); ax[2].imshow(contorno_volume(cam2, g, G)); limpa(ax[2], "contornos em volume"); salva(fig, "cap13_tons")


def gr_reduz(h, k): return h[:h.shape[0]//k*k, :h.shape[1]//k*k].reshape(h.shape[0]//k, k, h.shape[1]//k, k).mean((1, 3))


def contorno_volume(cam, g, G, dt=.008):
    """Opacidade |grad f| (1 - |n.v|)^p: só as bordas vistas de lado aparecem."""
    o, d = cam.raios(); t0, t1 = vo.caixa(o, d, g.o, g.o + g.h * (g.n - 1)); C, A = np.zeros(t0.shape + (3,)), np.zeros(t0.shape); M = np.linalg.norm(G.f, axis=-1).max()
    from scipy.ndimage import map_coordinates
    for k in range(int((t1 - t0).max() / dt)):
        t = t0 + (k + .5) * dt; m = t < t1; x = ((o[m] + t[m][:, None] * d[m]) - g.o) / g.h; f = map_coordinates(g.f, x.T, order=1); v = np.stack([map_coordinates(G.f[..., e], x.T, order=1) for e in range(3)], -1); r = np.linalg.norm(v, axis=1)
        a = 1 - np.exp(-14 * np.clip(r / M, 0, 1) * (1 - abs((v * d[m]).sum(1)) / np.maximum(r, 1e-9))**6 * dt * 12); c = np.where((f > 200)[:, None], (.12, .37, .66), (.79, .42, .06)); C[m] += ((1 - A[m]) * a)[:, None] * c; A[m] += (1 - A[m]) * a
    return C + (1 - A)[..., None]


# --------------------------------------------------------------------------------------- capítulo 14
def cap14():
    f = NUV.f; g = Grade.amostra(F.nuvem, (-3, -3, 0), (3, 3, 1.5), (128, 128, 32)); N = gr.piramide(g.f); fig, ax = paineis(4, 1.4); cam = Camera((3.4, -6, 5), (0, 0, .45), abertura=24, tam=(360, 270)); ceu = np.array([.32, .47, .66]); ref = None
    for k, a in enumerate(ax):
        q = Grade(g.o + g.h * (2**k - 1) / 2, g.h * 2**k, N[k]); I, _ = vo.lanca(cam, q, FTN, .03, q.gradiente(), fundo=ceu); ref = I if k == 0 else ref; print("nível", k, N[k].shape, N[k].size, np.sqrt(np.mean((I - ref)**2)).round(4)); quadro(a, I, "×".join(map(str, N[k].shape)))
    salva(fig, "cap14_niveis")
    X = Grade.amostra(F.pressao, (-3, -3), (3, 3), (41, 41)).pontos(); t = np.linspace(0, 1, 60); fase = lambda s: 40 / (1 + np.exp(-(s - .6) * 22)); D = np.array([F.pressao(X, fase(s)) for s in t]); fig, ax = paineis(3, 1.9)
    ks = range(2, 16); eo, eu = [], []
    for k in ks:
        q, e = gr.seleciona_quadros(D, k); eo.append(e); u = np.unique(np.rint(np.linspace(0, 59, k)).astype(int)); J = np.array([np.interp(np.arange(60), u, D[u, i, j]) for i in range(41) for j in range(41)]).T.reshape(D.shape); eu.append(np.sqrt(np.mean((J - D)**2)))
        if k == 7: q7 = q; print("sete quadros", q, e, eu[-1])
    ax[0].plot(t, fase(t) * 6 * campos.HORA * 100, color="k", lw=1); ax[0].plot(t[q7], fase(t[q7]) * 6 * campos.HORA * 100, "o", color=LAR, ms=3.5); ax[0].set_xlabel("tempo normalizado"); ax[0].set_ylabel("posição do olho (km)"); ax[1].plot(ks, eu, "s--", color=AZUL, ms=3, lw=1, label="uniformes"); ax[1].plot(ks, eo, "o-", color=LAR, ms=3, lw=1, label="ótimos"); ax[1].legend(); ax[1].set_xlabel("quadros guardados"); ax[1].set_ylabel("erro (hPa)"); ax[1].set_ylim(0)
    fv = g.f.astype(np.float32); ep = [10.**-k for k in np.arange(1, 5.1, .5)]; ax[2].loglog(ep, [fv.nbytes / len(gr.quantiza(fv, e)[0]) for e in ep], "o-", color=AZUL, ms=3, lw=1); ax[2].set_xlabel("erro máximo (g/kg)"); ax[2].set_ylabel("fator de compressão"); ax[2].set_yticks([2, 5, 10, 20], ["2", "5", "10", "20"]); ax[2].minorticks_off(); salva(fig, "cap14_tempo")


# --------------------------------------------------------------------------------------- capítulo 15
def cap15():
    fig, ax = plt.subplots(figsize=(LARG, 1.5)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 24)
    def cx(x, y, w, t, s, c=CLARO): ax.add_patch(plt.matplotlib.patches.FancyBboxPatch((x, y), w, 6, boxstyle="round,pad=.3", fc=c, ec="none")); ax.text(x + w/2, y + 3.9, t, ha="center", va="center", fontsize=8); ax.text(x + w/2, y + 1.2, s, ha="center", va="center", fontsize=7, color=CINZA)
    seta = lambda a, b: ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=CINZA, lw=.8, mutation_scale=7))
    cx(0, 9, 16, "leitor", "vtkImageData"); cx(23, 17, 18, "contorno", "vtkPolyData"); cx(23, 1, 18, "linhas e tubos", "vtkPolyData"); cx(49, 17, 14, "mapeador", "cores, GPU"); cx(49, 1, 14, "mapeador", "cores, GPU"); cx(69, 17, 9, "ator", "posição"); cx(69, 1, 9, "ator", "posição"); cx(86, 9, 13, "cena", "câmera, luz")
    for a, b in (((16.7, 13), (22.3, 19)), ((16.7, 11), (22.3, 5)), ((41.7, 20), (48.3, 20)), ((41.7, 4), (48.3, 4)), ((63.7, 20), (68.3, 20)), ((63.7, 4), (68.3, 4)), ((78.7, 19), (85.3, 13)), ((78.7, 5), (85.3, 11))): seta(a, b)
    salva(fig, "cap15_vtk")


# --------------------------------------------------------------------------------------- capítulo 16
def cap16():
    N = np.array([11, 21, 41, 81]); h = 2.61 / (N - 1); d, nf, ng = [], [], []
    for n in N:
        f = lambda x: 1 - np.linalg.norm(x, axis=-1); g = Grade.amostra(f, [-1.3]*3, [1.31]*3, [n]*3); P, T = iso.marching_cubes(g, 0); U = unit(P); d.append(abs(np.linalg.norm(P, axis=1) - 1).max()); ang = lambda A: np.degrees(np.arccos(np.clip((A * U).sum(1), -1, 1))).max(); nf.append(ang(im.normais(P, T))); ng.append(ang(-unit(g.gradiente()(P))))
    fig, ax = paineis(3, 2.0, width_ratios=(1.15, 1, 1)); ax[0].loglog(h, d, "o-", color="k", ms=3, lw=1, label="posição"); ax[0].loglog(h, nf, "s--", color=LAR, ms=3, lw=1, label="normal das faces (°)"); ax[0].loglog(h, ng, "^:", color=AZUL, ms=3, lw=1, label="normal do gradiente (°)"); ax[0].legend(loc="lower right", handlelength=1.6, bbox_to_anchor=(1.05, -.02)); ax[0].set_ylim(1e-8, 40); ax[0].set_xlabel("$h$"); ax[0].set_ylabel("erro máximo"); ax[0].set_xticks([.03, .1, .3], ["0,03", "0,1", "0,3"]); ax[0].minorticks_off()
    rng = np.random.default_rng(1); M = 40; X = Grade.amostra(F.pressao, (-2, -2), (2.5, 2.5), (91, 91)); f = []
    for _ in range(M):
        q = Furacao(V=50 + 6 * rng.standard_normal(), R=.5 * np.exp(.12 * rng.standard_normal())); c = rng.multivariate_normal((.2, .2), [[.09, .05], [.05, .05]]); f.append(q.pressao(X.pontos() - c))
    f = np.array(f)
    for q in f: segmentos(ax[1], ct.marching_squares(Grade(X.o, X.h, q), 1000), AZUL, .35)
    pr = (f < 1000).mean(0); H = ax[2].imshow(pr.T, origin="lower", extent=(-2, 2.5, -2, 2.5), cmap=ListedColormap(cor.uniforme([[98, 0, 0], [70, 0, -30], [35, 5, -45]])), vmin=0, vmax=1); segmentos(ax[2], ct.marching_squares(Grade(X.o, X.h, f.mean(0)), 1000), LAR, 1.2); print("conjunto: P máx", pr.max(), "área média", np.mean([(q < 1000).mean() for q in f]) * 4.5**2, "área da média", (f.mean(0) < 1000).mean() * 4.5**2)
    for a, t in ((ax[1], "isóbara de 1000 hPa, 40 membros"), (ax[2], "probabilidade")): a.set_aspect("equal"); a.set_xlim(-1.4, 1.8); a.set_ylim(-1.4, 1.8); limpa(a, t)
    ax[1].set_title("40 isóbaras de 1000 hPa"); cb = fig.colorbar(H, ax=ax[2], shrink=.8); cb.outline.set_visible(False); cb.set_ticks([0, .5, 1], labels=["0", "0,5", "1"]); salva(fig, "cap16_conv")


if __name__ == "__main__":
    SAIDA.mkdir(exist_ok=True)
    for c in sys.argv[1:] or [f"cap{k}" for k in range(17)]:
        t = time.time(); globals()[c](); print(f"-- {c}: {time.time() - t:.1f} s", flush=True)
