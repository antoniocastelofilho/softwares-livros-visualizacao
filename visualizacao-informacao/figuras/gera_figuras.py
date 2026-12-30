"""Gera as figuras do livro e imprime os números citados no texto.
Uso: python figuras/gera_figuras.py [cap ...]
Grava em figuras/saida."""
import inspect, logging, pathlib, runpy, sys
logging.disable(logging.WARNING)
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle, Wedge
from visinfo import (dados, percepcao as pe, cores as co, escalas as es, distribuicoes as di, series as se, geo,
                     multivariada as mu, projecao as pr, arvores as ar, grafos as gr, texto as tx,
                     interacao as it, mineracao as mi, avaliacao as av, midia as md)

SAIDA = pathlib.Path(__file__).resolve().parent / "saida"
AZUL, LAR, VERM, CINZA, CLARO, VERDE = "#1f5fa8", "#c96a10", "#b3202a", "#6b6b6b", "#dce8f5", "#3a8f5c"
OURO, ROXO = "#b79a00", "#7a4a9a"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.formatter.useoffset": False,
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 3,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "savefig.dpi": 300})
LARG = 6.2
_fm = matplotlib.font_manager.fontManager                         # só o corpo 10 da Latin Modern
_fm.ttflist = [f for f in _fm.ttflist if f.name != "Latin Modern Roman" or "lmroman10-" in f.fname]
_num = matplotlib.ticker.ScalarFormatter.__call__                 # vírgula decimal nos eixos
matplotlib.ticker.ScalarFormatter.__call__ = lambda self, x, pos=None: _num(self, x, pos).replace(".", "{,}" if "$" in _num(self, x, pos) else ",")
SEQ, DIV = ListedColormap(co.sequencial(256)[::-1]), ListedColormap(co.divergente(255))
REG = {"Norte": VERDE, "Nordeste": LAR, "Centro-Oeste": ROXO, "Sudeste": AZUL, "Sul": VERM}


def salva(fig, nome):
    fig.savefig(SAIDA / f"{nome}.pdf"); plt.close(fig)


def limpa(ax, titulo=None, igual=True):
    if igual:
        ax.set_aspect("equal")
    ax.axis("off")
    if titulo:
        ax.set_title(titulo)


def paineis(l=1, c=1, alt=2.0, **k):
    return plt.subplots(l, c, figsize=(LARG, alt), layout="constrained", **k)


def caixas(ax, itens, setas, cor=AZUL, tam=8):
    """Diagrama de caixas: itens = {nome: (x, y, larg, alt, texto)}."""
    for x, y, w, h, t in itens.values():
        ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0,rounding_size=.08", fc=CLARO, ec=cor, lw=.8))
        ax.text(x, y, t, ha="center", va="center", fontsize=tam, linespacing=1.15)
    for a, b, *r in setas:
        (xa, ya, wa, ha, _), (xb, yb, wb, hb, _) = itens[a], itens[b]
        if abs(xb - xa) > (wa + wb) / 2:
            s = np.sign(xb - xa); p, q = (xa + s * wa/2, ya), (xb - s * wb/2, yb)
        else:
            s = np.sign(yb - ya); p, q = (xa, ya + s * ha/2), (xb, yb - s * hb/2)
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=.8, color=r[0] if r else CINZA,
                                     connectionstyle=f"arc3,rad={r[1] if len(r) > 1 else 0}", shrinkA=1, shrinkB=1))
    ax.axis("off")


def mil(x, _=None):
    return f"{x:,.0f}".replace(",", ".")


def virg(x, _=None):
    return f"{x:g}".replace(".", ",")


MUN = dados.carrega("municipios")
UFS = sorted(set(MUN["uf"]))
REGIAO = {u: str(MUN["regiao"][MUN["uf"] == u][0]) for u in UFS}
EST = dados.estados()
POP = dados.agrega(MUN["uf"], MUN["pop"], np.sum)
AREA = {s: sum(geo.area_km2(a) for a in EST[s]) for s in UFS}
DENS = {s: POP[s] / AREA[s] for s in UFS}
AUT = dados.carrega("autos")
CORG = {"EUA": AZUL, "Europa": LAR, "Japão": VERDE}
COLS = ["km_l", "cilindrada", "potencia", "peso", "aceleracao", "ano"]
ROT = {"km_l": "consumo", "cilindrada": "cilindrada", "potencia": "potência", "peso": "peso", "aceleracao": "0 a 60 mi/h", "ano": "ano"}


def mapa(ax, cor, titulo=None, lw=.3, proj=geo.albers, borda="white"):
    for s, aneis in EST.items():
        c = cor(s) if callable(cor) else cor
        ax.add_collection(PolyCollection([np.column_stack(proj(*a.T)) for a in aneis], fc=c, ec=borda, lw=lw))
    ax.autoscale(); limpa(ax, titulo)


FRONTEIRAS = """AC:AM RO|AL:SE PE BA|AP:PA|AM:RR PA MT RO|BA:SE PE PI TO GO MG ES|CE:PI PE PB RN|DF:GO MG|ES:MG RJ
GO:TO MG MS MT|MA:PA TO PI|MT:RO PA TO MS|MS:MG SP PR|MG:RJ SP|PA:RR TO|PB:RN PE|PR:SP SC|PE:PI|PI:TO|RJ:SP|RS:SC"""


def vizinhos_uf():
    """Pares de estados que dividem fronteira."""
    pares = [(l.split(":")[0], v) for l in FRONTEIRAS.replace("\n", "|").split("|") for v in l.split(":")[1].split()]
    return sorted({tuple(sorted((UFS.index(a), UFS.index(b)))) for a, b in pares})


def tabela_uf():
    X, cols = [], ["população", "densidade", "municípios", "mediana", "capital"]
    for s in UFS:
        m = MUN["uf"] == s
        X.append([np.log10(POP[s]), np.log10(DENS[s]), np.log10(m.sum()), np.log10(np.median(MUN["pop"][m])),
                  100 * MUN["pop"][m & (MUN["capital"] == 1)].sum() / POP[s]])
    return np.array(X), cols


def paralelas(ax, X, rot, cores, lw=.6, alpha=.5, ordem=None):
    ordem = range(X.shape[1]) if ordem is None else ordem
    N = dados.normaliza(X, "minmax")[:, list(ordem)]; t = np.arange(N.shape[1])
    ax.add_collection(LineCollection([np.column_stack([t, n]) for n in N], colors=cores, lw=lw, alpha=alpha))
    for k, j in enumerate(ordem):
        ax.axvline(k, color="k", lw=.7)
        a, b = X[:, j].min(), X[:, j].max()
        ax.text(k, 1.03, rot[j], ha="center", va="bottom", fontsize=8)
    ax.set_xlim(-.05, len(t) - .95); ax.set_ylim(-.02, 1.02); ax.axis("off")


def cap0():
    fig, ax = paineis(alt=2.5)
    c = {"d": (1, 2, 1.5, .9, "dados\n2, 3"), "p": (1, .6, 1.5, .8, "percepção e cor\n3, 4"), "m": (3.2, 1.3, 1.5, .9, "marcas e canais\n5"),
         "a": (5.7, 2.75, 2.1, .42, "distribuições 6, séries 7"), "b": (5.7, 2.2, 2.1, .42, "mapas 8"),
         "c": (5.7, 1.65, 2.1, .42, "tabelas 9, projeção 10"), "e": (5.7, 1.1, 2.1, .42, "árvores 11, grafos 12"),
         "f": (5.7, .55, 2.1, .42, "texto 13"), "i": (8.3, 2.2, 1.7, .9, "interação 14\nmineração 15"), "v": (8.3, .85, 1.7, .8, "avaliação\ne projeto 16")}
    c["d"] = (1, 2, 1.5, .9, "dados\n2")
    caixas(ax, c, [("d", "m"), ("p", "m")] + [("m", k) for k in "abcef"] + [(k, "i") for k in "abcef"] + [("i", "v")])
    ax.set_xlim(0, 9.3); ax.set_ylim(.1, 3.05); salva(fig, "cap0_mapa")

    p = MUN["pop"]
    fig, ax = paineis(1, 3, 1.9)
    ax[0].hist(p / 1e6, 60, color=AZUL); ax[0].set(xlabel="população (milhões)", ylabel="municípios", title="(a) escala linear")
    l = np.log10(p); ax[1].hist(l, 40, color=AZUL); ax[1].axvline(np.log10(np.median(p)), color=LAR, lw=1)
    ax[1].set(xlabel="população", title="(b) escala logarítmica", xticks=[3, 4, 5, 6, 7], xticklabels=["mil", "10 mil", "100 mil", "1 mi", "10 mi"])
    ax[1].tick_params(axis="x", labelsize=7)
    q = np.sort(p)[::-1]; k = np.arange(1, len(q) + 1)
    ax[2].plot(100 * k / len(q), 100 * np.cumsum(q) / q.sum(), color=AZUL); i = int(np.searchsorted(np.cumsum(q), q.sum() / 2))
    ax[2].plot(100 * (i + 1) / len(q), 50, "o", color=LAR, ms=4); ax[2].annotate(f"{i+1} municípios,\nmetade da população", (100 * (i+1) / len(q), 50), (20, 30), fontsize=8)
    ax[2].set(xlabel="% dos municípios, do maior ao menor", ylabel="% da população", title="(c) concentração", ylim=(0, 102))
    salva(fig, "cap0_distrib")
    print("municípios < 20 mil:", (p < 20000).mean().round(3), " > 1 mi:", (p > 1e6).sum())

    fig, ax = paineis(1, 3, 2.25)
    x, y = geo.albers(MUN["lon"], MUN["lat"])
    mapa(ax[0], "#efefef", "(a) os 5.570 municípios", borda="#bbbbbb"); ax[0].scatter(x, y, s=.25, color=AZUL, lw=0)
    f = es.linear((np.log10(min(DENS.values())), np.log10(max(DENS.values()))), (0, 1))
    mapa(ax[1], lambda s: SEQ(float(f(np.log10(DENS[s])))), "(b) habitantes por km²")
    sm = plt.cm.ScalarMappable(matplotlib.colors.LogNorm(min(DENS.values()), max(DENS.values())), SEQ)
    fig.colorbar(sm, ax=ax[1], shrink=.5, ticks=[3, 10, 30, 100, 300], format=virg, aspect=12)
    mapa(ax[2], "#efefef", "(c) população", borda="#bbbbbb")
    r = es.sqrt_area(p.max(), .085)(p); o = np.argsort(-p)[:300]
    for i in o:
        ax[2].add_patch(Circle((x[i], y[i]), r[i], fc=LAR, alpha=.55, ec="white", lw=.2))
    salva(fig, "cap0_brasil")

    br = ar.de_caminhos(list(zip(zip(MUN["regiao"], MUN["uf"], MUN["nome"]), p)), "Brasil")
    fig, ax = paineis(alt=3.1)
    treemap(ax, br, 160, 80, 3); salva(fig, "cap0_arvore")

    E = vizinhos_uf(); A = gr.adjacencia(27, E); b = gr.intermediacao(A); g = A.sum(1)
    print("fronteiras:", len(E), " graus:", sorted([(int(g[i]), UFS[i]) for i in range(27)])[-3:], " interm.:", [UFS[i] for i in np.argsort(-b)[:3]])
    fig, ax = paineis(1, 2, 2.6, width_ratios=(1, 1.5))
    Y = gr.por_estresse(A); Y = alinha(Y, np.array([[MUN["lon"][(MUN["uf"] == s) & (MUN["capital"] == 1)][0], MUN["lat"][(MUN["uf"] == s) & (MUN["capital"] == 1)][0]] for s in UFS]))
    nos(ax[0], Y, E, [REG[REGIAO[s]] for s in UFS], UFS, 85, 5.5); limpa(ax[0], "(a) fronteiras entre estados")
    X, cols = tabela_uf(); paralelas(ax[1], X, cols, [REG[REGIAO[s]] for s in UFS], 1, .75)
    ax[1].set_title("(b) cinco medidas de cada estado", pad=16)
    for i, (r_, c_) in enumerate(REG.items()):
        ax[1].text(.02 + .2 * i, -.1, r_, color=c_, fontsize=8, transform=ax[1].transAxes)
    salva(fig, "cap0_rede")

    nomes = [tx.palavras(n, tx.VAZIAS | {"d"}) for n in MUN["nome"]]; N, v = tx.matriz_termos(nomes); s = N.sum(0)
    fig, ax = paineis(1, 2, 2.1, width_ratios=(1.35, 1)); desenha_nuvem(ax[0], v, s, 45, 21); ax[0].set_title("(a) palavras nos nomes dos municípios")
    d = dados.carrega("dengue"); t = np.arange(len(d["casos"])) / 52.18 + 2015
    ax[1].fill_between(t, d["casos"], color=AZUL, lw=0); ax[1].set(title="(b) dengue em São Carlos, casos por semana", xticks=range(2015, 2026, 2)); ax[1].yaxis.set_major_formatter(mil)
    salva(fig, "cap0_texto")


def alinha(Y, R):
    """Gira, reflete e escala Y para ficar parecido com R (Procrustes)."""
    a, b = Y - Y.mean(0), R - R.mean(0); U, s, V = np.linalg.svd(a.T @ b)
    return a @ U @ V * s.sum() / (a**2).sum()


def nos(ax, Y, E, cor, rot=None, tam=60, fonte=7, lw=.6, larg=None):
    ax.add_collection(LineCollection([Y[[i, j]] for i, j in E], colors="#a5a5a5", lw=lw if larg is None else larg, zorder=1))
    ax.scatter(*Y.T, s=tam, c=cor, zorder=2, ec="white", lw=.5)
    for i, r in enumerate(rot if rot is not None else []):
        ax.text(*Y[i], r, ha="center", va="center", fontsize=fonte, color="white", zorder=3)
    ax.margins(.06)


def desenha_nuvem(ax, v, s, n, maior, menor=5.5):
    """Tamanho da fonte proporcional à raiz da contagem."""
    o = np.argsort(-s)[:n]; f = np.maximum(maior * np.sqrt(s[o] / s[o[0]]), menor)
    cx = [(.0125 * t * (len(v[i]) + .6), .021 * t) for i, t in zip(o, f)]
    P = tx.nuvem(cx, .012)
    for (x, y), i, t, k in zip(P, o, f, range(n)):
        ax.text(x, y, v[i], fontsize=t, ha="center", va="center", color=[AZUL, CINZA, LAR][k % 3])
    c = np.array(cx); ax.set_xlim((P[:, 0] - c[:, 0] / 2).min(), (P[:, 0] + c[:, 0] / 2).max())
    ax.set_ylim((P[:, 1] - c[:, 1] / 2).min(), (P[:, 1] + c[:, 1] / 2).max()); ax.axis("off")


def treemap(ax, br, W, H, rotulos=2):
    for n, k, x, y, w, h in ar.quadrificado(br, 0, 0, W, H):
        if k == 1:
            cor = REG[n.nome]
        if k == 3:
            ax.add_patch(Rectangle((x, y), w, h, fc=cor, ec="white", lw=.08))
        if k == 2:
            ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="white", lw=1.3, zorder=3))
        if k == 3 and rotulos > 2 and n.valor > 1.4e6 and w > 13 or k == 3 and rotulos > 2 and n.nome == "Rio de Janeiro":
            ax.text(x + w/2, y + h/2, n.nome.replace("Rio de Janeiro", "Rio de\nJaneiro").replace("Belo Horizonte", "Belo\nHorizonte"), ha="center", va="center", color="white", fontsize=5.5, zorder=4)
    ax.set_xlim(0, W); ax.set_ylim(0, H); limpa(ax)
    for i, (r, c) in enumerate(REG.items()):
        ax.text(W * (.02 + .2 * i), -4, r, color=c, fontsize=8)


def cap1():
    fig, ax = paineis(1, 4, 1.7, sharex=True, sharey=True)
    A = dados.ANSCOMBE
    for k, (i, j) in enumerate([(0, 1), (0, 2), (0, 3), (4, 5)]):
        ax[k].plot([3, 20], [4.5, 13], color=LAR, lw=1); ax[k].plot(A[:, i], A[:, j], "o", ms=3.5, color=AZUL); ax[k].set_title("I II III IV".split()[k])
    salva(fig, "cap1_anscombe")
    # slides do capítulo 1: outros conjuntos com os mesmos resumos
    gemeo = runpy.run_path(str(SAIDA.parents[1] / "exemplos/aula01.py"))["gemeo"]
    fig, ax = paineis(1, 3, 1.7, sharex=True, sharey=True); x, y = A[:, 0], A[:, 1]
    for a, z, t in zip(ax, (abs(x - 9), 1.0 * (x > 9), (-1) ** x), ("V", "degrau", "zigue-zague")):
        a.plot([3, 15], [4.5, 10.5], color=LAR, lw=1); a.plot(x, gemeo(x, z, y.mean(), y.std(ddof=1), np.corrcoef(x, y)[0, 1]), "o", ms=3.5, color=AZUL); a.set_title(t)
    salva(fig, "cap1_gemeos")
    fig, ax = paineis(alt=1.65)
    c = {k: (x, 1.3, 1.35, .75, t) for k, x, t in [("a", .9, "dados\nbrutos"), ("b", 2.9, "tabelas"), ("c", 4.9, "estruturas\nvisuais"), ("d", 6.9, "vistas"), ("e", 8.9, "pessoa\ne tarefa")]}
    caixas(ax, c, [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e")])
    for x, t in [(1.9, "transforma"), (3.9, "mapeia"), (5.9, "enquadra")]:
        ax.text(x, 1.95, t, ha="center", fontsize=8, color=LAR)
        ax.add_patch(FancyArrowPatch((8.9, .9), (x, .95), arrowstyle="-|>", mutation_scale=7, lw=.7, color=LAR, connectionstyle="arc3,rad=-.16"))
    ax.text(5.4, -.02, "interação", ha="center", color=LAR, fontsize=8); ax.set_xlim(0, 9.7); ax.set_ylim(-.15, 2.15); salva(fig, "cap1_processo")
    # a mesma tabela, três tarefas
    ano = AUT["ano"]; anos = np.unique(ano); fig, ax = paineis(1, 3, 1.95)
    m = [dados.agrega(ano[AUT["origem"] == o], AUT["km_l"][AUT["origem"] == o]) for o in CORG]
    for o, d in zip(CORG, m):
        ax[0].plot([float(k) for k in d], d.values(), color=CORG[o], lw=1.3); ax[0].text(1982.2, list(d.values())[-1], o, color=CORG[o], fontsize=8, va="center")
    ax[0].set(title="(a) tendência", ylabel="km/L", xlim=(1970, 1985), xticks=[1970, 1976, 1982])
    ax[1].scatter(AUT["peso"], AUT["km_l"], s=5, c=[CORG[o] for o in AUT["origem"]], alpha=.7, lw=0); ax[1].set(title="(b) relação", xlabel="peso (kg)")
    ax[1].xaxis.set_major_formatter(mil)
    g = np.linspace(2, 21, 200)
    for k, o in enumerate(CORG):
        x = AUT["km_l"][AUT["origem"] == o]; f = di.kde(x, g); ax[2].fill_between(g, k * .2, k * .2 + f, color=CORG[o], alpha=.75, lw=0)
    ax[2].set(title="(c) distribuição", xlabel="km/L", yticks=[]); ax[2].spines["left"].set_visible(False)
    salva(fig, "cap1_tarefas")


def cap2():
    p = MUN["pop"][MUN["uf"] == "SP"]; fig, ax = paineis(1, 4, 1.6)
    for a, (t, v) in zip(ax, [("(a) min-max", dados.normaliza(p[:, None], "minmax")[:, 0]), ("(b) escore z", dados.normaliza(p[:, None])[:, 0]),
                              ("(c) robusta", dados.normaliza(p[:, None], "robusta")[:, 0]), ("(d) logaritmo", np.log10(p))]):
        a.hist(v, 40, color=AZUL); a.set_title(t)
        if t[1] != "d": a.set_yscale("log")
    ax[0].set_ylabel("municípios de SP"); salva(fig, "cap2_normaliza")
    X = dados.matriz(AUT, COLS[:5]); f = np.isnan(X[:, 2]); Y = dados.imputa_knn(X)
    rng = np.random.default_rng(0); ok = np.flatnonzero(~f); esc = rng.choice(ok, 80, replace=False)
    Z = X.copy(); Z[esc, 2] = np.nan; K = dados.imputa_knn(Z)
    e1 = np.sqrt(np.mean((K[esc, 2] - X[esc, 2])**2)); e2 = np.sqrt(np.mean((np.nanmean(Z[:, 2]) - X[esc, 2])**2)); print("imputação: erro knn", e1.round(1), "média", e2.round(1))
    fig, ax = paineis(1, 2, 2.1, sharey=True)
    for a, v, t in [(ax[0], np.full(80, np.nanmean(Z[:, 2])), "(a) média da coluna"), (ax[1], K[esc, 2], "(b) média de 5 vizinhos")]:
        a.scatter(X[~np.isnan(Z[:, 2]), 3], X[~np.isnan(Z[:, 2]), 2], s=5, color="#b8b8b8", lw=0); a.scatter(X[esc, 3], v, s=9, color=LAR, lw=0); a.set(title=t, xlabel="peso (kg)"); a.xaxis.set_major_formatter(mil)
    ax[0].set_ylabel("potência (hp)"); salva(fig, "cap2_falta")
    # Simpson
    n = np.linspace(800, 2300, 2); fig, ax = paineis(1, 2, 2.0, sharey=True); a, k = AUT["aceleracao"], AUT["km_l"]
    b = np.polyfit(a, k, 1); ax[0].scatter(a, k, s=5, color="#999999", lw=0); ax[0].plot([8, 25], np.polyval(b, [8, 25]), color=LAR); print("simpson: r total", np.corrcoef(a, k)[0, 1].round(2), "incl", b[0].round(2))
    ax[0].set(title="(a) todos", xlabel="0 a 60 mi/h (s)", ylabel="km/L"); ax[1].set(title="(b) por número de cilindros", xlabel="0 a 60 mi/h (s)")
    for c, cor in [(4, VERDE), (6, LAR), (8, AZUL)]:
        m = AUT["cilindros"] == c; b = np.polyfit(a[m], k[m], 1); ax[1].scatter(a[m], k[m], s=5, color=cor, lw=0, alpha=.6); ax[1].plot([a[m].min(), a[m].max()], np.polyval(b, [a[m].min(), a[m].max()]), color=cor, label=f"{c}")
        print("  ", c, np.corrcoef(a[m], k[m])[0, 1].round(2), "incl", b[0].round(2))
    ax[1].legend(ncols=3, loc="upper center"); salva(fig, "cap2_grupos")


def cap3():
    I = np.linspace(0, 10, 200); fig, ax = paineis(1, 3, 1.9, width_ratios=(1.25, 1, 1.1))
    for (n, a), c in zip(pe.EXPOENTES.items(), (AZUL, LAR, VERDE)):
        ax[0].plot(I, pe.stevens(I, a), color=c); ax[0].text(10.2, 10**a, n, color=c, va="center", fontsize=8)
    ax[0].set(xlabel="intensidade física", ylabel="magnitude percebida", xlim=(0, 14.5), xticks=[0, 5, 10], title="(a) lei de Stevens")
    for x, h in [(0, 1), (1, 1.06)]:
        ax[1].add_patch(Rectangle((x, 0), .45, h, fc=AZUL))
    for x, h in [(2.4, 1), (3.4, 1.06)]:
        ax[1].add_patch(Rectangle((x, 0), .45, h, fc=AZUL)); ax[1].add_patch(Rectangle((x, 0), .45, 1.15, fill=False, ec="k", lw=.7))
    ax[1].set_xlim(-.2, 4.1); ax[1].set_ylim(0, 1.3); limpa(ax[1], "(b) comprimento e moldura", False)
    for x, r in [(0, 1), (3.1, 2**.5)]:
        ax[2].add_patch(Circle((x, 0), r, fc=LAR))
    ax[2].text(0, -2.1, "1", ha="center"); ax[2].text(3.1, -2.1, "2", ha="center"); ax[2].set_xlim(-1.3, 4.8); ax[2].set_ylim(-2.4, 1.8); limpa(ax[2], "(c) áreas na razão 1:2")
    salva(fig, "cap3_leis")
    rng = np.random.default_rng(4); g = np.stack(np.meshgrid(np.arange(9), np.arange(8)), -1).reshape(-1, 2) + rng.uniform(-.25, .25, (72, 2)); al = 40
    fig, ax = paineis(1, 4, 1.75)
    ax[0].scatter(*g.T, s=16, c=[LAR if i == al else AZUL for i in range(72)]); ax[0].set_title("(a) matiz")
    m = np.arange(72) != al; ax[1].scatter(*g[m].T, s=16, marker="s", c=AZUL); ax[1].scatter(*g[al], s=18, c=AZUL); ax[1].set_title("(b) forma")
    q = rng.random(72) < .5; q[al] = False; ax[2].scatter(*g[q].T, s=16, marker="s", c=LAR); q2 = ~q; q2[al] = False
    ax[2].scatter(*g[q2].T, s=16, c=AZUL); ax[2].scatter(*g[al], s=18, c=LAR); ax[2].set_title("(c) conjunção")
    for i, (x, y) in enumerate(g):
        t = np.pi / 2 if i != al else np.pi / 4; ax[3].plot([x - .3 * np.cos(t), x + .3 * np.cos(t)], [y - .3 * np.sin(t), y + .3 * np.sin(t)], color=AZUL, lw=1.3)
    ax[3].set_title("(d) orientação"); [limpa(a) for a in ax]; salva(fig, "cap3_atencao")
    fig, ax = paineis(1, 5, 1.45); u = np.arange(6)
    X, Y = np.meshgrid(u, u); ax[0].scatter(X + (X // 2) * .7, Y, s=9, color=AZUL); ax[0].set_title("proximidade")
    ax[1].scatter(X, Y, s=9, c=np.where(Y.ravel() % 2, LAR, AZUL)); ax[1].set_title("similaridade")
    ax[2].scatter(X, Y, s=9, color=AZUL)
    for k in range(6): ax[2].plot([k, k], [0, 5], color=AZUL, lw=.9)
    ax[2].set_title("conexão"); t = np.linspace(-2.5, 2.5, 26); ax[3].scatter(t, t**3 / 7, s=5, color=AZUL); ax[3].scatter(t, 1.5 - .5 * t, s=5, color=AZUL); ax[3].set_title("continuidade")
    for a0 in range(0, 360, 60): ax[4].add_patch(Wedge((0, 0), 1, a0, a0 + 35, width=.08, fc=AZUL))
    ax[4].set_xlim(-1.2, 1.2); ax[4].set_ylim(-1.2, 1.2); ax[4].set_title("fechamento"); [limpa(a) for a in ax]; salva(fig, "cap3_gestalt")


def jato(n=256):
    return co.arco_iris(n)


def cap4():
    fig, ax = paineis(2, 3, 2.1, height_ratios=(1, 3.4), sharex=True)
    for k, (t, p) in enumerate([("(a) arco-íris (jet)", jato()), ("(b) viridis", plt.get_cmap("viridis").colors), ("(c) sequencial do livro", co.sequencial())]):
        p = np.asarray(p); ax[0, k].imshow(p[None], aspect="auto", extent=(0, 1, 0, 1)); limpa(ax[0, k], t, False); x = np.linspace(0, 1, len(p))
        ax[1, k].plot(x, co.rgb_lab(p)[:, 0], color=AZUL); s = co.passos(p[::8]); ax[1, k].plot(x[::8][1:], s * 4, color=LAR, lw=1); ax[1, k].set_ylim(0, 105); r = co.passos(p); print(t, "razão dos passos", (r.max() / r.min()).round(1))
    ax[1, 0].set_ylabel("$L^*$ (azul)\npasso (laranja, ×4)"); salva(fig, "cap4_perfis")
    a, b = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-2, 2, 130)); z = np.exp(-(a**2 + b**2) / 2.2) + .35 * np.exp(-((a - 1.6)**2 + (b + .8)**2) / .35)
    fig, ax = paineis(1, 3, 1.5)
    for q, c, t in zip(ax, (ListedColormap(jato()), ListedColormap(co.sequencial())), ("(a) arco-íris", "(b) sequencial")):
        q.imshow(z, cmap=c); limpa(q, t)
    c = co.simula(jato(), "deutan"); ax[2].imshow(z, cmap=ListedColormap(c)); limpa(ax[2], "(c) arco-íris, deuteranopia"); salva(fig, "cap4_arco")
    fig, ax = paineis(3, 1, 1.35)
    for q, p, t in zip(ax, (co.sequencial(9), co.divergente(9), co.categorica(9)), ("sequencial", "divergente", "categórica")):
        q.imshow(p[None], aspect="auto"); q.set_yticks([0], [t]); q.set_xticks([]); q.tick_params(length=0); [s.set_visible(False) for s in q.spines.values()]
    salva(fig, "cap4_tipos")
    fig, ax = paineis(2, 4, 1.75); ruim = np.array([[.84, .15, .16], [.17, .63, .17], [.55, .34, .29], [1, .5, .05], [.45, .45, .1]]); boa = co.categorica(5); rng = np.random.default_rng(1); X = rng.normal(size=(5, 14, 2)) + np.array([[0, 0], [4, 0], [2, 3], [6, 3], [8, 0]])[:, None]
    for l, p in enumerate((ruim, boa)):
        for k, v in enumerate(("normal", "protan", "deutan", "tritan")):
            c = p if v == "normal" else co.simula(p, v)
            for i in range(5): ax[l, k].scatter(*X[i].T, s=7, color=c[i], lw=0)
            limpa(ax[l, k], ["visão comum", "protanopia", "deuteranopia", "tritanopia"][k] if l == 0 else None)
    salva(fig, "cap4_daltonismo")
    fig, ax = paineis(1, 2, 1.25); ax[0].imshow(np.linspace(.15, .85, 200)[None], cmap="gray", vmin=0, vmax=1, aspect="auto", extent=(0, 10, 0, 2))
    ax[0].add_patch(Rectangle((1, .75), 8, .5, color=".5")); limpa(ax[0], "(a) a barra tem um só cinza", False)
    for k, f in enumerate((".85", ".35")):
        ax[1].add_patch(Rectangle((k * 3, 0), 2.8, 2, color=f)); ax[1].add_patch(Rectangle((k * 3 + 1, .65), .8, .7, color=co.lch_rgb(60, 40, 60)))
    ax[1].set_xlim(0, 5.8); ax[1].set_ylim(0, 2); limpa(ax[1], "(b) os dois quadrados têm a mesma cor", False); salva(fig, "cap4_contexto")


def cap5():
    v = np.array([.3, .55, .8, 1.]); fig, ax = paineis(2, 5, 2.1)
    def base(a, t): a.set_xlim(-.6, 3.6); a.set_ylim(-.25, 1.25); limpa(a, t, False)
    a = ax.ravel(); X = np.arange(4)
    a[0].plot([-.4, 3.4], [0, 0], color=CINZA, lw=.7); a[0].plot(X, v, "o", color=AZUL, ms=4); base(a[0], "posição, mesma escala")
    for i in X: a[1].plot([i, i], [0, 1.1], color=CINZA, lw=.6); a[1].plot(i, v[i] * .8 + .1 * (i % 2), "o", color=AZUL, ms=4)
    base(a[1], "posição, escalas várias")
    for i in X: a[2].plot([i, i], np.array([0, v[i]]) + [.2, 0, .1, .05][i], color=AZUL, lw=4, solid_capstyle="butt")
    base(a[2], "comprimento")
    for i in X: t = v[i] * 1.3; a[3].plot([i - .3, i - .3 + .7 * np.cos(t)], [.1, .1 + 1.0 * np.sin(t)], color=AZUL, lw=1.4)
    base(a[3], "inclinação")
    a[4].scatter(X, [.5] * 4, s=170 * v, color=AZUL); base(a[4], "área")
    a[5].scatter(X, [.5] * 4, s=110, c=co.interpola(co.sequencial()[::-1], v), marker="s"); base(a[5], "luminosidade")
    a[6].scatter(X, [.5] * 4, s=110, c=co.lch_rgb(62, v * 80 - 20, 30), marker="s"); base(a[6], "saturação")
    a[7].scatter(X, [.5] * 4, s=110, c=[AZUL, LAR, VERDE, ROXO], marker="s"); base(a[7], "matiz (categorias)")
    for i, m in enumerate("os^D"): a[8].plot(i, .5, m, color=AZUL, ms=7)
    base(a[8], "forma (categorias)")
    for i in X: a[9].add_patch(Rectangle((i - .35, .1), .7, .8, fc="white", ec=AZUL, hatch=["", "//", "xx", ".."][i], lw=.6))
    base(a[9], "textura (categorias)"); [q.title.set_fontsize(7.5) for q in a]; salva(fig, "cap5_canais")
    val = np.array([23, 19, 21, 18, 19.]); nom = list("ABCDE"); fig, ax = paineis(1, 4, 1.6)
    ax[0].pie(val, labels=nom, colors=co.categorica(5), textprops={"fontsize": 8}, wedgeprops={"ec": "white"}); ax[0].set_title("(a) ângulo e área")
    ax[1].scatter(range(5), [0] * 5, s=val * 9, color=AZUL); [ax[1].text(i, -.75, n, ha="center", fontsize=8) for i, n in enumerate(nom)]; ax[1].set_xlim(-.7, 4.7); ax[1].set_ylim(-2, 2); limpa(ax[1], "(b) área", False)
    ax[2].bar(nom, val, color=AZUL); ax[2].set_title("(c) comprimento"); o = np.argsort(val); ax[3].plot(val[o], range(5), "o", color=AZUL, ms=5); ax[3].set_yticks(range(5), [nom[i] for i in o]); ax[3].grid(axis="y", lw=.4); ax[3].set(title="(d) posição, ordenada", xlim=(17, 24)); salva(fig, "cap5_mesmos")
    fig, ax = paineis(1, 3, 1.7); y = [8.4, 8.6]
    ax[0].bar(["A", "B"], y, color=AZUL, width=.6); ax[0].set(ylim=(8.35, 8.62), title="(a) base cortada"); ax[1].bar(["A", "B"], y, color=AZUL, width=.6); ax[1].set_title("(b) base em zero")
    ax[2].plot(y, [0, 1], "o", color=AZUL); ax[2].set(yticks=[0, 1], yticklabels=["A", "B"], ylim=(-.6, 1.6), xlim=(8.2, 8.8), title="(c) pontos: a base não importa"); [a.xaxis.set_major_formatter(virg) for a in ax[2:]]; [a.yaxis.set_major_formatter(virg) for a in ax[:2]]; print("fator de mentira", round(pe.fator_mentira(8.4, 8.6, .05, .25)))
    salva(fig, "cap5_base")
    # integrais e separáveis
    rng = np.random.default_rng(2); P = rng.random((26, 2)); g, h = rng.integers(0, 2, (2, 26)); fig, ax = paineis(1, 3, 1.6)
    ax[0].scatter(*P.T, s=35, c=np.where(g, LAR, AZUL)); limpa(ax[0], "(a) posição e matiz", False); ax[1].scatter(*P.T, s=np.where(h, 60, 10), c=np.where(g, LAR, AZUL)); limpa(ax[1], "(b) tamanho e matiz", False)
    for (x, y), i, j in zip(P, g, h): ax[2].add_patch(matplotlib.patches.Ellipse((x, y), .11 if i else .04, .15 if j else .055, fc=AZUL))
    ax[2].set_xlim(-.08, 1.08); ax[2].set_ylim(-.1, 1.1); limpa(ax[2], "(c) largura e altura", False); salva(fig, "cap5_integrais")


def cap6():
    x = AUT["km_l"]; fig, ax = paineis(1, 4, 1.6)
    for a, k in zip(ax, (5, 13, 60)):
        a.hist(x, k, color=AZUL); a.set(title=f"{k} classes", xlabel="km/L")
    g = np.linspace(2, 22, 300)
    for h, c, l in [(.25, "#bbbbbb", .8), (di.silverman(x), AZUL, 1.4), (3, LAR, 1)]: ax[3].plot(g, di.kde(x, g, h), color=c, lw=l, label=f"$h$ = {h:.2g}".replace(".", ","))
    ax[3].set(title="densidade", xlabel="km/L", ylim=(0, .17)); ax[3].legend(fontsize=6.5, handlelength=1, loc="upper right"); salva(fig, "cap6_hist")
    rng = np.random.default_rng(0); n = 200; A = [rng.normal(0, 1, n), np.r_[rng.normal(-1, .3, n//2), rng.normal(1, .3, n//2)], rng.uniform(-1.4, 1.4, n)]
    A = [(a - np.median(a)) / np.subtract(*np.quantile(a, [.75, .25])) for a in A]; fig, ax = paineis(1, 3, 1.75, sharey=True); g = np.linspace(-2.5, 2.5, 300)
    for i, a in enumerate(A):
        b = di.caixa(a); ax[0].add_patch(Rectangle((i - .25, b["q1"]), .5, b["q3"] - b["q1"], fc=CLARO, ec=AZUL)); ax[0].plot([i - .25, i + .25], [b["mediana"]] * 2, color=AZUL, lw=1.5)
        ax[0].plot([i, i], [b["q3"], b["bigodes"][1]], color=AZUL, lw=.8); ax[0].plot([i, i], [b["q1"], b["bigodes"][0]], color=AZUL, lw=.8); ax[0].plot([i] * len(b["fora"]), b["fora"], ".", color=AZUL, ms=3)
        f = di.kde(a, g, .12); ax[1].fill_betweenx(g, i - f * .55, i + f * .55, color=AZUL, alpha=.6, lw=0); ax[2].scatter(i + rng.uniform(-.25, .25, n), a, s=2, color=AZUL, lw=0)
    for a, t in zip(ax, ("(a) caixas", "(b) violinos", "(c) pontos")): a.set(title=t, xticks=range(3), xticklabels=["normal", "dois grupos", "uniforme"], xlim=(-.6, 2.6))
    salva(fig, "cap6_caixas")
    m = dados.carrega("maquinas"); u, v = m["rotacao"], m["torque"]; fig, ax = paineis(1, 4, 1.7, sharex=True, sharey=True); ax[0].scatter(u, v, s=8, color=AZUL); ax[1].scatter(u, v, s=1, color=AZUL, alpha=.12, lw=0)
    U = np.column_stack([(u - 1000) / 60, v / 3.2]); C, n = di.hexagonos(*U.T, .55); hx = np.array([[np.sin(t), np.cos(t)] for t in np.arange(6) * np.pi / 3]) * .55
    ax[2].add_collection(PolyCollection([(c + hx) * [60, 3.2] + [1000, 0] for c in C], array=np.log10(n), cmap=SEQ, lw=0)); f = m["falha"] == 1; ax[3].scatter(u[~f], v[~f], s=1, color="#c8c8c8", lw=0, rasterized=True); ax[3].scatter(u[f], v[f], s=3, color=VERM, lw=0)
    ax[0].set_rasterized(True); ax[1].set_rasterized(True)
    for a, t in zip(ax, ("(a) pontos opacos", "(b) transparência", "(c) hexágonos", "(d) falhas à frente")): a.set(title=t, xticks=[1500, 2500], xlabel="rotação (rpm)"); a.xaxis.set_major_formatter(mil)
    ax[0].set_ylabel("torque (N m)"); salva(fig, "cap6_denso")
    p, y = AUT["peso"], AUT["km_l"]; g = np.linspace(p.min(), p.max(), 80); fig, ax = paineis(1, 2, 2.0)
    ax[0].scatter(p, y, s=4, color="#b8b8b8", lw=0)
    for a, c in [(.1, LAR), (.5, AZUL)]: ax[0].plot(g, di.loess(p, y, g, a), color=c, label=rf"$\alpha$ = {a}".replace(".", ","))
    b = np.polyfit(p, y, 1); ax[0].plot(g, np.polyval(b, g), "--", color=CINZA, lw=.9, label="reta"); ax[0].legend(); ax[0].set(xlabel="peso (kg)", ylabel="km/L", title="(a) dados e ajustes"); r = y - np.polyval(b, p)
    ax[1].scatter(p, r, s=4, color="#b8b8b8", lw=0); ax[1].axhline(0, color=CINZA, lw=.8, ls="--"); ax[1].plot(g, di.loess(p, r, g), color=AZUL); ax[1].set(xlabel="peso (kg)", title="(b) resíduos da reta"); [a.xaxis.set_major_formatter(mil) for a in ax]; salva(fig, "cap6_loess")
    c = 1 / y; print("R2 km/L~peso", np.corrcoef(p, y)[0, 1]**2, " L/100km~peso", np.corrcoef(p, c)[0, 1]**2)


DEN = dados.carrega("dengue")
ANO, SEM = (DEN["semana"] // 100).astype(int), (DEN["semana"] % 100).astype(int)
T7 = ANO + (SEM - 1) / 52.18


def cap7():
    y = DEN["casos"]; fig, ax = paineis(2, 1, 2.5, sharex=True); ax[0].plot(T7, y, color=AZUL, lw=.9); ax[0].set(title="(a) escala linear", ylabel="casos"); ax[0].yaxis.set_major_formatter(mil)
    ax[1].plot(T7, y + 1, color="#9dbbdb", lw=.7); ax[1].plot(T7, np.exp(se.media_movel(np.log1p(y), 9)), color=AZUL, lw=1.3); ax[1].set(yscale="log", title="(b) escala logarítmica, com média móvel de 9 semanas", ylabel="casos + 1", xticks=range(2015, 2027)); ax[1].yaxis.set_major_formatter(mil); salva(fig, "cap7_dengue")
    t, s, r = se.decompoe(np.log1p(y), 52); fig, ax = paineis(4, 1, 3.4, sharex=True)
    for a, v, n in zip(ax, (np.log1p(y), t, s, r), ("série", "tendência", "sazonal", "resto")): a.plot(T7, v, color=AZUL, lw=.8); a.set_ylabel(n)
    ax[3].set_xticks(range(2015, 2027)); salva(fig, "cap7_decomp"); print("var. do resto/total", (r.var() / np.log1p(y).var()).round(2), "sazonal", (s.var() / np.log1p(y).var()).round(2), "tend", (t.var() / np.log1p(y).var()).round(2))
    M = np.full((11, 52), np.nan); m = SEM <= 52; M[ANO[m] - 2015, SEM[m] - 1] = np.log10(y[m] + 1); fig, ax = paineis(1, 2, 2.1, width_ratios=(1.35, 1)); im = ax[0].imshow(M, cmap=SEQ, aspect="auto", extent=(.5, 52.5, 2025.5, 2014.5))
    ax[0].set(title="(a) semana por ano", xlabel="semana epidemiológica", yticks=range(2015, 2026, 2)); cb = fig.colorbar(im, ax=ax[0], ticks=[0, 1, 2, 3]); cb.ax.set_yticklabels(["0", "10", "100", "1.000"])
    for a in range(2015, 2026):
        q = ANO == a; d = a in (2024, 2025); ax[1].plot(SEM[q], y[q] + 1, color={2024: LAR, 2025: AZUL}.get(a, "#c4c4c4"), lw=1.3 if d else .7, zorder=3 if d else 1)
    ax[1].text(27, 1500, "2024", color=LAR, fontsize=8); ax[1].text(1, 1100, "2025", color=AZUL, fontsize=8); ax[1].set(yscale="log", title="(b) anos sobrepostos", xlabel="semana epidemiológica"); ax[1].yaxis.set_major_formatter(mil); salva(fig, "cap7_calor")
    n = 280; fig = plt.figure(figsize=(LARG, 2.0)); z = np.log1p(y)[:n]; x = np.arange(n); r45 = se.proporcao_45(x, z); print("proporção 45:", round(r45, 3), "na série toda", round(se.proporcao_45(np.arange(len(y)), np.log1p(y)), 3))
    a = fig.add_axes([0, .1, .2, .8]); a.plot(x, z, color=AZUL, lw=.7); a.set(xticks=[], yticks=[], title="(a) altura 1,2"); b = fig.add_axes([.26, .1, .74, .74 * LARG / 2.0 * r45]); b.plot(x, z, color=AZUL, lw=.8); b.set(xticks=[], yticks=[], title=f"(b) altura {r45:.2f}".replace(".", ",") + ", inclinação mediana de 45°"); salva(fig, "cap7_proporcao")
    rng = np.random.default_rng(3); n = 20000; x = np.arange(n); v = np.cumsum(rng.normal(0, .3, n)); v = v - np.linspace(0, v[-1], n) + rng.normal(0, .5, n); v[7431] += 32; fig, ax = paineis(1, 4, 1.6, sharey=True); ax[0].plot(x, v, color=AZUL, lw=.4); i = np.arange(0, n, n // 200); ax[1].plot(x[i], v[i], color=AZUL, lw=.7); k = se.lttb(x, v, 200); ax[2].plot(x[k], v[k], color=AZUL, lw=.7); q = se.minmax_por_pixel(v, 100); ax[3].fill_between(np.linspace(0, n, 100), q[:, 0], q[:, 1], color=AZUL, lw=.4)
    for a, t in zip(ax, ("(a) 20.000 pontos", "(b) 1 em cada 100", "(c) LTTB, 200", "(d) mín. e máx., 200")): a.set(title=t, xticks=[])
    ax[0].set_rasterized(True); salva(fig, "cap7_reducao")
    fig, ax = plt.subplots(11, 1, figsize=(LARG, 2.5), sharex=True, gridspec_kw={"hspace": .12}); H = se.horizonte(np.log1p(y), 4); cores = co.sequencial(6)[::-1][1:5]
    for a in range(11):
        q = ANO == 2015 + a
        for k in range(4): ax[a].fill_between(SEM[q], 0, H[k][q], color=cores[k], lw=0)
        ax[a].set(ylim=(0, 1), yticks=[], xlim=(1, 52)); ax[a].text(.3, .45, str(2015 + a), ha="right", va="center", fontsize=8); [ax[a].spines[s].set_visible(False) for s in ("left", "bottom")]; ax[a].tick_params(axis="x", length=0)
    ax[-1].set_xlabel("semana epidemiológica"); salva(fig, "cap7_horizonte")


def cap8():
    fig, ax = paineis(1, 2, 2.5)
    for a, f, t in [(ax[0], geo.mercator, "(a) Mercator"), (ax[1], geo.albers, "(b) Albers")]:
        mapa(a, CLARO, t, proj=f, borda=AZUL)
        for la, lo in [(3, -61), (-12, -56), (-30, -53.5)]:
            u = np.linspace(0, 2 * np.pi, 60); a.add_patch(plt.Polygon(np.column_stack(f(lo + 2.5 * np.cos(u) / np.cos(np.radians(la)), la + 2.5 * np.sin(u))), fc=LAR, alpha=.7))
    salva(fig, "cap8_projecoes"); print("Mercator: fator de área em 30S:", round(1 / np.cos(np.radians(30))**2, 2), " em 60:", 4)
    v = np.array([DENS[s] for s in UFS]); fig, ax = paineis(1, 3, 2.2); P = co.sequencial(6)[::-1][:5]
    for a, m, t in zip(ax, ("iguais", "quantis", "naturais"), ("(a) intervalos iguais", "(b) quantis", "(c) classes naturais")):
        l = geo.classes(v, 5, m); mapa(a, lambda s: P[min(np.searchsorted(l, DENS[s] - 1e-9), 4)], t)
        l0 = np.r_[v.min(), l]
        for k in range(5): a.plot(-.37, -.13 - .055 * k, "s", color=P[k], ms=5); a.text(-.32, -.13 - .055 * k, f"{l0[k]:.0f} a {l0[k+1]:.0f}", fontsize=6.5, va="center")
    salva(fig, "cap8_classes")
    # contagem e taxa: municípios com mais de 1 milhão
    fig, ax = paineis(1, 2, 2.3); n = {s: (MUN["uf"] == s).sum() for s in UFS}; tx_ = {s: 1e6 * n[s] / POP[s] for s in UFS}
    for a, d, t in [(ax[0], n, "(a) número de municípios"), (ax[1], tx_, "(b) municípios por milhão de habitantes")]:
        f = es.linear((0, max(d.values())), (0, 1)); mapa(a, lambda s: SEQ(float(f(d[s]))), t); fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, max(d.values())), SEQ), ax=a, shrink=.6, aspect=14)
    print("extremos taxa", sorted(tx_.items(), key=lambda t: t[1])[-2:], sorted(n.items(), key=lambda t: t[1])[-2:]); salva(fig, "cap8_taxa")
    c = np.array([np.column_stack(geo.albers(*max(EST[s], key=len).T)).mean(0) for s in UFS]); p = np.array([POP[s] for s in UFS]); r = es.sqrt_area(p.max(), .115)(p); X = geo.dorling(c, r); fig, ax = paineis(1, 2, 2.6); mapa(ax[0], lambda s: REG[REGIAO[s]], "(a) área geográfica")
    for i, s in enumerate(UFS):
        ax[1].add_patch(Circle(X[i], r[i], fc=REG[REGIAO[s]], ec="white", lw=.5))
        if r[i] > .02: ax[1].text(*X[i], s, ha="center", va="center", color="white", fontsize=6 if r[i] < .04 else 8)
    ax[1].autoscale(); limpa(ax[1], "(b) área proporcional à população"); salva(fig, "cap8_dorling")
    W = gr.adjacencia(27, vizinhos_uf()); z = np.log(v); m = geo.moran(z, W); rng = np.random.default_rng(0); q = np.array([geo.moran(rng.permutation(z), W) for _ in range(9999)]); print("Moran", round(m, 3), "p", (1 + (q >= m).sum()) / 1e4, "E", -1/26)
    # efeito dos pequenos denominadores
    o = MUN["pop"]; rng = np.random.default_rng(1); casos = rng.poisson(o * 2e-4); t = 1e5 * casos / o; fig, ax = paineis(1, 1, 1.9); ax.scatter(o, t, s=2, color=AZUL, alpha=.5, lw=0); g = np.geomspace(o.min(), o.max(), 200)
    for s in (-1, 1): ax.plot(g, 20 + s * 1.96 * 1e5 * np.sqrt(2e-4 / g), color=LAR, lw=1)
    ax.axhline(20, color=CINZA, lw=.7); ax.set(xscale="log", ylim=(-2, 160), xlabel="população do município", ylabel="taxa por 100 mil"); ax.xaxis.set_major_formatter(mil); ax.set_rasterized(False); salva(fig, "cap8_funil"); i = np.argsort(-t)[:20]; print("20 maiores taxas: população mediana", int(np.median(o[i])), "; sem casos entre menores", (casos == 0).mean().round(2))


def cap9():
    X = dados.imputa_knn(dados.matriz(AUT, COLS)); cor = [CORG[o] for o in AUT["origem"]]; k = [0, 1, 3, 4]; fig, ax = plt.subplots(4, 4, figsize=(LARG, 4.3), layout="constrained")
    for i, a in enumerate(k):
        for j, b in enumerate(k):
            q = ax[i, j]; q.set_xticks([]); q.set_yticks([])
            if i == j:
                g = np.linspace(X[:, a].min(), X[:, a].max(), 100)
                for o, c in CORG.items(): q.plot(g, di.kde(X[AUT["origem"] == o, a], g), color=c, lw=1)
                q.set_title(ROT[COLS[a]], fontsize=8, pad=2); q.set_ylim(0)
            else: q.scatter(X[:, b], X[:, a], s=1.6, c=cor, lw=0)
    salva(fig, "cap9_matriz"); fig, ax = paineis(2, 1, 3.7); rot = [ROT[c] for c in COLS]; paralelas(ax[0], X, rot, cor, .5, .35, [5, 3, 4, 0, 2, 1]); paralelas(ax[1], X, rot, cor, .5, .35, mu.ordem_eixos(X))
    ax[0].set_title("(a) ordem arbitrária", pad=15); ax[1].set_title("(b) vizinhos mais correlacionados", pad=15); salva(fig, "cap9_paralelas")
    c = lambda o: sum(mu.discordantes(X[:, a], X[:, b]) for a, b in zip(o, o[1:])); print("cruzamentos", c([5, 3, 4, 0, 2, 1]), c(mu.ordem_eixos(X)))
    fig, ax = paineis(1, 4, 1.6); x = np.linspace(.1, .9, 7)
    for l, (m, b, t) in enumerate([(-1, 1, "$a=-1$"), (1, 0, "$a=1$")]):
        y = m * x + b; ax[2*l].plot(x, y, "o-", color=AZUL, ms=3, lw=.7); ax[2*l].set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], title="reta, " + t, xlabel="$x_1$", ylabel="$x_2$"); q = ax[2*l+1]
        for u, v in zip(x, y): q.plot([0, 1], [u, v], color=AZUL, lw=.8)
        q.axvline(0, color="k", lw=.7); q.axvline(1, color="k", lw=.7); limpa(q, "eixos paralelos", False)
    salva(fig, "cap9_dual")
    V = dados.carrega("vinhos"); nc = [c for c in V if c != "cultivar"]; M = dados.matriz(V, nc); cu = V["cultivar"]; cc = [{"c1": AZUL, "c2": LAR, "c3": VERDE}[c] for c in cu]; N = dados.normaliza(M, "minmax"); fig, ax = paineis(1, 3, 2.2); P, A = mu.radviz(N[:, [0, 12, 5, 6, 9, 10]])
    ax[0].add_patch(Circle((0, 0), 1, fill=False, ec=CINZA, lw=.6)); ax[0].scatter(*P.T, s=5, c=cc, lw=0)
    for a, n in zip(A, ["álcool", "prolina", "fenóis", "flavonoides", "cor", "matiz"]): ax[0].text(*(1.17 * a), n, ha="center", va="center", fontsize=7)
    ax[0].set_xlim(-1.45, 1.45); ax[0].set_ylim(-1.25, 1.25); limpa(ax[0], "(a) RadViz"); s = np.linspace(-np.pi, np.pi, 200); F = mu.andrews(dados.normaliza(M)[:, [6, 9, 12, 0, 10, 5]], s); i = np.arange(0, 178, 3)
    ax[1].add_collection(LineCollection([np.column_stack([s, F[j]]) for j in i], colors=[cc[j] for j in i], lw=.5, alpha=.7)); ax[1].set(xlim=(-np.pi, np.pi), ylim=(-8, 8), title="(b) curvas de Andrews", xticks=[-np.pi, 0, np.pi], xticklabels=[r"$-\pi$", "0", r"$\pi$"])
    for k, j in enumerate([0, 10, 20, 30, 70, 80, 90, 100, 140, 150, 160, 170]): E = mu.estrela(N[j], .48) + [k % 4, -(k // 4)]; ax[2].add_patch(plt.Polygon(E, fc=cc[j], alpha=.6, ec=cc[j], lw=.6))
    ax[2].set_xlim(-.6, 3.6); ax[2].set_ylim(-2.6, .6); limpa(ax[2], "(c) estrelas"); salva(fig, "cap9_radviz")
    Z = dados.normaliza(M); rng = np.random.default_rng(0); l = rng.permutation(178); Z = Z[l]; D = pr.distancias(Z); C = np.corrcoef(Z.T); ol, oc = mu.ordem_espectral(np.exp(-D**2 / 20)), mu.ordem_espectral(1 + C); fig, ax = paineis(1, 3, 2.4, width_ratios=(1, 1, .09))
    for a, Q, n, t in [(ax[0], Z, nc, "(a) ordem dada"), (ax[1], Z[np.ix_(ol, oc)], [nc[j] for j in oc], "(b) linhas e colunas seriadas")]: im = a.imshow(Q, cmap=DIV, vmin=-2.5, vmax=2.5, aspect="auto", interpolation="nearest"); a.set_title(t); a.set_yticks([]); a.set_xticks(range(13), [n_.replace("_", " ") for n_ in n], rotation=90, fontsize=6.5)
    c3 = np.array([{"c1": 0, "c2": 1, "c3": 2}[c] for c in cu[l][ol]]); ax[2].remove(); fig.colorbar(im, ax=ax[1], shrink=.8, aspect=16); salva(fig, "cap9_seriacao"); print("anti-Robinson", mu.anti_robinson(D), mu.anti_robinson(D[np.ix_(ol, ol)]))


def cap10():
    V = dados.carrega("vinhos"); nc = [c for c in V if c != "cultivar"]; X = dados.normaliza(dados.matriz(V, nc)); D = pr.distancias(X); cc = [{"c1": AZUL, "c2": LAR, "c3": VERDE}[c] for c in V["cultivar"]]
    Y, W, v = pr.pca(X); S, h = pr.smacof(D, Y); T, _ = pr.tsne(X); fig, ax = paineis(1, 3, 2.1)
    B = Y / np.abs(Y).max(); ax[0].scatter(*B.T, s=6, c=cc, lw=0)
    for j in range(13):
        p = W[:, j] * 1.7
        if np.hypot(*W[:, j]) > .42: ax[0].annotate("", p, (0, 0), arrowprops={"arrowstyle": "-|>", "lw": .6, "color": "k", "mutation_scale": 6}); ax[0].text(*(p * 1.25), nc[j].replace("_", " "), fontsize=6, ha="center", va="center")
    limpa(ax[0], f"(a) PCA, {100 * v[:2].sum():.0f}% da variância"); ax[1].scatter(*S.T, s=6, c=cc, lw=0); limpa(ax[1], "(b) SMACOF"); ax[2].scatter(*T.T, s=6, c=cc, lw=0); limpa(ax[2], "(c) t-SNE"); salva(fig, "cap10_vinhos")
    fig, ax = paineis(1, 3, 1.9, sharex=True); i, j = np.triu_indices(178, 1)
    for a, P, t in zip(ax, (Y, S, T), ("(a) PCA", "(b) SMACOF", "(c) t-SNE")): d = pr.distancias(P)[i, j]; a.scatter(D[i, j], d, s=.6, color=AZUL, alpha=.15, lw=0, rasterized=True); a.set(title=t, xlabel="distância original")
    m = max(ax[0].get_ylim()[1], 12); [a.plot([0, 13], [0, 13], color=LAR, lw=.8) for a in ax[:2]]; ax[0].set_ylabel("distância na projeção"); salva(fig, "cap10_shepard")
    G = dados.carrega("digitos"); X = dados.matriz(G, [f"p{k}" for k in range(64)])[:900]; q = G["digito"][:900].astype(int); D = pr.distancias(X); pal = co.categorica(10); R = {"(a) PCA": pr.pca(X)[0], "(b) Isomap": pr.isomap(X, 8), "(c) t-SNE": pr.tsne(X)[0]}; fig, ax = paineis(1, 3, 2.2)
    for a, (t, P) in zip(ax, R.items()):
        a.scatter(*P.T, s=3, c=pal[q], lw=0)
        for k in range(10): c = np.median(P[q == k], 0); a.text(*c, str(k), fontsize=9, weight="bold", ha="center", va="center", bbox={"fc": "white", "ec": "none", "alpha": .65, "pad": .6})
        limpa(a, t); print(t, "estresse", round(pr.estresse(D, P), 3), "pres", round(pr.preservacao(D, P), 3), "conf", round(pr.confiabilidade(D, P), 3), "cont", round(pr.continuidade(D, P), 3))
    salva(fig, "cap10_digitos")
    fig, ax = paineis(1, 3, 2.2)
    for a, k in zip(ax, (5, 15, 50)):
        P = pr.umap(X, k); a.scatter(*P.T, s=3, c=pal[q], lw=0)
        for g in range(10): u = np.median(P[q == g], 0); a.text(*u, str(g), fontsize=9, weight="bold", ha="center", va="center", bbox={"fc": "white", "ec": "none", "alpha": .65, "pad": .6})
        limpa(a, f"({'abc'[(5, 15, 50).index(k)]}) {k} vizinhos")
    salva(fig, "cap10_umap"); rng = np.random.default_rng(0); fig, ax = paineis(1, 4, 1.7); U = rng.normal(size=(200, 20)); A = np.vstack([rng.normal(0, 1, (80, 10)), rng.normal(0, .15, (80, 10)) + 3, rng.normal(0, 1, (80, 10)) + 12]); cA = [AZUL] * 80 + [LAR] * 80 + [VERDE] * 80
    ax[0].scatter(*pr.tsne(U, 5)[0].T, s=4, color=CINZA, lw=0); limpa(ax[0], "(a) ruído, perpl. 5"); ax[1].scatter(*pr.tsne(U, 50)[0].T, s=4, color=CINZA, lw=0); limpa(ax[1], "(b) ruído, perpl. 50"); ax[2].scatter(*pr.pca(A)[0].T, s=4, c=cA, lw=0); limpa(ax[2], "(c) três grupos, PCA"); ax[3].scatter(*pr.tsne(A, 30)[0].T, s=4, c=cA, lw=0); limpa(ax[3], "(d) os mesmos, t-SNE"); salva(fig, "cap10_artefatos")
    W, no, Gd = pr.som(X, (10, 14)); fig, ax = paineis(1, 2, 2.4); I = np.zeros((10 * 9, 14 * 9))
    for w, (a, b) in zip(W, Gd.astype(int)): I[9*a:9*a+8, 9*b:9*b+8] = w.reshape(8, 8)
    ax[0].imshow(I, cmap="gray_r"); limpa(ax[0], "(a) protótipos do mapa 10 × 14"); U = np.zeros((10, 14)); dd = pr.distancias(W); viz = pr.distancias(Gd) <= 1.01; U = ((dd * viz).sum(1) / (viz.sum(1) - 1)).reshape(10, 14); ax[1].imshow(U, cmap=ListedColormap(co.sequencial()))
    for k, (a, b) in enumerate(Gd): 
        if (no == k).any(): ax[1].text(b, a, np.bincount(q[no == k]).argmax(), ha="center", va="center", fontsize=7, color="white" if U.ravel()[k] < np.median(U) else "k")
    limpa(ax[1], "(b) distância entre vizinhos e classe mais comum"); salva(fig, "cap10_som")


def cap11():
    rng = np.random.default_rng(5)
    def g(n): return ar.No("", rng.integers(1, 30)) if n == 0 or rng.random() < .22 else ar.No("", filhos=[g(n - 1) for _ in range(rng.integers(2, 4))])
    a = g(5); fig, ax = paineis(1, 2, 2.0); L = [(n, k) for n, k in a.percorre()]; niv = {}
    for n, k in L: niv.setdefault(k, []).append(n)
    larg = max(map(len, niv.values()))
    for k, v in niv.items():
        for i, n in enumerate(v): n.ing = (i + .5) * larg / len(v)
    ar.reingold_tilford(a)
    for q, f, t in [(ax[0], lambda n: n.ing, "(a) nós igualmente espaçados por nível"), (ax[1], lambda n: n.x, "(b) Reingold e Tilford")]:
        for n, k in L:
            for c in n.filhos: q.plot([f(n), f(c)], [-k, -k - 1], color="#a5a5a5", lw=.7, zorder=1)
        q.scatter([f(n) for n, _ in L], [-k for _, k in L], s=11, color=AZUL, zorder=2); limpa(q, t, False)
    salva(fig, "cap11_nos"); print("árvore com", len(L), "nós")
    m = MUN["regiao"] == "Sul"; sul = ar.de_caminhos(list(zip(zip(MUN["uf"][m], MUN["nome"][m]), MUN["pop"][m])), "Sul"); cor = {"PR": AZUL, "SC": LAR, "RS": VERDE}; fig, ax = paineis(1, 3, 2.05)
    for q, f, t in [(ax[0], ar.fatias, "(a) fatias alternadas"), (ax[1], ar.quadrificado, "(b) quadrificado")]:
        S = f(sul, 0, 0, 100, 100); r = ar.razoes(S); print(t, "mediana", np.median(r).round(1), "max", r.max().round(1)); c = None
        for n, k, x, y, w, h in S:
            if k == 1: c = cor[n.nome]; q.text(x + w/2, -7, n.nome, ha="center", color=c, fontsize=8) if f is ar.fatias else None
            if k == 2: q.add_patch(Rectangle((x, y), w, h, fc=c, ec="white", lw=.15))
        q.set_xlim(0, 100); q.set_ylim(-12, 100); limpa(q, t)
    c = None
    for n, k, a0, a1 in ar.aneis(sul):
        if k == 1: c = cor[n.nome]; u = np.radians((a0 + a1) / 2); ax[2].text(.52 * np.cos(u), .52 * np.sin(u), n.nome, color="white", ha="center", va="center", fontsize=8, zorder=3)
        if k: ax[2].add_patch(Wedge((0, 0), .7 if k == 1 else 1.05, a0, a1, width=.34, fc=c, ec="white", lw=.7 if k == 1 else .08, alpha=1 if k == 1 else .75))
    ax[2].text(0, 0, "Sul", ha="center", va="center"); ax[2].set_xlim(-1.08, 1.08); ax[2].set_ylim(-1.18, 1.08); limpa(ax[2], "(c) anéis"); salva(fig, "cap11_espaco")
    X, cols = tabela_uf(); from scipy.cluster.hierarchy import linkage, dendrogram; Z = linkage(dados.normaliza(X), "average"); fig, ax = paineis(1, 1, 1.75); dendrogram(Z, labels=UFS, ax=ax, color_threshold=0, above_threshold_color=AZUL, leaf_font_size=7); ax.set_ylabel("distância média"); [t.set_color(REG[REGIAO[t.get_text()]]) for t in ax.get_xticklabels()]; salva(fig, "cap11_dendro")


def casmurro():
    src = (pathlib.Path(__file__).parents[1] / "exemplos/ex12.py").read_text(); d = {}; exec(src[src.index("nomes = "):src.index("C, rot")], d)
    C, rot = tx.coocorrencia(tx.romance(8), d["nomes"]); A = (C >= 2).astype(float); return C, A, rot, [(i, j) for i in range(len(A)) for j in range(i) if A[i, j]]


def cap12():
    C, A, rot, E = casmurro(); g = gr.comunidades(C); cor = [[AZUL, LAR, VERDE, ROXO][k] for k in g]; lw = [.3 + .55 * np.sqrt(C[i, j]) / 2 for i, j in E]; rng = np.random.default_rng(1); R = rng.random((len(A), 2)); fig, ax = paineis(1, 3, 3.0)
    for a, Y, t in [(ax[0], R, "(a) ao acaso"), (ax[1], gr.forcas(A), "(b) forças"), (ax[2], gr.por_estresse(A), "(c) estresse")]:
        nos(a, Y, E, cor, None, 26, larg=lw); [a.annotate(r, Y[i], (0, 5), textcoords="offset points", ha="center", fontsize=6.5) for i, r in enumerate(rot)]; a.margins(.14); limpa(a, f"{t}: {gr.cruzamentos(Y, E)} cruzamentos", False)
    salva(fig, "cap12_desenhos"); o = mu.ordem_espectral(C); o2 = np.argsort(-A.sum(1)); fig, ax = paineis(1, 3, 2.35)
    for a, p, t in [(ax[0], np.argsort(rot), "(a) alfabética"), (ax[1], o2, "(b) por grau"), (ax[2], o, "(c) espectral")]: a.imshow(np.log1p(C[np.ix_(p, p)]), cmap=SEQ); a.set_xticks(range(13), [rot[i] for i in p], rotation=90, fontsize=6.5); a.set_yticks(range(13), [rot[i] for i in p], fontsize=6.5); a.set_title(t); a.tick_params(length=0)
    salva(fig, "cap12_matrizes")
    c = [["leitura", "sensor", "manual"], ["limpeza", "junção", "auditoria"], ["modelo", "tabela", "regras"], ["painel", "alerta", "relatório"]]; S = [("leitura", "junção"), ("sensor", "limpeza"), ("manual", "auditoria"), ("manual", "limpeza"), ("leitura", "auditoria"), ("limpeza", "tabela"), ("junção", "tabela"), ("junção", "regras"), ("auditoria", "modelo"), ("limpeza", "regras"), ("modelo", "relatório"), ("tabela", "painel"), ("regras", "alerta"), ("tabela", "alerta"), ("modelo", "painel")]
    B, n = gr.baricentro(c, S); fig, ax = paineis(1, 2, 2.2)
    for a, cc, t in [(ax[0], c, f"(a) ordem dada: {gr.cruza_camadas(c, S)} cruzamentos"), (ax[1], B, f"(b) baricentro: {n} cruzamentos")]: caixas(a, {u: (1.7 * i, -k, 1.25, .42, u) for k, l in enumerate(cc) for i, u in enumerate(l)}, S); a.set_xlim(-.7, 4.1); a.set_ylim(-3.3, .3); a.set_title(t)
    salva(fig, "cap12_camadas"); V = {}; imp = importacoes(); mods = sorted({m for e in imp for m in e}); fig, ax = paineis(1, 2, 2.7)
    ang = {}; fam = {"dados": 0, "cores": 1, "escalas": 1, "percepcao": 1, "distribuicoes": 2, "series": 2, "geo": 2, "multivariada": 2, "projecao": 2, "arvores": 3, "grafos": 3, "texto": 3, "midia": 3, "interacao": 4, "mineracao": 4, "avaliacao": 4}; folhas = sorted(mods, key=lambda f: (0, f) if f.startswith("cap") else (1, fam[f], f)); caps = sorted([f for f in folhas if f.startswith("cap")], key=lambda f: int(f[3:])); libs = [f for f in folhas if not f.startswith("cap")]
    for i, f in enumerate(caps): ang[f] = np.radians(100 + 160 * i / (len(caps) - 1))
    k0 = -78
    for i, f in enumerate(libs): ang[f] = np.radians(-78 + 156 * i / (len(libs) - 1) + (fam[f] - 2) * 2)
    P = {f: np.array([np.cos(a), np.sin(a)]) for f, a in ang.items()}
    grupo = lambda f: .55 * np.array([-1, 0]) if f.startswith("cap") else .6 * np.mean([P[l] for l in libs if fam[l] == fam[f]], 0)
    for a, b, t in [(ax[0], 0, "(a) retas"), (ax[1], .88, "(b) feixes")]:
        for u, v in imp:
            q = gr.feixe([P[u], grupo(u), [0, 0], grupo(v), P[v]], b); a.plot(*q.T, color=AZUL, lw=.6, alpha=.5)
        for f in P: d = np.degrees(ang[f]) % 360; esq = 90 < d < 270; a.text(*(1.05 * P[f]), f.replace("cap", "cap. "), rotation=d - 180 if esq else d, rotation_mode="anchor", ha="right" if esq else "left", va="center", fontsize=6)
        a.set_xlim(-1.5, 1.6); a.set_ylim(-1.45, 1.45); limpa(a, t)
    salva(fig, "cap12_feixes"); print("ligações figura-módulo", len(imp))


def importacoes():
    """Que módulos do pacote cada função de figura usa: o grafo do próprio livro."""
    import re
    nome = {"dados": "dados", "pe": "percepcao", "co": "cores", "es": "escalas", "di": "distribuicoes", "se": "series", "geo": "geo", "mu": "multivariada", "pr": "projecao", "ar": "arvores", "gr": "grafos", "tx": "texto", "md": "midia", "it": "interacao", "mi": "mineracao", "av": "avaliacao"}
    return sorted({(k, nome[m]) for k, f in globals().items() if re.fullmatch(r"cap\d+", k) for m in re.findall(r"\b(\w+)\.[a-z]", inspect.getsource(f)) if m in nome})


def cap13():
    docs = [tx.palavras(tx.romance(k), tx.VAZIAS) for k in tx.ROMANCES]; N, v = tx.matriz_termos(docs); W = tx.tfidf(N); fig, ax = paineis(1, 2, 2.0); desenha_nuvem(ax[0], v, N[7], 32, 20); ax[0].set_title("(a) por frequência"); desenha_nuvem(ax[1], v, W[7], 26, 20); ax[1].set_title("(b) por tf-idf"); salva(fig, "cap13_nuvens")
    F = [tx.impressao(tx.romance(k), 1000) for k in tx.ROMANCES]; m = max(map(len, F)); M = np.full((10, m), np.nan)
    for i, f in enumerate(F): M[i, :len(f)] = f
    fig, ax = paineis(1, 1, 2.1); im = ax.imshow(M, cmap=SEQ, aspect="auto", vmin=8, vmax=26); ax.set_yticks(range(10), [f"{n} ({a})" for n, a in tx.ROMANCES.values()]); ax.set_xlabel("blocos de 1.000 palavras"); fig.colorbar(im, label="palavras por frase", aspect=14); salva(fig, "cap13_impressao"); print("frase média", {tx.ROMANCES[k][0]: round(float(f.mean()), 1) for k, f in zip(tx.ROMANCES, F)})
    ps = tx.palavras(tx.romance(8)); alvo = ["capitu", "escobar", "mãe", "dias", "sancha", "ezequiel"]; b = np.array_split(ps, 60); V = np.array([[list(q).count(a) for q in b] for a in alvo], float); V = np.array([se.media_movel(x, 5) for x in V]); L = tx.fluxo(V); fig, ax = paineis(1, 1, 1.9); cc = [AZUL, LAR, VERDE, OURO, ROXO, VERM]
    for i, a in enumerate(alvo):
        ax.fill_between(range(60), L[i], L[i+1], color=cc[i], lw=.4, ec="white"); j = V[i, 3:57].argmax() + 3; ax.text(j, (L[i, j] + L[i+1, j]) / 2, {"dias": "José Dias", "mãe": "mãe"}.get(a, a.capitalize()), ha="center", va="center", color="white", fontsize=8)
    ax.set(yticks=[], xticks=[0, 15, 30, 45, 59], xticklabels=["início", "1/4", "metade", "3/4", "fim"], xlim=(0, 59)); ax.spines["left"].set_visible(False); salva(fig, "cap13_fluxo")
    bl, d = [], []
    for k in tx.ROMANCES:
        q = docs[k-1]; n = len(q) // 800
        for i in range(n): bl.append(q[800*i:800*(i+1)]); d.append(k)
    d = np.array(d); N, v = tx.matriz_termos(bl, 5); N2 = N.copy(); U = tx.tfidf(N2); U /= np.linalg.norm(U, axis=1, keepdims=True); com = np.array([sum((N[d == k][:, j].sum() > 0) for k in range(1, 11)) for j in range(len(v))]); Q = tx.tfidf(N[:, com >= 8]); Q /= np.linalg.norm(Q, axis=1, keepdims=True); fig, ax = paineis(1, 2, 2.8); pal = co.categorica(10)
    for a, x, t in [(ax[0], U, "(a) todas as palavras"), (ax[1], Q, "(b) só palavras de 8 ou mais romances")]:
        Y = pr.tsne(x, 20)[0]; D = pr.distancias(x); np.fill_diagonal(D, 9); print(t, x.shape, "vizinho mais próximo do mesmo romance:", (d[D.argmin(1)] == d).mean().round(3)); a.scatter(*Y.T, s=7, c=pal[d - 1], lw=0)
        for k in range(1, 11): a.text(*np.median(Y[d == k], 0), tx.ROMANCES[k][0], fontsize=6.5, ha="center", va="center", bbox={"fc": "white", "ec": "none", "alpha": .7, "pad": .4})
        limpa(a, t)
    salva(fig, "cap13_mapa"); arqs = sorted((pathlib.Path(__file__).parents[1] / "visinfo").glob("*.py")); arqs = [a for a in arqs if a.stem != "__init__"]; fig, ax = paineis(1, 1, 2.6)
    for i, a in enumerate(arqs):
        doc = False
        for j, l in enumerate(a.read_text().splitlines()):
            s = l.strip(); ab = s.count('"""'); c = CINZA if s.startswith("#") or ab or doc else LAR if s.startswith(("for ", "while ")) else VERM if s.startswith(("if ", "elif ", "else")) else VERDE if s.startswith(("def ", "class ")) else "#8fb0d6"; doc ^= ab == 1
            if s: ind = len(l) - len(l.lstrip()); ax.plot([i + ind / 150, i + min(len(l), 120) / 150], [-j, -j], color=c, lw=.55, solid_capstyle="butt")
        ax.text(i + .4, 6, a.stem, ha="center", va="bottom", fontsize=6, rotation=35, rotation_mode="anchor") if 0 else ax.text(i + .02, 5, a.stem, ha="left", va="bottom", fontsize=6, rotation=30)
    for i, (t, c) in enumerate([("definição", VERDE), ("laço", LAR), ("condição", VERM), ("comentário", CINZA), ("outras", "#8fb0d6")]): ax.text(7.2 + 1.5 * i, -205, t, color=c, fontsize=7)
    ax.axis("off"); salva(fig, "cap13_software")
    fig, ax = plt.subplots(1, 2, figsize=(LARG, 1.95), layout="constrained")
    t, f, S = md.espectrograma(md.som_de_teste(), 8000); k = f < 2600
    I = ax[0].pcolormesh(t, f[k] / 1000, S[k], cmap=ListedColormap(co.sequencial()), vmin=-70, vmax=0, shading="nearest", rasterized=True)
    fig.colorbar(I, ax=ax[0], label="dB"); ax[0].set(title="(a) som de um motor simulado", xlabel="tempo (s)", ylabel="frequência (kHz)")
    Q = md.video_de_teste(); d, c = md.cortes(Q); a = ax[1]; a.plot(np.arange(1, len(Q)), d, color=AZUL, lw=.9); a.axhline(.3, color=LAR, lw=.7, ls="--")
    a.set(title="(b) vídeo simulado: cenas e cortes", xlabel="quadro", ylabel="mudança", xlim=(0, len(Q)), ylim=(0, 1.95), yticks=[0, .5, 1])
    b = [0, *c, len(Q)]
    for u, v in zip(b, b[1:]): m = (u + v) / 2; e = a.inset_axes([m - 11, 1.2, 22, .65], transform=a.transData); e.imshow(Q[(u + v) // 2]); e.set(xticks=[], yticks=[])
    salva(fig, "cap13_midia")


def cap14():
    fig, ax = paineis(1, 2, 2.0); x = np.linspace(0, 1, 300)
    for d, c in [(1, "#9dbbdb"), (3, AZUL), (6, LAR)]: ax[0].plot(x, it.olho_de_peixe(x, .4, d), color=c, label=f"$d$ = {d}")
    ax[0].plot([0, 1], [0, 1], color=CINZA, lw=.6, ls="--"); ax[0].legend(); ax[0].set(title="(a) função de distorção, foco em 0,4", xlabel="posição original", ylabel="posição na tela"); A = np.linspace(0, 1, 17); t = np.linspace(0, 1, 100)
    for a in A: ax[1].plot(it.olho_de_peixe(np.full(100, a), .4), it.olho_de_peixe(t, .6), color=AZUL, lw=.6); ax[1].plot(it.olho_de_peixe(t, .4), it.olho_de_peixe(np.full(100, a), .6), color=AZUL, lw=.6)
    limpa(ax[1], "(b) grade com foco em (0,4; 0,6)"); salva(fig, "cap14_peixe")
    m = dados.carrega("maquinas"); f = it.Filtro({c: m[c] for c in ("rotacao", "torque", "desgaste")}, 30); base = {c: f.histograma(c) for c in f.x}; f.filtra("desgaste", (200, 260)); fig, ax = paineis(1, 3, 1.6)
    for a, c, r in zip(ax, f.x, ("rotação (rpm)", "torque (N m)", "desgaste (min)")):
        l = f.lim[c]; a.bar(l[:-1], base[c], np.diff(l), align="edge", color="#d5d5d5"); a.bar(l[:-1], f.histograma(c) * (1 if c == "desgaste" else 4), np.diff(l), align="edge", color=AZUL, alpha=.75) if c != "desgaste" else a.axvspan(200, l[-1], color=LAR, alpha=.3, lw=0); a.set(xlabel=r, yticks=[]); a.xaxis.set_major_formatter(mil)
    ax[0].set_title("contagens dos filtrados × 4", fontsize=8); salva(fig, "cap14_filtro"); print("filtrados", f.histograma("torque").sum())


def cap15():
    fig, ax = paineis(alt=1.75)
    c = {"d": (1.2, 1.2, 1.7, .7, "dados"), "v": (4.9, 2, 2.1, .7, "visualização"), "m": (4.9, .4, 2.1, .7, "modelo"), "k": (8.6, 1.2, 1.9, .7, "conhecimento")}
    caixas(ax, c, [("d", "v"), ("d", "m"), ("v", "k"), ("m", "k")], tam=9)
    for x, a, b in ((4.5, .77, 1.63), (5.3, 1.63, .77)): ax.add_patch(FancyArrowPatch((x, a), (x, b), arrowstyle="-|>", mutation_scale=7, lw=.7, color=LAR))
    ax.text(4.38, 1.2, "mostra os erros", ha="right", va="center", fontsize=7.5, color=LAR); ax.text(5.42, 1.2, "sugere atributos", ha="left", va="center", fontsize=7.5, color=LAR)
    ax.add_patch(FancyArrowPatch((8.6, .83), (1.2, .83), arrowstyle="-|>", mutation_scale=7, lw=.7, color=LAR, connectionstyle="arc3,rad=-.3")); ax.text(8.6, -.5, "novas perguntas e novos dados", ha="right", fontsize=7.5, color=LAR)
    ax.set_xlim(0, 9.8); ax.set_ylim(-.65, 2.45); ax.axis("off"); salva(fig, "cap15_ciclo")
    m = dados.carrega("maquinas"); y = m["falha"].astype(int); pot = m["torque"] * m["rotacao"] * 2 * np.pi / 60; fig, ax = paineis(1, 3, 2.1); q = (y == 1) & (np.arange(len(y)) % 2 == 0); q0 = np.arange(len(y)) % 2 == 0   # só a metade de treino
    P = [(m["rotacao"], pot, "rotação (rpm)", "potência (W)"), (m["desgaste"], m["torque"], "desgaste (min)", "torque (N m)"), (m["rotacao"], m["temp_proc"] - m["temp_ar"], "rotação (rpm)", "diferença de temperatura (K)")]
    for a, (u, v, p, r) in zip(ax, P): a.scatter(u[q0], v[q0], s=.8, color="#c4c4c4", lw=0, rasterized=True); a.scatter(u[q], v[q], s=3, color=VERM, lw=0); a.set(xlabel=p, ylabel=r); a.xaxis.set_major_formatter(mil); a.yaxis.set_major_formatter(mil)
    ax[0].axhline(3500, color=AZUL, lw=.7); ax[0].axhline(9000, color=AZUL, lw=.7); u = np.linspace(130, 255, 50); ax[1].plot(u, 11000 / u, color=AZUL, lw=.7); ax[2].plot([1160, 1380, 1380], [8.6, 8.6, 7.5], color=AZUL, lw=.7); [a.set_title(t) for a, t in zip(ax, ("(a)", "(b)", "(c)"))]; salva(fig, "cap15_regras")
    B = dados.matriz(m, ["temp_ar", "temp_proc", "rotacao", "torque", "desgaste"]); F = np.column_stack([pot < 3500, pot > 9000, m["desgaste"] * m["torque"] > 11000, (m["temp_proc"] - m["temp_ar"] < 8.6) & (m["rotacao"] < 1380)]); tr = np.arange(len(y)) % 2 == 0; fig, ax = paineis(1, 3, 2.0)
    Z = (B - B[tr].mean(0)) / B[tr].std(0)
    for X, c, t in [(Z, CINZA, "medidas"), (np.column_stack([Z, F]), AZUL, "com 4 regras")]:
        w = mi.logistica(X[tr], y[tr]); p = 1 / (1 + np.exp(-np.column_stack([X, np.ones(len(X))]) @ w))[~tr]; z = y[~tr]; a, b, s = mi.curva_roc(z, p); ax[0].plot(a, b, color=c, label=f"{t}: {s:.3f}".replace(".", ",")); _, pc, rv = mi.curva_pr(z, p); ax[1].plot(rv, pc, color=c); print(t, "AUC", round(s, 3), "precisão média", round(float(np.sum(np.diff(np.r_[0, rv]) * pc)), 3))
        if c == AZUL:
            k = np.digitize(p, np.linspace(0, 1, 11)[1:-1]); r = [(p[k == j].mean(), z[k == j].mean(), (k == j).sum()) for j in range(10) if (k == j).sum() > 3]; ax[2].plot([0, 1], [0, 1], color=CINZA, lw=.6, ls="--"); ax[2].scatter([v[0] for v in r], [v[1] for v in r], s=[6 + 8 * np.log10(v[2]) for v in r], color=AZUL)
    ax[0].legend(loc="lower right", fontsize=7); ax[0].set(title="(a) ROC", xlabel="falsos positivos", ylabel="verdadeiros positivos"); ax[1].set(title="(b) precisão e revocação", xlabel="revocação", ylabel="precisão", ylim=(0, 1.03)); ax[1].axhline(.034, color=LAR, lw=.7); ax[2].set(title="(c) calibração", xlabel="probabilidade prevista", ylabel="fração observada"); salva(fig, "cap15_curvas")
    V = dados.carrega("vinhos"); nc = [c for c in V if c != "cultivar"]; X = dados.normaliza(dados.matriz(V, nc)); D = pr.distancias(X); fig, ax = paineis(1, 3, 2.0); pc = pr.pca(X)[0]; med = []
    for k in range(2, 8): r, _, sq = mi.kmeans(X, k); med.append((k, mi.silhueta(D, r).mean(), sq))
    print("silhueta média por k", [(k, round(float(s), 3)) for k, s, _ in med]); ax[0].plot([a[0] for a in med], [a[1] for a in med], "o-", color=AZUL, ms=3); ax[0].set(title="(a) silhueta média", xlabel="$k$", ylim=(0, .32)); r, _, _ = mi.kmeans(X, 3); s = mi.silhueta(D, r); y0 = 0
    for g, c in enumerate((AZUL, LAR, VERDE)): v = np.sort(s[r == g]); ax[1].barh(np.arange(y0, y0 + len(v)), v, 1, color=c); y0 += len(v) + 5
    ax[1].set(title="(b) silhueta por vinho", yticks=[]); ax[2].scatter(*pc.T, s=6, c=[(AZUL, LAR, VERDE)[g] for g in r], lw=0); w = s < .05; ax[2].scatter(*pc[w].T, s=22, fc="none", ec="k", lw=.6); limpa(ax[2], "(c) grupos e casos duvidosos"); salva(fig, "cap15_silhueta"); T = np.array([[((r == g) & (V["cultivar"] == c)).sum() for g in range(3)] for c in ("c1", "c2", "c3")]); print("grupos x cultivar", T.tolist())


def cap16():
    fig, ax = paineis(alt=2.2)
    for i, (t, a, v) in enumerate([("domínio", "problema errado", "observar e entrevistar; adoção"), ("abstração", "dados ou tarefas errados", "uso em campo com dados reais"), ("codificação e interação", "desenho que não funciona", "justificar; experimento controlado"), ("algoritmo", "lento ou incorreto", "complexidade; medir tempo e memória")]):
        ax.add_patch(FancyBboxPatch((.25 * i, .2 * i), 4.3 - .5 * i, 3 - .62 * i, boxstyle="round,pad=0,rounding_size=.08", fc=[CLARO, "#c5d8ee", "#a9c5e5", "#8bb0d9"][i], ec=AZUL, lw=.7)); y = 2.8 - .42 * i; ax.text(2.15, y, t, ha="center", va="center"); ax.text(4.5, y, a, fontsize=8, va="center", color=VERM); ax.text(6.9, y, v, fontsize=8, va="center")
    ax.text(4.5, 3.2, "ameaça", fontsize=8, color=VERM, weight="bold"); ax.text(6.9, 3.2, "como validar", fontsize=8, weight="bold"); ax.set_xlim(0, 10); ax.set_ylim(-.05, 3.35); ax.axis("off"); salva(fig, "cap16_niveis")
    a = np.array([12.1, 9.8, 15.2, 11.0, 13.7, 10.4, 18.9, 12.5, 9.9, 14.1, 11.6, 13.0]); b = np.array([10.9, 9.1, 12.8, 11.4, 11.2, 9.6, 14.0, 11.9, 9.3, 12.2, 11.8, 11.1]); fig, ax = paineis(1, 3, 1.9)
    ax[0].bar([0, 1], [a.mean(), b.mean()], yerr=[a.std(ddof=1), b.std(ddof=1)], color=[CINZA, AZUL], width=.6, error_kw={"lw": .8}); ax[0].set(xticks=[0, 1], xticklabels=["A", "B"], title="(a) médias e desvios", ylabel="tempo (s)")
    for u, v in zip(a, b): ax[1].plot([0, 1], [u, v], "o-", color=AZUL if v < u else LAR, ms=3, lw=.8)
    ax[1].set(xticks=[0, 1], xticklabels=["A", "B"], title="(b) cada participante", xlim=(-.2, 1.2)); e = av.bootstrap(np.log(b / a)); e = np.exp(e); ax[2].plot([e[1], e[2]], [0, 0], color=AZUL, lw=1.5); ax[2].plot(e[0], 0, "o", color=AZUL); ax[2].plot(b / a, np.full(12, -.4) + np.linspace(-.06, .06, 12), "o", color="#9dbbdb", ms=3); ax[2].axvline(1, color=CINZA, lw=.7); ax[2].set(yticks=[], ylim=(-.8, .5), title="(c) razão B/A, IC de 95%"); salva(fig, "cap16_ic")


FUNCOES = {k: f for k, f in list(globals().items()) if k.startswith("cap") and inspect.isfunction(f)}
if __name__ == "__main__":
    SAIDA.mkdir(exist_ok=True)
    for k in sys.argv[1:] or sorted(FUNCOES, key=lambda s: int(s[3:])):
        print("---", k); FUNCOES[k]()
