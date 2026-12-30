import os
import pathlib
import re
import subprocess
import sys
import numpy as np
import pytest
from visci import Furacao, Grade, grava_vtk
from visci import (arvore as ar, campos, contorno as ct, cor, grades, grandes as gr, imagem as im,
                   iso, linhas as li, tensores as tn, textura as tx, topologia as tp, volume as vo)

EX = sorted((pathlib.Path(__file__).parents[1] / "exemplos").glob("ex*.py"))


@pytest.mark.parametrize("arq", EX, ids=lambda a: a.stem)
def test_exemplos(arq, tmp_path):
    """Cada exemplo do livro roda e imprime os números dos seus comentários."""
    for m in ("vtk", "pyvista"):                                   # opcionais
        if f"import {m}" in arq.read_text(encoding="utf8"):
            pytest.importorskip(m)
    raiz = pathlib.Path(__file__).parents[1]
    r = subprocess.run([sys.executable, str(arq)], cwd=tmp_path, text=True, capture_output=True,
                       env={**os.environ, "PYTHONPATH": str(raiz), "PYTHONIOENCODING": "utf8"}, encoding="utf8")
    assert r.returncode == 0, r.stderr
    num = lambda t: re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", t)
    saida, faltam = num(r.stdout), []
    for linha in arq.read_text(encoding="utf8").splitlines():
        if linha.startswith("# "):
            faltam += num(linha)
        elif linha.lstrip().startswith("print(") and "   # " in linha:
            faltam += num(linha.split("   # ")[1])
    assert faltam == saida


# o que cada slide deve imprimir, como dizem as notas do professor
SLIDES = {2: "9868 3846", 3: "11.19", 4: "540 38 16", 5: "35432 (2, 0)", 6: "0.98168436", 7: "155.19", 8: "8.2e-07",
          9: "0.7273", 10: "1 -1 0", 11: "0.799", 12: "713 [1.18, 0.77, 0.54", 13: "0.2498", 14: "26.68", 15: "11176",
          16: "1.9936"}


@pytest.mark.parametrize("n", SLIDES)
def test_slides(n, tmp_path):
    """O programa de cada slide roda e dá o número das notas do professor."""
    if n == 15:
        pytest.importorskip("vtk")
    raiz = pathlib.Path(__file__).parents[1]
    arq = raiz / "slides" / f"cap{n:02d}.py"
    r = subprocess.run([sys.executable, str(arq)], cwd=tmp_path, text=True, capture_output=True,
                       env={**os.environ, "PYTHONPATH": str(raiz), "PYTHONIOENCODING": "utf8"}, encoding="utf8")
    assert r.returncode == 0, r.stderr
    assert SLIDES[n] in r.stdout


def test_furacao_sem_divergencia_e_em_equilibrio():
    F, e = Furacao(passa=(0, 0)), 1e-5
    x = np.random.default_rng(0).random((500, 3)) * [4, 4, 1.5] - [2, 2, 0]
    I = np.eye(3)
    div = sum((F.vento(x + e * I[k]) - F.vento(x - e * I[k]))[:, k] for k in range(3)) / (2 * e)
    assert abs(div).max() < 1e-4
    r = np.hypot(x[:, 0], x[:, 1]); er = np.column_stack([x[:, 0] / r, x[:, 1] / r, 0 * r])
    dp = 100 * (F.pressao(x + e * er) - F.pressao(x - e * er)) / (2 * e)
    giro = (F.vento(x) * np.column_stack([-er[:, 1], er[:, 0], 0 * r])).sum(1)
    assert np.allclose(dp, 1.15 * giro**2 / r, atol=1e-3)


def test_interpolacao():
    rng = np.random.default_rng(1)
    for d in (2, 3):
        c = rng.random(d); f = lambda x: x @ c + 2
        g = Grade.amostra(f, [0]*d, [1]*d, [5, 6, 7][:d])
        x = rng.random((50, d))
        assert np.allclose(g(x), f(x)) and np.allclose(g.gradiente().f, c)
        dentro = .25 + .5 * x
        assert np.allclose(grades.cubica(g, dentro), f(dentro))
    P = rng.random((40, 2))
    assert np.allclose(grades.rbf(P, P @ [1, 2.] + 3, x[:, :2]), x[:, :2] @ [1, 2.] + 3)
    assert np.allclose(grades.shepard(P, P[:, 0], P), P[:, 0])


def test_bilinear_e_baricentricas():
    rng = np.random.default_rng(2)
    Q = np.array([[0, 0], [1, 0], [1, 1], [0, 1.]])
    for _ in range(50):
        R = Q + .2 * rng.random((4, 2)); u, v = rng.random(2)
        x = np.array([(1-u)*(1-v), u*(1-v), u*v, (1-u)*v]) @ R
        assert np.allclose(grades.inverte_bilinear(R, x), [u, v])
    tri = rng.random((5, 4, 3)); l = rng.dirichlet(np.ones(4), 5)
    assert np.allclose(grades.baricentricas(tri, np.einsum("ij,ijk->ik", l, tri)), l)


def test_vtk(tmp_path):
    g = Grade((0, 0, 0), (1, 1, 1), np.arange(24.).reshape(2, 3, 4))
    grava_vtk(tmp_path / "a.vtk", g, f=g.f, v=np.ones((2, 3, 4, 3)))
    b = (tmp_path / "a.vtk").read_bytes()
    i = b.index(b"default\n") + 8
    d = np.frombuffer(b[i:i + 96], ">f4")
    assert d[1] == g.f[1, 0, 0] and d[2] == g.f[0, 1, 0]            # x varia mais depressa


@pytest.mark.parametrize("orto", [False, True])
def test_raio_e_projecao_coincidem(orto):
    cam = im.Camera((3, 2, 5), (0, 0, 0), abertura=0 if orto else 40, altura=4 if orto else None, tam=(31, 21))
    o, d = cam.raios()
    p, z = cam.projeta(o + 2.5 * d)
    c, l = np.meshgrid(np.arange(31) + .5, np.arange(21) + .5)
    assert np.allclose(p, np.stack([c, l], -1))


def test_rasteriza_perspectiva():
    P = np.array([[-1, -1, 0], [1, -1, -3], [0, 1, 1.]]); T = np.array([[0, 1, 2]])
    cam = im.Camera((0, 0, 6), (0, 0, 0), cima=(0, 1, 0), abertura=30, tam=(60, 60))
    q, b, z = im.rasteriza(cam, P, T)
    o, d = cam.raios(); m = q == 0
    x = (b[m][..., None] * P).sum(1)
    assert m.sum() > 100 and np.allclose(np.cross(x - o[m], d[m]), 0, atol=1e-9)
    assert np.allclose((cam.olho - x) @ cam.w, z[m])


def test_png(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    I = np.random.default_rng(0).integers(0, 256, (5, 7, 3)) / 255
    im.grava_png(tmp_path / "a.png", I)
    assert np.allclose(plt.imread(tmp_path / "a.png")[..., :3], I)


def test_lab():
    s = np.random.default_rng(0).random((100, 3))
    assert np.allclose(cor.de_lab(cor.lab(s)), s)
    assert np.allclose(cor.lab(np.ones(3)), [100, 0, 0], atol=1e-3)
    assert abs(cor.lab(np.array([1., 0, 0])) - [53.24, 80.09, 67.20]).max() < .05


def test_marching_squares():
    r = np.pad(np.random.default_rng(0).random((20, 20)), 1)
    g = Grade((0, 0), (1, 1), r)
    for d in (0, 1):
        assert all(np.allclose(l[0], l[-1]) for l in ct.encadeia(ct.marching_squares(g, .5, d)))
    c = Grade.amostra(lambda x: 1 - np.linalg.norm(x, axis=-1), (-1.3, -1.3), (1.31, 1.31), (80, 80))
    s = ct.marching_squares(c, 0)
    area = .5 * (s[:, 0, 0] * s[:, 1, 1] - s[:, 1, 0] * s[:, 0, 1]).sum()
    assert abs(area - np.pi) < 3e-3                                    # maiores à esquerda


def test_marching_cubes_fechado_em_ruido():
    for s in range(60):
        r = np.pad(np.random.default_rng(s).random((8, 8, 8)), 1)
        for d in (False, True):
            P, T = iso.marching_cubes(Grade((0,)*3, (1,)*3, r), .5, decide=d)
            assert iso.euler(T)[1] == 0 and iso.area_volume(P, T)[1] > 0


def test_tabela():
    assert sum(len(iso.triangulos_do_caso(c)[0]) for c in range(256)) == 820
    assert not any(iso.triangulos_do_caso(c)[1] for c in range(256))
    toro = lambda x: .4 - np.hypot(np.hypot(x[..., 0], x[..., 1]) - 1, x[..., 2])
    P, T = iso.marching_cubes(Grade.amostra(toro, [-1.6]*3, [1.61]*3, [30]*3), 0)
    assert iso.euler(T) == (0, 0)


def test_blocos():
    f = np.random.default_rng(0).random((9, 12, 7))
    g = Grade((0,)*3, (1,)*3, f); s = f > .8
    n = sum(s[a:a+8, b:b+11, c:c+6].astype(int) for a, b, c in iso.CANTO)
    assert set(map(tuple, iso.Blocos(g).ativas(.8))) == set(map(tuple, np.argwhere((n > 0) & (n < 8))))


def test_volume():
    rng = np.random.default_rng(0)
    c, a = rng.random((9, 3)), rng.random(9)
    C = np.zeros(3)
    for x, y in zip(c[::-1], a[::-1]):
        C = y * x + (1 - y) * C
    assert np.allclose(vo.compoe(c, a)[0], C)
    ft = vo.transferencia([(0, 1, 0, 0, 1), (1, 0, 1, 0, 3)])
    tab, v = vo.pre_integra(ft, .5, 16, 400)
    assert np.allclose(tab[0, -1, 3], 1 - np.exp(-1), atol=1e-3)           # extinção média 2
    g = Grade.amostra(lambda x: x[..., 0], [0]*3, [1]*3, [5]*3)
    cam = im.Camera((-4, .5, .5), (.5, .5, .5), abertura=0, altura=.5, tam=(3, 3))
    assert np.allclose(vo.projecao(cam, g, .01), .995, atol=1e-3)
    assert np.allclose(vo.projecao(cam, g, .01, "media"), .5, atol=1e-3)


def test_integradores():
    v = lambda x, t: np.stack([-x[..., 1], x[..., 0]], -1)
    for m, p in (("euler", 1), ("rk2", 2), ("rk4", 4)):
        e = [np.linalg.norm(li.integra(v, [1., 0], 1 / n, n, metodo=m)[-1] - [np.cos(1), np.sin(1)]) for n in (20, 40)]
        assert abs(np.log2(e[0] / e[1]) - p) < .1
    F = lambda x, t: np.stack([np.cos(t) + 0 * x[..., 0], x[..., 0]], -1)
    A, B = li.integra(F, [.1, .2], .02, 50), li.linha_emissao(F, np.array([.1, .2]), 1., .02, 50)
    assert np.allclose(A[-1], B[0])


def test_semeadura():
    v = Furacao().vento
    L = li.semeia(v, (-3, -3), (3, 3), .3)
    for i in range(len(L)):
        for j in range(i):
            d = np.linalg.norm(L[i][:, None] - L[j][None], axis=-1).min()
            assert d > .149


def test_tubo_e_superficie():
    a = np.linspace(0, 3, 60)
    P, T = li.tubo(np.column_stack([np.cos(a), np.sin(a), a / 3]), .1)
    assert np.allclose(abs(np.linalg.norm(P.reshape(60, 8, 3) - P.reshape(60, 8, 3).mean(1)[:, None], axis=-1)), .1)
    v = lambda x, t: np.stack([x[..., 0], 0 * x[..., 1] + 1, 0 * x[..., 2]], -1)
    P, T = li.superficie_corrente(v, np.column_stack([np.linspace(1, 2, 5), np.zeros(5), np.zeros(5)]), .05, 20, .3)
    assert iso.euler(T)[0] == 1
    assert abs(iso.area_volume(P, T)[0] - (np.e - 1)) < .01


def test_lic_preserva_constante():
    V = tx.direcoes(Furacao().vento, (-3, -3), (3, 3), (40, 40))
    assert np.allclose(tx.lic(V, np.full((40, 40), .3)), .3)


def test_criticos():
    for J, t in (([[1, 0], [0, 2]], "nó repulsor"), ([[-1, 0], [0, 2]], "sela"), ([[0, -1], [1, 0]], "centro"),
                 ([[-1, -2], [2, -1]], "foco atrator")):
        J = np.array(J, float)
        g = Grade.amostra(lambda x: (x - [.13, .21]) @ J.T, (-1, -1), (1, 1), (9, 8))
        c = tp.pontos_criticos(g)
        assert len(c) == 1 and np.allclose(c[0][0], [.13, .21]) and np.allclose(c[0][1], J) and c[0][2] == t
        a = np.linspace(0, 2 * np.pi, 100, endpoint=False)
        k = tp.indice(lambda x: (x - [.13, .21]) @ J.T, np.column_stack([np.cos(a), np.sin(a)]))
        assert k == np.sign(np.linalg.det(J))


def test_vortices():
    x = np.random.default_rng(0).random((20, 3, 3)); x -= np.trace(x, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3
    S = (x + x.swapaxes(1, 2)) / 2; O = x - S
    assert np.allclose(tp.criterio_q(x), -.5 * np.trace(S @ S + O @ O, axis1=1, axis2=2))
    G = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0.]])
    assert tp.criterio_q(G) == 1 and tp.lambda2(G) == -1 and np.allclose(tp.vorticidade(G), [0, 0, 2])


def test_ftle_sela():
    v = lambda x, t: x * [.5, -.5]
    assert np.allclose(tp.ftle(v, (-1, -1), (1, 1), (9, 9), 0, 4), .5)


def test_tensores():
    rng = np.random.default_rng(0); A = rng.random((6, 3, 3)); D = A @ A.swapaxes(1, 2)
    l, E = tn.autos(D)
    assert np.allclose(E @ (l[..., None] * E.swapaxes(1, 2)), D) and np.allclose(tn.westin(l).sum(-1), 1)
    for k in range(6):
        P, T = tn.glifo(D[k], (0, 0, 0), 1, gama=0)
        assert abs(iso.area_volume(P, T)[1] / (4 / 3 * np.pi * np.prod(l[k])) - 1) < .03
    g = Grade.amostra(lambda x: np.stack([x[..., 0], x[..., 1], x[..., 1], -x[..., 0]], -1).reshape(x.shape[:-1] + (2, 2)),
                      (-1, -1.1), (1.05, 1), (8, 8))
    (x, d), = tn.degenerados(g)
    assert np.allclose(x, 0) and d > 0


def componentes(f, c):
    """Número de componentes da isolinha na malha de triângulos, contado por força bruta."""
    P, T = ct.relevo(Grade((0, 0), (1, 1), f))
    s = ct.marching_triangles(P[:, :2], T, f.ravel(), c)
    uf = {}
    def r(a):
        uf.setdefault(a, a)
        while uf[a] != a:
            a = uf[a]
        return a
    for a, b in np.round(s, 9):
        uf[r(tuple(a))] = r(tuple(b))
    return sum(k == v for k, v in uf.items())


def test_arvore_de_contorno():
    from scipy.ndimage import gaussian_filter
    for s in range(8):
        f = gaussian_filter(np.random.default_rng(s).random((22, 25)), 1.5)
        E = ar.vizinhos_grade(f.shape)
        A = ar.arvore_contorno(f, E); g = f.ravel()
        nos = {i for a in A for i in a}
        assert len(nos) == len(A) + 1                                  # é uma árvore
        for c in np.quantile(f, [.1, .3, .5, .7, .9]) + 1e-9:
            assert componentes(f, c) == sum(g[a] > c >= g[b] for a, b in A)
        p = ar.persistencia(f, E); eps = p[3][2] - 1e-9
        h = ar.simplifica(f, E, eps)
        assert abs(h - f).max() < eps and sum(q[2] > 1e-12 for q in ar.persistencia(h, E)) == 4


def test_grandes():
    f = np.random.default_rng(0).random((8, 6, 4))
    b, i = gr.quantiza(f, 1e-3)
    assert abs(gr.recupera(b, i) - f).max() <= 1.0001e-3
    assert np.isclose(gr.piramide(np.ones((8, 8)) * 3)[-1], 3)
    I = [np.random.default_rng(k).random((16, 5, 4)) * .5 for k in range(8)]
    z = I[0]
    for q in I[1:]:
        z = gr.sobre(z, q)
    r, n = gr.troca_binaria(I)
    assert np.allclose(r, z) and n == 5 * (8 + 4 + 2)
    t = np.linspace(0, 1, 11); D = np.maximum(t - .5, 0)[:, None]
    q, e = gr.seleciona_quadros(D, 3)
    assert q == [0, 5, 10] and e < 1e-12


def test_dados_reais():
    from visci import reais
    a, b = reais.joelho(), reais.joelho(3)
    m = np.array(b.n) // 2
    assert np.allclose(a.pontos()[tuple(3 * m + 1)], b.pontos()[tuple(m)])          # o bloco fica no lugar
    assert b.f[tuple(m)] == pytest.approx(a.f[tuple(slice(3 * i, 3 * i + 3) for i in m)].mean(), abs=.01)
    d = reais.para_km([[-46.25, -29.25], [-46.25, -28.25]])                       # um grau de latitude: 111 km
    assert np.allclose(d, [[0, 0], [0, 1.112]])
    X, p = reais.rota()                                                            # vai do mar para a costa
    assert X[0, 0] > 5 and X[-1, 0] < -2 and p.min() > 1000
    assert "Copernicus" in (reais.PASTA / "LEIAME.md").read_text(encoding="utf8")
