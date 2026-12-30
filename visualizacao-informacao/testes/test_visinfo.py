import os
import pathlib
import re
import subprocess
import sys
import numpy as np
import pytest
from visinfo import (dados, percepcao as pe, cores as co, escalas as es, distribuicoes as di, series as se, geo,
                     multivariada as mu, projecao as pr, arvores as ar, grafos as gr, texto as tx,
                     interacao as it, mineracao as mi, avaliacao as av, midia as md)

EX = sorted((pathlib.Path(__file__).parents[1] / "exemplos").glob("ex*.py"))
RNG = lambda s=0: np.random.default_rng(s)


@pytest.mark.parametrize("arq", EX, ids=lambda a: a.stem)
def test_exemplos(arq):
    """Cada exemplo do livro imprime exatamente o que dizem os seus comentários."""
    r = subprocess.run([sys.executable, arq.name], cwd=arq.parent, text=True, capture_output=True,
                       env={**os.environ, "PYTHONPATH": "..", "PYTHONIOENCODING": "utf8"}, encoding="utf8")
    assert r.returncode == 0, r.stderr
    linhas = arq.read_text(encoding="utf8").splitlines()
    com = [l.split("# ", 1)[1] for l in linhas if l.startswith("# ") or (l.lstrip().startswith(("print(", "round(")) and "# " in l)]
    assert com == [l.strip() for l in r.stdout.splitlines()]


def test_dados():
    X = np.array([[1., 10], [2, np.nan], [3, 30], [2, 20]])
    Y = dados.imputa_knn(X, 1)
    assert Y[1, 1] == 20 and np.isnan(X[1, 1])
    for modo in ("z", "minmax", "robusta"):
        Z = dados.normaliza(Y, modo); assert np.allclose(dados.normaliza(3 * Y - 7, modo), Z)
    L = dados.largo_para_longo({"id": np.array([1, 2]), "a": np.array([3., 4]), "b": np.array([5., 6])}, ["id"], ["a", "b"])
    assert L["valor"].tolist() == [3, 5, 4, 6] and L["id"].tolist() == [1, 1, 2, 2]


def test_cores():
    c = RNG().random((200, 3))
    assert np.allclose(co.lab_rgb(co.rgb_lab(c)), c, atol=1e-6)
    assert np.allclose(co.rgb_lab([1., 1, 1]), [100, 0, 0], atol=1e-3)
    assert np.allclose(co.rgb_lab([1., 0, 0]), [53.24, 80.09, 67.20], atol=.02)
    cinza = np.repeat(np.linspace(.1, .9, 5)[:, None], 3, 1)
    for t in co.DALTONISMO:
        assert np.allclose(co.simula(cinza, t), cinza, atol=1e-3)
    L = co.rgb_lab(co.sequencial(50))[:, 0]
    assert (np.diff(L) > 0).all()


def test_escalas():
    for a, b in RNG().uniform(-100, 100, (200, 2)):
        a, b = sorted((a, b)); m = es.marcas(a, b)
        assert m[0] <= a + 1e-6 and m[-1] >= b - 1e-6 and 2 <= len(m) <= 11
        assert np.allclose(np.diff(m), m[1] - m[0])
    s = es.simlog((-10, 10), (0, 1)); assert np.isclose(s(0), .5)


def test_distribuicoes():
    x = RNG().normal(size=500); g = np.linspace(-6, 6, 2001)
    assert abs(np.trapezoid(di.kde(x, g), g) - 1) < 1e-6
    assert np.allclose(di.loess(g[::50], 2 * g[::50] + 1, [0, 1]), [1, 3])
    C, n = di.hexagonos(x, x[::-1], .3); assert n.sum() == 500
    d = pr.distancias(C) + 9 * np.eye(len(C)); assert np.isclose(d.min(), .3 * 3**.5)


def test_series():
    y = RNG().random(1000); x = np.arange(1000.)
    assert np.allclose(se.media_movel(y, 5)[2:-2], np.convolve(y, np.ones(5) / 5, "valid"))
    t, s, r = se.decompoe(y, 52); assert np.allclose(t + s + r, y) and np.allclose(s[:52], s[52:104])
    k = se.lttb(x, y, 50); assert len(k) == 50 and (np.diff(k) > 0).all() and k[0] == 0 and k[-1] == 999
    assert np.allclose(se.horizonte(y, 4).sum(0) * y.max() / 4, y)


def test_geo():
    q = np.array([[-50, -10], [-49, -10], [-49, -9], [-50, -9.]])
    borda = np.vstack([np.linspace(q[i], q[(i + 1) % 4], 50, endpoint=False) for i in range(4)])
    exata = 6371**2 * np.radians(1) * (np.sin(np.radians(-9)) - np.sin(np.radians(-10)))
    assert abs(geo.area_km2(borda) / exata - 1) < 1e-4
    x = np.array([1, 2, 3, 10, 11, 12, 50, 51.])
    assert geo.classes(x, 3, "naturais").tolist() == [3, 12, 51]
    # contra a força bruta
    from itertools import combinations
    x = np.sort(RNG(3).random(12))
    sq = lambda c: sum(((p - p.mean())**2).sum() for p in np.split(x, c))
    m = min(sq(c) for c in combinations(range(1, 12), 3))
    assert np.isclose(1 - m / ((x - x.mean())**2).sum(), geo.variancia_explicada(x, geo.classes(x, 4, "naturais")))
    X = geo.dorling(RNG().random((20, 2)), np.full(20, .1)); d = pr.distancias(X) + np.eye(20)
    assert d.min() > .19


def test_multivariada():
    from scipy.stats import kendalltau
    a, b = RNG().random((2, 40)); c = mu.discordantes(a, b)
    assert np.isclose(1 - 4 * c / (40 * 39), kendalltau(a, b)[0])
    p = RNG(1).permutation(20); D = np.abs(p[:, None] - p).astype(float)
    o = mu.ordem_espectral(20 - D); assert mu.anti_robinson(D[np.ix_(o, o)]) == 0 < mu.anti_robinson(D)


def test_projecao():
    X = RNG().random((60, 2)) @ RNG(1).random((2, 5)); D = pr.distancias(X)
    for Y in (pr.pca(X)[0], pr.mds_classico(D)[0]):
        assert np.allclose(pr.distancias(Y), D, atol=1e-6) and pr.estresse(D, Y) < 1e-6
        assert pr.preservacao(D, Y) > .99 and pr.confiabilidade(D, Y) > .999
    X = RNG().random((60, 5)); D = pr.distancias(X)
    Y, h = pr.smacof(D, RNG().random((60, 2))); assert (np.diff(h) <= 1e-9).all()
    P = pr.afinidades(D, 10); H = -(P * np.log(np.maximum(P, 1e-300))).sum(1); assert np.allclose(np.exp(H), 10, rtol=1e-4)
    c = np.arange(0, 60, 4); Z = pr.lsp(X, c, X[c, :2]); assert Z.shape == (60, 2) and np.isfinite(Z).all()


def _no(rng, n):
    return ar.No("f", rng.integers(1, 50)) if n == 0 or rng.random() < .2 else \
        ar.No("n", filhos=[_no(rng, n - 1) for _ in range(rng.integers(1, 5))])


@pytest.mark.parametrize("s", range(15))
def test_arvores(s):
    a = _no(RNG(s), 5)
    if not a.filhos:
        return
    ar.reingold_tilford(a); niveis = {}
    for n, k in a.percorre():
        niveis.setdefault(k, []).append(n.x)
        if n.filhos:
            assert np.isclose(n.x, (n.filhos[0].x + n.filhos[-1].x) / 2)
    assert all((np.diff(v) >= 1 - 1e-9).all() for v in niveis.values())
    for f in (ar.fatias, ar.quadrificado):
        r = [t for t in f(a, 0, 0, 16, 10) if not t[0].filhos]
        assert np.isclose(sum(w * h for *_, w, h in r), 160)
        assert all(np.isclose(w * h / 160, n.valor / a.valor) for n, _, _, _, w, h in r)
        for i, (_, _, x, y, w, h) in enumerate(r):
            for _, _, X, Y, W, H in r[i+1:]:
                assert min(x + w, X + W) - max(x, X) < 1e-9 or min(y + h, Y + H) - max(y, Y) < 1e-9
    assert np.isclose(sum(b - c for n, _, c, b in ar.aneis(a) if not n.filhos), 360)


def test_grafos():
    E = [(0, 1), (1, 2), (2, 3), (3, 4)]; A = gr.adjacencia(5, E)
    assert gr.saltos(A)[0].tolist() == [0, 1, 2, 3, 4] and gr.intermediacao(A).tolist() == [0, 3, 4, 3, 0]
    Y = gr.por_estresse(A); assert abs(np.linalg.norm(Y[0] - Y[4]) - 4) < .05
    assert gr.cruzamentos(np.array([[0, 0], [1, 1], [0, 1], [1, 0.]]), [(0, 1), (2, 3)]) == 1
    B = np.kron(np.eye(2), np.ones((4, 4))) - np.eye(8); B[0, 4] = B[4, 0] = 1
    assert gr.comunidades(B).tolist() == [0] * 4 + [1] * 4
    assert gr.baricentro([[0, 1, 2], [3, 4, 5]], [(0, 5), (1, 4), (2, 3)])[1] == 0
    P = RNG().random((5, 2)); c = gr.feixe(P); assert np.allclose(c[0], P[0]) and np.allclose(c[-1], P[-1])


def test_texto():
    N, v = tx.matriz_termos([["a", "b", "a"], ["b"]]); assert v == ["a", "b"] and N.tolist() == [[2, 1], [0, 1]]
    assert tx.tfidf(N)[1].tolist() == [0, 0]
    c = [(1, .3)] * 20; P = tx.nuvem(c)
    for i in range(20):
        for j in range(i):
            assert abs(P[i, 0] - P[j, 0]) >= 1 - 1e-9 or abs(P[i, 1] - P[j, 1]) >= .3 - 1e-9
    V = RNG().random((4, 30)); F = tx.fluxo(V); assert np.allclose(np.diff(F, axis=0), V) and np.allclose(F[0], -F[-1])


def test_interacao():
    x = np.linspace(0, 1, 200); y = it.olho_de_peixe(x, .3); assert (np.diff(y) > 0).all() and y[0] == 0 and np.isclose(y[-1], 1)
    c = {k: RNG(i).random(500) for i, k in enumerate("abc")}; f = it.Filtro(c, 8)
    for col, iv in [("a", (.2, .6)), ("b", (.1, .9)), ("a", (.4, .5)), ("b", None)]:
        f.filtra(col, iv)
    m = (c["a"] >= .4) & (c["a"] <= .5)
    assert f.histograma("c").sum() == m.sum() and f.histograma("a").sum() == 500


def test_mineracao():
    X = np.vstack([RNG(k).normal(10 * k, 1, (30, 2)) for k in range(3)])
    r, C, sq = mi.kmeans(X, 3); assert len({tuple(r[30*k:30*k+30]) for k in range(3)}) == 3
    assert mi.silhueta(pr.distancias(X), r).min() > .5
    y = np.array([1, 1, 0, 0]); assert mi.curva_roc(y, np.array([4, 3, 2, 1.]))[2] == 1


def test_avaliacao():
    for n in (2, 4, 6, 8):
        Q = av.quadrado_latino(n); pares = {(a, b) for l in Q for a, b in zip(l, l[1:])}
        assert len(pares) == n * (n - 1) and all(len(set(c)) == n for c in Q.T)
    with pytest.raises(ValueError):
        av.quadrado_latino(5)
    assert av.permutacao(np.arange(10.) + 5, np.arange(10.)) < .01


def test_percepcao():
    I = np.array([1., 3, 9]); assert np.allclose(pe.ajusta_stevens(I, pe.stevens(I, .7, 2)), [2, .7])
    assert pe.fator_mentira(1, 2, 10, 20) == 1


def test_umap():
    rng = RNG(); X = np.concatenate([rng.normal(8 * c, 1, (40, 5)) for c in range(3)])
    D = pr.distancias(X); W = pr.vizinhanca_difusa(D, 10)
    assert np.allclose(W, W.T) and W.max() <= 1 and np.allclose(W.max(1), 1)      # o vizinho mais próximo tem peso 1
    Y = pr.umap(X, 10); g = np.repeat(np.arange(3), 40); E = pr.distancias(Y); np.fill_diagonal(E, np.inf)
    assert (g[E.argmin(1)] == g).all() and pr.confiabilidade(D, Y) > .85


def test_midia():
    I = np.zeros((4, 4, 3)); I[:2] = 1; h = md.histograma_cor(I)
    assert h[0] == .5 and h[-1] == .5 and h.sum() == 1
    t = np.arange(8000) / 8000; _, f, S = md.espectrograma(np.sin(2 * np.pi * 1000 * t), 8000)
    assert (f[S.argmax(0)] == 1000).all() and S.max() == pytest.approx(0, abs=1e-6)
    assert md.cortes(md.video_de_teste((10, 12, 14)))[1].tolist() == [10, 22]


def test_arco_iris():
    p = co.passos(co.arco_iris()); assert 11 < p.max() / p.min() < 11.4
    q = co.passos(co.sequencial()); assert q.max() / q.min() < 1.5
