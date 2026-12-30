"""Topologia de campos escalares: árvores de junção e de contorno e persistência."""
import numpy as np


def vizinhos_grade(n):
    """Arestas (m, 2) da grade n (2D ou 3D) com cada célula dividida em simplexos (triangulação K1)."""
    i = np.arange(np.prod(n)).reshape(n)
    ar = []
    for d in np.ndindex(*[2] * len(n)):
        if any(d):
            a = i[tuple(slice(None, m - e) for m, e in zip(n, d))]
            b = i[tuple(slice(e, None) for e in d)]
            ar.append(np.column_stack([a.ravel(), b.ravel()]))
    return np.concatenate(ar)


def lista(ar, n):
    """Arestas em formato compacto: os vizinhos de i são viz[ini[i]:ini[i+1]]."""
    a = np.vstack([ar, ar[:, ::-1]])
    a = a[np.argsort(a[:, 0], kind="stable")]
    return np.r_[0, np.cumsum(np.bincount(a[:, 0], minlength=n))].tolist(), a[:, 1].tolist()


def juncao(f, ini, viz):
    """Varre f do maior ao menor valor, com union-find. Devolve a árvore aumentada (pai de cada
    vértice, ou -1) e os pares (máximo, sela) em que duas componentes de superníveis se unem."""
    n = len(f)
    ordem = np.lexsort((np.arange(n), f))[::-1].tolist()           # empates pelo índice
    pos = [0] * n
    for k, i in enumerate(ordem):
        pos[i] = k
    uf, fim, topo = list(range(n)), list(range(n)), list(range(n))
    pai, pares = [-1] * n, []
    def raiz(i):
        while uf[i] != i:
            uf[i] = uf[uf[i]]; i = uf[i]
        return i
    for k, i in enumerate(ordem):
        for j in viz[ini[i]:ini[i+1]]:
            if pos[j] > k:
                continue
            a, b = raiz(i), raiz(j)
            if a == b:
                continue
            pai[fim[b]] = i                                        # a componente b termina em i
            if topo[a] != i:                                       # i já pertencia a outra: é sela
                novo, velho = (topo[a], topo[b]) if pos[topo[a]] > pos[topo[b]] else (topo[b], topo[a])
                pares.append((novo, i)); topo[b] = velho           # morre o máximo mais baixo
            uf[a] = b; fim[b] = i
    pares.append((ordem[0], ordem[-1]))
    return pai, pares


def persistencia(f, ar):
    """Pares (extremo, sela, persistência) dos máximos de f, em ordem decrescente."""
    f = np.asarray(f, float).ravel()
    _, p = juncao(f, *lista(ar, len(f)))
    return sorted(((a, b, float(f[a] - f[b])) for a, b in p), key=lambda q: -q[2])


def arvore_contorno(f, ar):
    """Árvore de contorno (Carr, Snoeyink e Axen): arcos (nó de cima, nó de baixo)."""
    f = np.asarray(f, float).ravel(); n = len(f)
    ini, viz = lista(ar, n)
    J = juncao(f, ini, viz)[0]                                     # une superníveis; pais abaixo
    S = juncao(-f[::-1], *lista(n - 1 - ar, n))[0]                 # une subníveis, com empates coerentes
    S = [n - 1 - p if p >= 0 else -1 for p in S[::-1]]
    fJ, fS = [set() for _ in f], [set() for _ in f]
    for i in range(n):
        if J[i] >= 0: fJ[J[i]].add(i)
        if S[i] >= 0: fS[S[i]].add(i)
    fila = [i for i in range(n) if len(fJ[i]) + len(fS[i]) == 1]
    arcos = []
    def tira(i, P, F):                                             # retira i e liga seus filhos ao pai
        p = P[i]
        if p >= 0:
            F[p].discard(i)
        for c in F[i]:
            P[c] = p
            if p >= 0: F[p].add(c)
        F[i] = set(); P[i] = -1
    while len(arcos) < n - 1:
        i = fila.pop()
        if len(fJ[i]) + len(fS[i]) != 1:
            continue
        cima = not fJ[i]                                           # folha superior: máximo
        p = J[i] if cima else S[i]
        arcos.append((i, p) if cima else (p, i))
        tira(i, J, fJ); tira(i, S, fS)
        if len(fJ[p]) + len(fS[p]) == 1:
            fila.append(p)
    return reduz(arcos, n)


def reduz(arcos, n):
    """Elimina os nós regulares (um arco acima e um abaixo)."""
    cima, baixo = [[] for _ in range(n)], [[] for _ in range(n)]
    for a, b in arcos:
        baixo[a].append(b); cima[b].append(a)
    critico = [len(cima[i]) != 1 or len(baixo[i]) != 1 for i in range(n)]
    saida = []
    for a in range(n):
        if critico[a]:
            for b in baixo[a]:
                while not critico[b]:
                    b = baixo[b][0]
                saida.append((a, b))
    return saida


def simplifica(f, ar, eps):
    """Rebaixa os máximos de persistência menor que eps até a sela em que morrem."""
    g = np.asarray(f, float).ravel().copy()
    ini, viz = lista(ar, len(g))
    pares = juncao(g, ini, viz)[1]
    for m, s in sorted(pares, key=lambda q: g[q[0]] - g[q[1]]):
        if g[m] - g[s] >= eps:
            continue
        pilha, nivel = [m], g[s]
        while pilha:                                               # achata a componente acima da sela
            i = pilha.pop()
            if g[i] > nivel:
                g[i] = nivel; pilha += viz[ini[i]:ini[i+1]]
    return g.reshape(np.shape(f))
