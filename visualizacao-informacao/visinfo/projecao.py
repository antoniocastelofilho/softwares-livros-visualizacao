"""Projeção multidimensional e medidas de qualidade."""
import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.csgraph import shortest_path
from scipy.sparse.linalg import lsqr


def distancias(X, Y=None):
    Y = X if Y is None else Y
    d2 = (X**2).sum(1)[:, None] + (Y**2).sum(1) - 2 * X @ Y.T
    D = np.sqrt(np.maximum(d2, 0))
    if Y is X:
        np.fill_diagonal(D, 0)
    return D


def pca(X, p=2):
    """Coordenadas nas p primeiras componentes, direções e fração da variância."""
    Z = X - X.mean(0)
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    return U[:, :p] * s[:p], Vt[:p], s**2 / (s**2).sum()


def mds_classico(D, p=2):
    """Escalonamento clássico (Torgerson): dupla centragem e decomposição espectral."""
    n = len(D); H = np.eye(n) - 1 / n
    B = -.5 * H @ D**2 @ H
    v, V = np.linalg.eigh(B)
    i = np.argsort(v)[::-1][:p]
    return V[:, i] * np.sqrt(np.maximum(v[i], 0)), v[::-1]


def smacof(D, Y, W=None, passos=300, tol=1e-7):
    """Minimiza o estresse por majorização; devolve posições e a história do estresse."""
    n = len(D); W = np.ones((n, n)) if W is None else W.copy(); np.fill_diagonal(W, 0)
    V = np.diag(W.sum(1)) - W
    Vi = np.linalg.pinv(V)
    hist = []
    for _ in range(passos):
        d = distancias(Y)
        hist.append(float((W * (D - d)**2).sum() / 2))
        if len(hist) > 1 and hist[-2] - hist[-1] < tol * hist[-2]:
            break
        B = -W * D / np.where(d < 1e-12, np.inf, d)
        np.fill_diagonal(B, 0); np.fill_diagonal(B, -B.sum(1))
        Y = Vi @ B @ Y                                       # transformação de Guttman
    return Y, hist


def force_scheme(D, Y, passos=50, fracao=.125, semente=0):
    """Force Scheme (Tejada e outros, 2003): cada ponto empurra ou puxa os demais."""
    Y = Y.copy(); rng = np.random.default_rng(semente)
    D = D / D.max(); Y /= distancias(Y).max()
    for _ in range(passos):
        for i in rng.permutation(len(Y)):
            v = Y - Y[i]; d = np.linalg.norm(v, axis=1); d[i] = 1
            delta = D[i] - d; delta[i] = 0
            Y += fracao * (delta / np.maximum(d, 1e-9))[:, None] * v
    return Y


def isomap(X, k=8, p=2):
    """Escalonamento clássico das distâncias geodésicas no grafo dos k vizinhos."""
    D = distancias(X); viz = np.argsort(D, 1)[:, 1:k+1]
    G = np.zeros_like(D); i = np.arange(len(X))[:, None]
    G[i, viz] = D[i, viz]; G = np.maximum(G, G.T)
    geo = shortest_path(csr_matrix(G), directed=False)
    if np.isinf(geo).any():
        raise ValueError("grafo desconexo: aumente k")
    return mds_classico(geo, p)[0]


def afinidades(D, perplexidade=30):
    """Probabilidades condicionais com a perplexidade pedida, por bissecção em beta."""
    n = len(D); P = np.zeros((n, n)); alvo = np.log(perplexidade)
    for i in range(n):
        d = np.delete(D[i]**2, i); d = d - d.min()
        a, b, beta = 0., np.inf, 1 / (d.mean() + 1e-12)
        for _ in range(60):
            p = np.exp(-beta * d); s = p.sum()
            H = np.log(s) + beta * (d * p).sum() / s         # entropia de Shannon
            if abs(H - alvo) < 1e-6:
                break
            if H > alvo:
                a = beta; beta = 2 * beta if np.isinf(b) else (a + b) / 2
            else:
                b = beta; beta = (a + b) / 2
        P[i, np.arange(n) != i] = p / s
    return P


def tsne(X, perplexidade=30, passos=750, taxa=None, Y=None):
    """t-SNE exato, O(n^2) por passo (van der Maaten e Hinton, 2008)."""
    n = len(X); P = afinidades(distancias(X), perplexidade)
    P = np.maximum((P + P.T) / (2 * n), 1e-12)
    Y = pca(X)[0] if Y is None else Y
    Y = Y / Y[:, 0].std() * 1e-4
    taxa = taxa or max(n / 12, 50)
    V, ganho = np.zeros_like(Y), np.ones_like(Y)
    for t in range(passos):
        q = 1 / (1 + distancias(Y)**2); np.fill_diagonal(q, 0)
        Q = np.maximum(q / q.sum(), 1e-12)
        F = ((12 if t < 250 else 1) * P - Q) * q             # exagero inicial das atrações
        g = 4 * (np.diag(F.sum(1)) - F) @ Y
        ganho = np.where(np.sign(g) != np.sign(V), ganho + .2, ganho * .8).clip(.01)
        V = (.5 if t < 250 else .8) * V - taxa * ganho * g
        Y = Y + V
    return Y - Y.mean(0), float((P * np.log(P / Q)).sum())


def vizinhanca_difusa(D, k=15):
    """Pesos do UMAP: exp(-(d - rho)/sigma) para os k vizinhos, com união das duas direções."""
    n = len(D); viz = np.argsort(D, 1)[:, 1:k+1]; W = np.zeros((n, n))
    for i in range(n):
        d = np.maximum(D[i, viz[i]] - D[i, viz[i, 0]], 0)    # rho: distância ao mais próximo
        a, b = 1e-6 * (d.max() + 1e-12), 1e3 * (d.max() + 1e-12)
        for _ in range(60):                                  # sigma: a soma dos pesos é log2(k)
            s = np.sqrt(a * b)
            a, b = (s, b) if np.exp(-d / s).sum() < np.log2(k) else (a, s)
        W[i, viz[i]] = np.exp(-d / s)
    return W + W.T - W * W.T


def umap(X, k=15, passos=300, negativos=5, a=1.577, b=.895, semente=0):
    """UMAP simplificado (McInnes e outros, 2018); a e b correspondem a dist_min = 0,1."""
    rng = np.random.default_rng(semente); n = len(X)
    W = vizinhanca_difusa(distancias(X), k); I, J = np.nonzero(W); w = W[I, J]
    Y = pca(X)[0]; Y = 10 * Y / np.abs(Y).max()
    for t in range(passos):
        e = rng.permutation(np.flatnonzero(rng.random(len(w)) < w))   # sorteia ligações
        for lote in np.array_split(e, 1 + len(e) // n):
            i, j = I[lote], J[lote]; v = Y[i] - Y[j]; d2 = (v**2).sum(1) + 1e-6
            f = -2 * a * b * d2**(b - 1) / (1 + a * d2**b)            # atração
            g = (f[:, None] * v).clip(-4, 4); passo = np.zeros_like(Y)
            np.add.at(passo, i, g); np.add.at(passo, j, -g)
            for _ in range(negativos):                                # pares ao acaso se repelem
                v = Y[i] - Y[rng.integers(n, size=len(i))]; d2 = (v**2).sum(1) + 1e-3
                f = 2 * b / (d2 * (1 + a * d2**b))
                np.add.at(passo, i, (f[:, None] * v).clip(-4, 4))
            Y = Y + (1 - t / passos) * passo
    return Y - Y.mean(0)


def lsp(X, controle, Yc, k=10):
    """Least Square Projection: cada ponto no centro dos vizinhos, com os controles fixados."""
    n = len(X); viz = np.argsort(distancias(X), 1)[:, 1:k+1]
    i = np.repeat(np.arange(n), k)
    L = csr_matrix((np.full(n * k, -1 / k), (i, viz.ravel())), (n, n)) + csr_matrix(np.eye(n))
    C = csr_matrix((np.ones(len(controle)), (np.arange(len(controle)), controle)), (len(controle), n))
    A = vstack([L, C]).tocsr()
    return np.column_stack([lsqr(A, np.concatenate([np.zeros(n), Yc[:, j]]), atol=1e-10, btol=1e-10)[0]
                            for j in range(Yc.shape[1])])


def som(X, forma=(10, 14), epocas=30, semente=0):
    """Mapa auto-organizável em lote; devolve protótipos e o nó de cada instância."""
    a, b = forma
    G = np.stack(np.meshgrid(np.arange(a), np.arange(b), indexing="ij"), -1).reshape(-1, 2).astype(float)
    Y, dirs, _ = pca(X); amp = Y.std(0) * 2                  # começa no plano das componentes
    W = X.mean(0) + ((G / [a - 1, b - 1] * 2 - 1)[:, ::-1] * amp) @ dirs
    for sigma in np.geomspace(max(forma) / 2, .5, epocas):
        no = distancias(X, W).argmin(1)
        H = np.exp(-distancias(G)[no]**2 / (2 * sigma**2))
        W = H.T @ X / H.sum(0)[:, None]
    return W, distancias(X, W).argmin(1), G


def estresse(D, Y):
    """Estresse normalizado, já com a melhor escala para Y."""
    d = distancias(Y)
    return float(np.sqrt(((D - (D * d).sum() / (d**2).sum() * d)**2).sum() / (D**2).sum()))


def preservacao(D, Y, k=10):
    """Fração média dos k vizinhos originais que continuam entre os k vizinhos na projeção."""
    a = np.argsort(D, 1)[:, 1:k+1]; b = np.argsort(distancias(Y), 1)[:, 1:k+1]
    return float(np.mean([len(set(u) & set(v)) / k for u, v in zip(a, b)]))


def confiabilidade(D, Y, k=10):
    """Trustworthiness (Venna e Kaski): penaliza falsos vizinhos na projeção."""
    n = len(D); posto = np.argsort(np.argsort(D, 1), 1)
    viz = np.argsort(distancias(Y), 1)[:, 1:k+1]
    r = np.take_along_axis(posto, viz, 1)
    return float(1 - 2 / (n * k * (2 * n - 3 * k - 1)) * np.maximum(r - k, 0).sum())


def continuidade(D, Y, k=10):
    """O dual: penaliza vizinhos originais que a projeção separou."""
    n = len(D); posto = np.argsort(np.argsort(distancias(Y), 1), 1)
    r = np.take_along_axis(posto, np.argsort(D, 1)[:, 1:k+1], 1)
    return float(1 - 2 / (n * k * (2 * n - 3 * k - 1)) * np.maximum(r - k, 0).sum())
