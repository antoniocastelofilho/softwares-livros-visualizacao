"""Dados grandes e dependentes do tempo: níveis de detalhe, quantização, composição paralela."""
import numpy as np


def piramide(f):
    """Níveis de detalhe por média de blocos de lado 2."""
    n = [np.asarray(f, float)]
    while min(n[-1].shape) > 1:
        a = n[-1]
        a = a[tuple(slice(0, m // 2 * 2) for m in a.shape)]
        n.append(a.reshape([x for m in a.shape for x in (m // 2, 2)]).mean(tuple(range(1, 2 * a.ndim, 2))))
    return n


def quantiza(f, eps):
    """Quantização uniforme com erro absoluto garantido eps e previsão pelo vizinho anterior.
    Devolve os bytes comprimidos e o que é preciso para reconstruir."""
    import zlib
    q = np.rint((f - f.min()) / (2 * eps)).astype(np.int32)
    for e in range(f.ndim):                                        # diferença ao longo de cada eixo
        q = np.diff(q, axis=e, prepend=np.int32(0))
    q = q.astype(np.int32)
    b = zlib.compress(np.ascontiguousarray(q).view(np.uint8).reshape(-1, 4).T.tobytes(), 6)
    return b, (f.shape, float(f.min()), eps)


def recupera(b, info):
    import zlib
    n, m, eps = info
    q = np.frombuffer(zlib.decompress(b), np.uint8).reshape(4, -1).T.copy().view(np.int32).reshape(n)
    for e in range(len(n)):
        q = np.cumsum(q, axis=e, dtype=np.int32)
    return m + 2 * eps * q


def sobre(f, b):
    """Operador 'over' para imagens RGBA de cor associada: f na frente de b."""
    return f + (1 - f[..., 3:]) * b


def troca_binaria(imgs):
    """Composição por troca binária de 2^k imagens (H, W, 4), da frente para trás. Devolve a imagem
    final e o número de pixels enviados por processador."""
    p = len(imgs); H = imgs[0].shape[0]
    pedaco = [(0, H)] * p
    I = [a.copy() for a in imgs]; enviados, passo = 0, 1
    while passo < p:
        J = list(I); novo = list(pedaco)
        for r in range(p):
            par = r ^ passo
            a, b = pedaco[r]; m = (a + b) // 2
            lo, hi = (a, m) if r < par else (m, b)
            frente, fundo = (I[r], I[par]) if r < par else (I[par], I[r])
            J[r] = np.zeros_like(I[r]); J[r][lo:hi] = sobre(frente[lo:hi], fundo[lo:hi]); novo[r] = (lo, hi)
        enviados += (pedaco[0][1] - pedaco[0][0]) // 2 * imgs[0].shape[1]
        I, pedaco = J, novo; passo *= 2
    final = np.zeros_like(imgs[0])
    for r, (a, b) in enumerate(pedaco):
        final[a:b] = I[r][a:b]
    return final, enviados


def seleciona_quadros(D, k):
    """Escolhe k instantes de uma série (T, ...) por programação dinâmica, minimizando o erro da
    interpolação linear no tempo entre os escolhidos."""
    n = len(D); X = D.reshape(n, -1)
    E = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 2, n):
            w = (np.arange(i + 1, j) - i)[:, None] / (j - i)
            E[i, j] = ((X[i+1:j] - (1 - w) * X[i] - w * X[j])**2).sum()
    C = np.full((k, n), np.inf); C[0, 0] = 0; de = np.zeros((k, n), int)
    for m in range(1, k):
        for j in range(1, n):
            c = C[m-1, :j] + E[:j, j]
            de[m, j] = c.argmin(); C[m, j] = c.min()
    s = [n - 1]
    for m in range(k - 1, 0, -1):
        s.append(int(de[m, s[-1]]))
    return s[::-1], float(np.sqrt(C[k-1, n-1] / X.size))
