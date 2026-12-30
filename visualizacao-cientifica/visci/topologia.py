"""Topologia de campos no plano, detecção de vórtices e expoente de Lyapunov."""
import numpy as np


def tipo(J, eps=1e-6):
    """Classifica um ponto crítico pelos autovalores do jacobiano 2x2."""
    tr, det = np.trace(J), np.linalg.det(J)
    e = eps * np.linalg.norm(J)
    if abs(det) < e * np.linalg.norm(J):
        return "degenerado"
    if det < 0:
        return "sela"
    if tr * tr >= 4 * det:
        return "nó repulsor" if tr > 0 else "nó atrator"
    return "centro" if abs(tr) < e else "foco repulsor" if tr > 0 else "foco atrator"


def pontos_criticos(g):
    """Zeros do campo linear por partes nos triângulos da grade (duas metades por célula).
    Devolve uma lista de (posição, jacobiano, tipo)."""
    v, h = g.f, g.h
    saida = []
    for A, B, C, sx in ((v[:-1, :-1], v[1:, :-1], v[:-1, 1:], 1), (v[1:, 1:], v[:-1, 1:], v[1:, :-1], -1)):
        J = sx * np.stack([(B - A) / h[0], (C - A) / h[1]], -1)
        det = np.linalg.det(J)
        J1 = np.where(det[..., None, None] == 0, np.eye(2), J)     # evita divisão por zero
        p = -np.linalg.solve(J1, A[..., None])[..., 0]
        u = sx * p / h
        for i, j in np.argwhere((u >= 0).all(-1) & (u.sum(-1) <= 1) & (det != 0)):
            base = g.o + h * (np.array([i, j]) + (sx < 0))
            x = base + p[i, j]
            if not any(np.linalg.norm(x - y) < 1e-9 * h.max() for y, _, _ in saida):
                saida.append((x, J[i, j], tipo(J[i, j])))
    return saida


def indice(v, curva):
    """Índice de Poincaré: número de voltas de v ao longo da curva fechada (n, 2), anti-horária."""
    w = v(curva)
    a = np.arctan2(w[:, 1], w[:, 0])
    d = np.diff(np.r_[a, a[0]])
    return int(np.rint(((d + np.pi) % (2 * np.pi) - np.pi).sum() / (2 * np.pi)))


def separatrizes(v, criticos, eps, ds, n, dentro):
    """Linhas de corrente que saem das selas ao longo dos autovetores."""
    from .linhas import passo_rk4
    linhas = []
    alvos = [x for x, _, t in criticos if t != "sela"]
    for x, J, t in criticos:
        if t != "sela":
            continue
        lam, E = np.linalg.eig(J)
        for l, e in zip(lam.real, E.real.T):
            s = np.sign(l)
            def dir(y, _):
                u = v(y); m = np.linalg.norm(u)
                return s * u / m if m > 1e-12 else 0 * u
            for sinal in (1, -1):
                L = [x, x + sinal * eps * e]
                for _ in range(n):
                    y = passo_rk4(dir, L[-1], 0., ds)
                    if not dentro(y) or min([np.linalg.norm(y - a) for a in alvos] or [1]) < 2 * ds:
                        break
                    L.append(y)
                linhas.append((np.array(L), l > 0))
    return linhas


def jacobiano(g):
    """Jacobiano (..., d, d) de uma grade vetorial: J[a, b] = dv_a/dx_b."""
    return np.stack(np.gradient(g.f, *g.h, axis=tuple(range(g.d)), edge_order=2), -1)


def vorticidade(J):
    return np.stack([J[..., 2, 1] - J[..., 1, 2], J[..., 0, 2] - J[..., 2, 0], J[..., 1, 0] - J[..., 0, 1]], -1)


def criterio_q(J):
    """Q = (|Omega|^2 - |S|^2)/2: positivo onde a rotação supera a deformação."""
    Jt = np.swapaxes(J, -1, -2)
    S, O = (J + Jt) / 2, (J - Jt) / 2
    return .5 * ((O**2).sum((-1, -2)) - (S**2).sum((-1, -2)))


def lambda2(J):
    """Segundo autovalor de S^2 + Omega^2 (Jeong e Hussain): negativo nos vórtices."""
    Jt = np.swapaxes(J, -1, -2)
    S, O = (J + Jt) / 2, (J - Jt) / 2
    return np.linalg.eigvalsh(S @ S + O @ O)[..., 1]


def ftle(v, a, b, n, t0, T, passos=100):
    """Expoente de Lyapunov em tempo finito em uma grade n de [a, b]; T < 0 integra para trás."""
    from .linhas import passo_rk4
    X = np.stack(np.meshgrid(*[np.linspace(*t) for t in zip(a, b, n)], indexing="ij"), -1)
    Y, h = X, T / passos
    for k in range(passos):
        Y = passo_rk4(v, Y, t0 + k * h, h)
    F = np.stack(np.gradient(Y, *[(q - p) / (m - 1) for p, q, m in zip(a, b, n)], axis=(0, 1)), -1)
    C = np.swapaxes(F, -1, -2) @ F                                 # tensor de Cauchy e Green
    return np.log(np.linalg.eigvalsh(C)[..., -1]) / (2 * abs(T))
