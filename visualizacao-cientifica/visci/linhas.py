"""Linhas integrais de campos vetoriais: integração, trajetórias, semeadura, fitas e tubos."""
import numpy as np


def passo_rk4(v, x, t, h):
    """Um passo de Runge e Kutta clássico para x' = v(x, t); x pode ter vários pontos."""
    k1 = v(x, t); k2 = v(x + h/2 * k1, t + h/2)
    k3 = v(x + h/2 * k2, t + h/2); k4 = v(x + h * k3, t + h)
    return x + h/6 * (k1 + 2*k2 + 2*k3 + k4)


def integra(v, x0, h, n, t0=0., metodo="rk4"):
    """Trajetórias (n+1, ...) a partir de x0, com n passos iguais. metodo: 'euler', 'rk2' ou 'rk4'."""
    x, t, X = np.array(x0, float), t0, [np.array(x0, float)]
    for _ in range(n):
        if metodo == "euler":
            x = x + h * v(x, t)
        elif metodo == "rk2":
            x = x + h * v(x + h/2 * v(x, t), t + h/2)
        else:
            x = passo_rk4(v, x, t, h)
        t += h; X.append(x)
    return np.array(X)


def adaptativo(v, x0, T, tol=1e-6, h=.1, t=0., hmax=np.inf):
    """Bogacki e Shampine 3(2) com controle do passo, para um ponto. Devolve tempos e pontos."""
    x, s = np.array(x0, float), np.sign(T)
    h, ts, X = s * abs(h), [t], [np.array(x0, float)]
    fim, k1 = t + T, v(x, t)
    while s * (fim - t) > 1e-12 * abs(T):
        h = s * min(abs(h), abs(fim - t), hmax)
        k2 = v(x + h/2 * k1, t + h/2)
        k3 = v(x + 3*h/4 * k2, t + 3*h/4)
        y = x + h * (2*k1 + 3*k2 + 4*k3) / 9
        k4 = v(y, t + h)
        erro = np.linalg.norm(h * (-5*k1/72 + k2/12 + k3/9 - k4/8))
        if erro <= tol:
            t += h; x = y; k1 = k4                         # o último estágio serve ao passo seguinte
            ts.append(t); X.append(x)
        h *= np.clip(.9 * (tol / max(erro, 1e-300))**(1/3), .2, 5)
    return np.array(ts), np.array(X)


def linha_corrente(v, x0, ds, n, dentro=None, vmin=1e-9):
    """Linha de corrente pelo ponto x0, nos dois sentidos, com passo de comprimento ds."""
    def dir(x, t):
        u = v(x); m = np.linalg.norm(u)
        return u / m if m > vmin else 0 * u
    partes = []
    for h in (-ds, ds):
        x, l = np.array(x0, float), []
        for _ in range(n):
            y = passo_rk4(dir, x, 0., h)
            if (dentro and not dentro(y)) or np.linalg.norm(y - x) < .5 * ds:
                break
            l.append(y); x = y
        partes.append(l)
    return np.array(partes[0][::-1] + [np.array(x0, float)] + partes[1])


def linha_emissao(v, x0, t, h, n):
    """Linha de emissão em t: onde estão as partículas soltas em x0 nos instantes t - k h, k = 0..n."""
    P = np.empty((0, len(x0)))
    for k in range(n, 0, -1):
        P = np.vstack([P, x0])
        P = passo_rk4(v, P, t - k * h, h)
    return np.vstack([P, x0])


def semeia(v, a, b, d, ds=None, teste=.5, n=2000):
    """Linhas de corrente espaçadas por cerca de d na caixa [a, b] do plano (Jobard e Lefer)."""
    a, b = np.array(a, float), np.array(b, float)
    ds = ds or d / 5
    grade = {}
    cel = lambda p: (int((p[0] - a[0]) // d), int((p[1] - a[1]) // d))
    def livre(p, r):
        i, j = cel(p)
        return all((q[0] - p[0])**2 + (q[1] - p[1])**2 >= r * r
                   for k in range(i - 1, i + 2) for l in range(j - 1, j + 2) for q in grade.get((k, l), ()))
    dentro = lambda p: np.all(p >= a) and np.all(p <= b)
    linhas, fila = [], [(a + b) / 2 + .123 * d]
    fila += list(a + (b - a) * np.random.default_rng(0).random((200, 2)))      # regiões isoladas
    while fila:
        p = fila.pop(0)
        if not dentro(p) or not livre(p, d):
            continue
        propria = []
        def pode(y):
            # para perto de outras linhas e também quando volta sobre si mesma
            if not dentro(y) or not livre(y, teste * d):
                return False
            propria.append(y)
            return len(propria) < 12 or min(np.hypot(*(np.array(propria[:-8]) - y).T)) > .5 * ds
        L = linha_corrente(v, p, ds, n, pode)
        if len(L) < 6:
            continue
        for q in L:
            grade.setdefault(cel(q), []).append(q)
        linhas.append(L)
        t = np.gradient(L, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-30
        nrm = np.column_stack([-t[:, 1], t[:, 0]]) * d * 1.001
        novas = [q for i in range(0, len(L), 3) for q in (L[i] + nrm[i], L[i] - nrm[i])]
        fila = novas + fila
    return linhas


def referencial(L):
    """Normais por transporte paralelo ao longo da polilinha L (n, 3)."""
    t = np.gradient(L, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-30
    n = np.cross(t[0], np.eye(3)[abs(t[0]).argmin()]); N = [n / np.linalg.norm(n)]
    for a, b in zip(t[:-1], t[1:]):
        k = np.cross(a, b); c = a @ b                      # rotação mínima que leva a em b
        n = N[-1]
        n = n * c + np.cross(k, n) + k * (k @ n) / (1 + c) if c > -.99 else n
        n = n - (n @ b) * b
        N.append(n / np.linalg.norm(n))
    return t, np.array(N)


def tubo(L, r, m=8):
    """Tubo de raio r (constante ou um por ponto) em torno de L, com m lados."""
    t, N = referencial(L)
    B = np.cross(t, N)
    a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    r = np.broadcast_to(r, len(L))
    P = L[:, None] + r[:, None, None] * (np.cos(a)[:, None] * N[:, None] + np.sin(a)[:, None] * B[:, None])
    i = np.arange(len(L) - 1)[:, None] * m + np.arange(m)
    j = np.arange(len(L) - 1)[:, None] * m + (np.arange(m) + 1) % m
    T = np.concatenate([np.stack([i, j, j + m], -1), np.stack([i, j + m, i + m], -1)]).reshape(-1, 3)
    return P.reshape(-1, 3), T


def junta(malhas):
    """Une várias malhas (P, T) em uma; devolve também o número da malha de cada vértice."""
    n = np.cumsum([0] + [len(P) for P, _ in malhas])
    return (np.vstack([P for P, _ in malhas]), np.vstack([T + k for (_, T), k in zip(malhas, n)]),
            np.repeat(np.arange(len(malhas)), np.diff(n)))


def superficie_corrente(v, curva, h, n, dmax):
    """Superfície de corrente a partir de uma curva de sementes (m, 3). Insere pontos na frente
    quando vizinhos se afastam mais que dmax."""
    P, frente = [np.array(p, float) for p in curva], list(range(len(curva)))
    T = []
    for _ in range(n):
        X = passo_rk4(v, np.array([P[i] for i in frente]), 0., h)
        novos = [X[0]]; pai = [0]
        for i in range(1, len(X)):
            k = int(np.ceil(np.linalg.norm(X[i] - X[i-1]) / dmax))
            for s in range(1, k):                          # semente nova, no meio do vão
                q = P[frente[i-1]] + s / k * (P[frente[i]] - P[frente[i-1]])
                novos.append(passo_rk4(v, q, 0., h)); pai.append(i - 1)
            novos.append(X[i]); pai.append(i)
        ini = len(P); P += novos
        nova = list(range(ini, len(P)))
        for j in range(1, len(nova)):
            T.append((frente[pai[j-1]], nova[j], nova[j-1]))
            if pai[j] != pai[j-1]:
                T.append((frente[pai[j-1]], frente[pai[j]], nova[j]))
        frente = nova
    return np.array(P), np.array(T)
