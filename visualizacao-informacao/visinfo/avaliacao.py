"""Experimentos com usuários: planejamento e análise."""
import numpy as np


def quadrado_latino(n):
    """Ordens balanceadas para n condições (n par): cada uma segue cada outra uma única vez."""
    if n % 2:
        raise ValueError("n deve ser par; para n ímpar, junte o quadrado espelhado")
    linha = [0]
    for k in range(1, n):
        linha.append((linha[-1] + (k if k % 2 else n - k)) % n)
    return np.array([[(v + i) % n for v in linha] for i in range(n)])


def bootstrap(x, f=np.mean, B=10000, nivel=.95, semente=0):
    """Intervalo de confiança por reamostragem, método dos percentis."""
    x = np.asarray(x, float); rng = np.random.default_rng(semente)
    est = f(x[rng.integers(0, len(x), (B, len(x)))], axis=1)
    a = (1 - nivel) / 2
    return float(f(x)), *(float(v) for v in np.quantile(est, [a, 1 - a]))


def permutacao(a, b, B=10000, semente=0):
    """Teste pareado: troca os sinais das diferenças ao acaso. Devolve o valor p bilateral."""
    d = np.asarray(a, float) - b; rng = np.random.default_rng(semente)
    s = rng.choice([-1, 1], (B, len(d)))
    return float((1 + (np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).sum()) / (B + 1))


def participantes(dz, z=1.96, poder=.84):
    """Quantos participantes para detectar um efeito pareado de tamanho dz (5%, poder de 80%)."""
    return int(np.ceil(((z + poder) / dz)**2))
