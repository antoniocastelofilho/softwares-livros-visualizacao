"""Hierarquias: desenho de nós e ligações, treemaps e anéis."""
import numpy as np


class No:
    def __init__(self, nome, valor=0.0, filhos=()):
        self.nome, self.filhos = nome, list(filhos)
        self.valor = float(valor) if not self.filhos else sum(f.valor for f in self.filhos)
        self.x = self.y = 0.0

    def percorre(self, nivel=0):
        yield self, nivel
        for f in self.filhos:
            yield from f.percorre(nivel + 1)

    def folhas(self):
        return [n for n, _ in self.percorre() if not n.filhos]


def de_caminhos(pares, raiz="raiz"):
    """Monta a hierarquia a partir de pares (caminho, valor), com caminho em tupla."""
    d = {}
    for cam, v in pares:
        e = d
        for c in cam[:-1]:
            e = e.setdefault(c, {})
        e[cam[-1]] = v
    monta = lambda nome, e: No(nome, filhos=[monta(k, v) for k, v in e.items()]) if isinstance(e, dict) else No(nome, e)
    return monta(raiz, d)


def reingold_tilford(raiz, sep=1.0):
    """Posições x e nível y: pais centrados, subárvores iguais com desenhos iguais."""
    def arruma(no, y):
        """Devolve os contornos esquerdo e direito, relativos ao nó."""
        no.y = y; no.desloc = 0.0
        if not no.filhos:
            return [0.0], [0.0]
        cont = [arruma(f, y + 1) for f in no.filhos]
        pos, E, D = [0.0], list(cont[0][0]), list(cont[0][1])
        for e, d in cont[1:]:
            p = max(a - b for a, b in zip(D, e)) + sep       # menor afastamento sem colisão
            pos.append(p)
            E += [p + v for v in e[len(E):]]
            D = [p + v for v in d] + D[len(d):]
        meio = (pos[0] + pos[-1]) / 2
        for f, p in zip(no.filhos, pos):
            f.desloc = p - meio
        return [0.0] + [v - meio for v in E], [0.0] + [v - meio for v in D]

    def soma(no, x):
        no.x = x
        for f in no.filhos:
            soma(f, x + f.desloc)

    arruma(raiz, 0); soma(raiz, 0.0)
    return raiz


def fatias(no, x, y, w, h, nivel=0, saida=None):
    """Treemap slice-and-dice (Shneiderman): cortes alternados. Lista de (nó, nível, x, y, w, h)."""
    saida = [] if saida is None else saida
    saida.append((no, nivel, x, y, w, h))
    for f in no.filhos:
        p = f.valor / no.valor
        if nivel % 2 == 0:
            fatias(f, x, y, w * p, h, nivel + 1, saida); x += w * p
        else:
            fatias(f, x, y, w, h * p, nivel + 1, saida); y += h * p
    return saida


def pior_razao(areas, lado):
    """Pior razão de aspecto de uma fileira de áreas apoiada em um lado."""
    s = sum(areas)
    return max(lado**2 * max(areas) / s**2, s**2 / (lado**2 * min(areas)))


def quadrificado(no, x, y, w, h, nivel=0, saida=None, margem=0.0):
    """Treemap quadrificado (Bruls, Huizing e van Wijk, 2000)."""
    saida = [] if saida is None else saida
    saida.append((no, nivel, x, y, w, h))
    if not no.filhos:
        return saida
    if nivel:
        m = min(margem, w / 4, h / 4); x, y, w, h = x + m, y + m, w - 2 * m, h - 2 * m
    fila = sorted((f for f in no.filhos if f.valor > 0), key=lambda f: -f.valor)
    k = w * h / no.valor
    while fila:
        lado, linha = min(w, h), [fila[0]]
        areas = [fila[0].valor * k]
        for f in fila[1:]:
            if pior_razao(areas + [f.valor * k], lado) > pior_razao(areas, lado):
                break                                        # a fileira pioraria: fecha
            linha.append(f); areas.append(f.valor * k)
        esp, p = sum(areas) / lado, 0.0
        for f, a in zip(linha, areas):
            c = a / esp
            if w >= h:
                quadrificado(f, x, y + p, esp, c, nivel + 1, saida, margem)
            else:
                quadrificado(f, x + p, y, c, esp, nivel + 1, saida, margem)
            p += c
        if w >= h:
            x, w = x + esp, w - esp
        else:
            y, h = y + esp, h - esp
        fila = fila[len(linha):]
    return saida


def aneis(no, a0=0.0, a1=360.0, nivel=0, saida=None):
    """Sunburst: (nó, nível, ângulo inicial, ângulo final)."""
    saida = [] if saida is None else saida
    saida.append((no, nivel, a0, a1))
    giro = a1 - a0
    for f in no.filhos:
        da = giro * f.valor / no.valor
        aneis(f, a0, a0 + da, nivel + 1, saida); a0 += da
    return saida


def razoes(saida):
    """Razões de aspecto das folhas de um treemap."""
    return np.array([max(w / h, h / w) for n, _, _, _, w, h in saida if not n.filhos])
