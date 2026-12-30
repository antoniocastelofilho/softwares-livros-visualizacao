"""Interação: distorção, seleção coordenada e tempo de apontar."""
import numpy as np


def olho_de_peixe(x, foco, d=3.0):
    """Distorção de Sarkar e Brown em [0, 1]: amplia perto do foco e fixa as bordas."""
    x = np.asarray(x, float)
    borda = np.where(x > foco, 1 - foco, foco)
    u = np.abs(x - foco) / np.where(borda == 0, 1, borda)
    return foco + np.sign(x - foco) * borda * (d + 1) * u / (d * u + 1)


def fitts(D, W, a=.1, b=.15):
    """Tempo previsto, em segundos, para acertar um alvo de largura W à distância D."""
    return a + b * np.log2(np.asarray(D, float) / W + 1)


class Filtro:
    """Histogramas coordenados: cada um obedece aos intervalos de todos os outros."""

    def __init__(self, colunas, classes=20):
        self.x = {c: np.asarray(v, float) for c, v in colunas.items()}
        self.lim = {c: np.linspace(v.min(), v.max(), classes + 1) for c, v in self.x.items()}
        self.b = {c: np.clip(np.searchsorted(self.lim[c], v, "right") - 1, 0, classes - 1) for c, v in self.x.items()}
        self.k, self.sel = classes, {}
        self.fora = np.zeros(len(next(iter(self.x.values()))), int)      # quantos filtros reprovam cada linha

    def _reprova(self, c):
        if c not in self.sel:
            return np.zeros(len(self.fora), bool)
        a, b = self.sel[c]
        return (self.x[c] < a) | (self.x[c] > b)

    def filtra(self, c, intervalo=None):
        self.fora -= self._reprova(c)
        self.sel.pop(c, None)
        if intervalo is not None:
            self.sel[c] = intervalo
        self.fora += self._reprova(c)

    def histograma(self, c):
        """Conta as linhas que passam em todos os filtros, menos no da própria coluna."""
        passa = self.fora - self._reprova(c) == 0
        return np.bincount(self.b[c][passa], minlength=self.k)


def cubo(bx, by, k):
    """Contagens acumuladas em y por classe de x: qualquer intervalo de y sai por uma subtração."""
    C = np.zeros((k, k + 1), int)
    np.add.at(C, (bx, by + 1), 1)
    return C.cumsum(1)
