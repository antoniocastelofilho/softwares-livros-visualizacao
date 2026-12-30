"""Leitura, limpeza e transformação de tabelas."""
import csv, json, pathlib
import numpy as np

PASTA = pathlib.Path(__file__).resolve().parents[1] / "dados"


def carrega(nome):
    """Lê dados/nome.csv em um dicionário de colunas; vazio numérico vira nan."""
    with open(PASTA / f"{nome}.csv", encoding="utf8") as f:
        cab, *linhas = csv.reader(f)
    tab = {}
    for c, col in zip(cab, zip(*linhas)):
        try:
            tab[c] = np.array([float(v) if v else np.nan for v in col])
        except ValueError:
            tab[c] = np.array(col)
    return tab


def matriz(tab, colunas):
    return np.column_stack([tab[c] for c in colunas])


def normaliza(X, modo="z"):
    """Normaliza cada coluna: 'z', 'minmax' ou 'robusta' (mediana e IQR)."""
    X = np.asarray(X, float)
    if modo == "z":
        centro, escala = np.nanmean(X, 0), np.nanstd(X, 0)
    elif modo == "minmax":
        centro, escala = np.nanmin(X, 0), np.nanmax(X, 0) - np.nanmin(X, 0)
    else:
        q1, centro, q3 = np.nanquantile(X, [.25, .5, .75], axis=0)
        escala = q3 - q1
    return (X - centro) / np.where(escala == 0, 1, escala)


def imputa_knn(X, k=5):
    """Troca cada nan pela média dos k vizinhos mais próximos que têm o valor."""
    X = np.array(X, float)
    Z, falta = normaliza(X), np.isnan(X)
    Y = X.copy()
    for i in np.flatnonzero(falta.any(1)):
        d = np.sqrt(np.nanmean((Z - Z[i])**2, axis=1))   # distância nas colunas comuns
        d[i] = np.inf
        for j in np.flatnonzero(falta[i]):
            viz = np.argsort(np.where(falta[:, j], np.inf, d))[:k]
            Y[i, j] = X[viz, j].mean()
    return Y


def agrega(chave, valor, f=np.mean):
    """Agrupa valor pelas categorias de chave e resume cada grupo com f."""
    return {str(c): float(f(valor[chave == c])) for c in np.unique(chave)}


def largo_para_longo(tab, fixas, variaveis):
    """Uma linha por par (instância, variável)."""
    n = len(tab[fixas[0]])
    saida = {c: np.repeat(tab[c], len(variaveis)) for c in fixas}
    saida["variavel"] = np.tile(variaveis, n)
    saida["valor"] = matriz(tab, variaveis).ravel()
    return saida


def estados():
    """Contornos (longitude, latitude) das unidades da federação."""
    with open(PASTA / "estados.json") as f:
        return {s: [np.array(a) for a in aneis] for s, aneis in json.load(f).items()}


ANSCOMBE = np.array([   # x comum aos três primeiros, y1, y2, y3, x4, y4
    [10, 8.04, 9.14, 7.46, 8, 6.58], [8, 6.95, 8.14, 6.77, 8, 5.76], [13, 7.58, 8.74, 12.74, 8, 7.71],
    [9, 8.81, 8.77, 7.11, 8, 8.84], [11, 8.33, 9.26, 7.81, 8, 8.47], [14, 9.96, 8.10, 8.84, 8, 7.04],
    [6, 7.24, 6.13, 6.08, 8, 5.25], [4, 4.26, 3.10, 5.39, 19, 12.50], [12, 10.84, 9.13, 8.15, 8, 5.56],
    [7, 4.82, 7.26, 6.42, 8, 7.91], [5, 5.68, 4.74, 5.73, 8, 6.89]])
