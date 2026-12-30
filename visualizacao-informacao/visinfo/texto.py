"""Texto: do arquivo à matriz de termos, e as formas de mostrá-lo."""
import re
import numpy as np
from .dados import PASTA

ROMANCES = {1: ("Ressurreição", 1872), 2: ("A Mão e a Luva", 1874), 3: ("Helena", 1876), 4: ("Iaiá Garcia", 1878),
            5: ("Memórias Póstumas", 1881), 6: ("Casa Velha", 1885), 7: ("Quincas Borba", 1891),
            8: ("Dom Casmurro", 1899), 9: ("Esaú e Jacó", 1904), 10: ("Memorial de Aires", 1908)}
VAZIAS = set("""a à ao aos aquela aquelas aquele aqueles aquilo as às até com como da das de dela delas dele deles
depois do dos e é ela elas ele eles em entre era eram essa essas esse esses esta está estas estava estavam este estes
eu foi for foram fosse há isso isto já lhe lhes mais mas me mesmo meu meus minha minhas muito na não nas nem no nos nós
nossa nosso num numa o os ou para pela pelas pelo pelos por porque quando que quem se sem ser será seu seus só sua suas
também te tem têm teu tinha tinham tu tua um uma você vos vós assim ainda onde tão tudo todo toda todos todas outra
outro outros outras cada qual pouco nada bem então agora aqui ali lá logo sempre nunca pois sobre após antes ter teve
houve havia são era sou fui ia ir vai vou ver viu disse dizer fazer fez faz pode podia cousa coisa cousas coisas vez
vezes dous dois duas três tal tanto tanta apenas quase menos muita muitos muitas alguma algum alguns algumas nenhum
nenhuma talvez sim mim ti si consigo comigo porém contudo embora senão capítulo modo parte estar dia dias
""".split())


def romance(k):
    """Texto de um romance, sem o cabeçalho da edição."""
    t = (PASTA / "machado" / f"marm{k:02d}.txt").read_text(encoding="utf8")
    m = re.search(r"\n\s*(CAP[ÍI]TULO|ADVERT[ÊE]NCIA|AO LEITOR|PR[ÓO]LOGO|I\s*\n)", t)
    return re.sub(r"\s+", " ", t[m.start():] if m else t)


def palavras(t, vazias=()):
    """Palavras em minúsculas, com acentos e hífens internos, sem as da lista."""
    return [p for p in re.findall(r"[a-zà-öø-ÿ]+(?:-[a-zà-öø-ÿ]+)*", t.lower()) if p not in vazias]


def matriz_termos(docs, minimo=1):
    """Contagens (documentos x termos) e o vocabulário, em ordem alfabética."""
    df = {}
    for d in docs:
        for p in set(d):
            df[p] = df.get(p, 0) + 1
    vocab = sorted(p for p, n in df.items() if n >= minimo); pos = {p: i for i, p in enumerate(vocab)}
    N = np.zeros((len(docs), len(vocab)))
    for i, d in enumerate(docs):
        for p in d:
            if p in pos:
                N[i, pos[p]] += 1
    return N, vocab


def tfidf(N):
    """Peso tf-idf: frequência relativa no documento vezes log(n / documentos com o termo)."""
    tf = N / np.maximum(N.sum(1, keepdims=True), 1)
    return tf * np.log(len(N) / (N > 0).sum(0))


def cosseno(X):
    U = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    return U @ U.T


def nuvem(caixas, passo=.05):
    """Posições de retângulos (larg, alt), do maior ao menor, em espiral a partir do centro."""
    postos = []
    for w, h in caixas:
        t = 0.0
        while True:
            x, y = 1.6 * passo * t * np.cos(t), passo * t * np.sin(t)
            if all(abs(x - a) >= (w + c) / 2 or abs(y - b) >= (h + d) / 2 for a, b, c, d in postos):
                postos.append((x, y, w, h)); break
            t += .1
    return np.array(postos)[:, :2]


def frases(t):
    return [f for f in re.split(r"(?<=[.!?…])\s+", t) if palavras(f)]


def impressao(t, bloco=2000):
    """Tamanho médio das frases em blocos seguidos de palavras: a impressão digital do texto."""
    tam = np.array([len(palavras(f)) for f in frases(t)]); b = np.cumsum(tam) // bloco
    return np.array([tam[b == k].mean() for k in range(b.max())])


def fluxo(V):
    """Camadas de um streamgraph com base simétrica (ThemeRiver): (séries + 1) x tempos."""
    base = -V.sum(0) / 2
    return np.vstack([base, base + np.cumsum(V, 0)])


def concordancia(t, alvo, janela=30):
    """Ocorrências de uma palavra com o seu contexto."""
    return [t[max(0, m.start() - janela):m.end() + janela] for m in re.finditer(rf"\b{alvo}\b", t, re.I)]


def coocorrencia(t, nomes, janela=60):
    """Quantas vezes cada par de nomes aparece a menos de janela palavras. nomes: rótulo -> palavras."""
    ps = palavras(t); rot = list(nomes); de = {p: i for i, r in enumerate(rot) for p in nomes[r]}
    oc = [(k, de[p]) for k, p in enumerate(ps) if p in de]
    C = np.zeros((len(rot), len(rot)))
    for a, (k, i) in enumerate(oc):
        for l, j in oc[a+1:]:
            if l - k > janela:
                break
            if i != j:
                C[i, j] += 1; C[j, i] += 1
    return C, rot
