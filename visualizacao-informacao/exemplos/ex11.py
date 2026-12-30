from visinfo.dados import carrega
from visinfo.arvores import No, reingold_tilford, de_caminhos, fatias, quadrificado, razoes

folha = lambda: No("", 1)
a = No("a", filhos=[No("b", filhos=[folha(), folha(), folha()]), folha(), No("c", filhos=[folha(), folha()])])
reingold_tilford(a)
print([(n.y, round(n.x, 2)) for n, _ in a.percorre()])
# [(0, 0.0), (1, -1.25), (2, -2.25), (2, -1.25), (2, -0.25), (1, -0.25), (1, 1.25), (2, 0.75), (2, 1.75)]
m = carrega("municipios")
br = de_caminhos(list(zip(zip(m["regiao"], m["uf"], m["nome"]), m["pop"])), "Brasil")
print(int(br.valor), len(br.folhas()))  # 211755692 5570
for f in (fatias, quadrificado):
    r = razoes(f(br, 0, 0, 160, 100))
    print(f.__name__, round(float(sorted(r)[len(r) // 2]), 2), round(float(r.max()), 1))
# fatias 516.55 42710.4
# quadrificado 1.06 3.7
