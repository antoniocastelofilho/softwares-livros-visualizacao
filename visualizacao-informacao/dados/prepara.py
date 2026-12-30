"""Refaz os arquivos desta pasta a partir das fontes originais.
Uso: python prepara.py PASTA_COM_OS_ORIGINAIS   (as fontes estão em LEIAME.md)"""
import csv, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from visinfo.geo import simplifica
orig, aqui = pathlib.Path(sys.argv[1]), pathlib.Path(__file__).parent


def grava(nome, cab, linhas):
    with open(aqui / f"{nome}.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(cab); w.writerows(linhas)


num = lambda x, k, d: "" if x == "?" else round(float(x) * k, d)
ls = []
for l in open(orig / "auto-mpg.data"):
    a, nome = l.rstrip("\n").split("\t"); a = a.split()
    ls.append([nome.strip('"'), num(a[0], .425144, 2), int(a[1]), num(a[2], 16.3871, 0), num(a[3], 1, 0),
               num(a[4], .453592, 0), num(a[5], 1, 1), 1900 + int(a[6]), ["EUA", "Europa", "Japão"][int(a[7]) - 1]])
grava("autos", "nome km_l cilindros cilindrada potencia peso aceleracao ano origem".split(), ls)

ls = [l.strip().split(",") for l in open(orig / "iris.data") if l.strip()]
grava("iris", "sepala_c sepala_l petala_c petala_l especie".split(), [l[:4] + [l[4][5:]] for l in ls])
ls = [l.strip().split(",") for l in open(orig / "wine.data") if l.strip()]
grava("vinhos", ("alcool ac_malico cinzas alcalinidade magnesio fenois flavonoides nao_flav proantoc "
                 "cor matiz od280 prolina cultivar").split(), [l[1:] + ["c" + l[0]] for l in ls])
ls = [l.strip().split(",") for l in open(orig / "optdigits.tes") if l.strip()]
grava("digitos", [f"p{i}" for i in range(64)] + ["digito"], ls)
ls = list(csv.DictReader(open(orig / "ai4i.csv", encoding="utf-8-sig")))
grava("maquinas", "tipo temp_ar temp_proc rotacao torque desgaste falha TWF HDF PWF OSF RNF".split(),
      [[l["Type"], l["Air temperature [K]"], l["Process temperature [K]"], l["Rotational speed [rpm]"], l["Torque [Nm]"],
        l["Tool wear [min]"], l["Machine failure"]] + [l[k] for k in "TWF HDF PWF OSF RNF".split()] for l in ls])
ls = sorted(csv.DictReader(open(orig / "dengue.csv")), key=lambda l: l["SE"])
f2 = lambda s: round(float(s), 2) if s else ""
grava("dengue", "data semana casos temp umid pop".split(),
      [[l["data_iniSE"], l["SE"], int(float(l["casos"])), f2(l["tempmed"]), f2(l["umidmed"]), int(float(l["pop"]))] for l in ls])
uf = {l["codigo_uf"]: l for l in csv.DictReader(open(orig / "estados.csv", encoding="utf-8-sig"))}
pop = {l["city_ibge_code"]: l["estimated_population"] for l in csv.DictReader(open(orig / "pop.csv", encoding="utf8"))}
grava("municipios", "codigo nome uf regiao lat lon capital pop".split(),
      [[l["codigo_ibge"], l["nome"], uf[l["codigo_uf"]]["uf"], uf[l["codigo_uf"]]["regiao"], l["latitude"], l["longitude"],
        l["capital"], pop[l["codigo_ibge"]]] for l in csv.DictReader(open(orig / "municipios.csv", encoding="utf-8-sig"))
       if l["codigo_ibge"] in pop])
est = {}
for f in json.load(open(orig / "uf.json"))["features"]:
    g = f["geometry"]; pol = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    aneis = [simplifica(np.array(p[0])[:, :2], .04) for p in pol]
    est[f["properties"]["sigla"]] = [a.round(3).tolist() for a in aneis if len(a) > 5]
json.dump(est, open(aqui / "estados.json", "w"))
for p in sorted((orig / "mach/machado/romance").glob("*.txt")):
    (aqui / "machado" / p.name).write_text(p.read_bytes().decode("latin1").replace("\r\n", "\n"), encoding="utf8")
