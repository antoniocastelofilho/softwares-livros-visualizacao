# Dados e bibliotecas de terceiros

Os arquivos abaixo não são cobertos pela licença do código. Licenças consultadas em 30/12/2026.

## Dados, em `visualizacao-cientifica/dados`

| Arquivo | Origem | Licença |
|---|---|---|
| `joelho.npz` | Tomografia do corpo masculino do Visible Human Project, National Library of Medicine (EUA). Fedorov, A. (2026). VHP-WholeBody-Volumes. Zenodo. https://doi.org/10.5281/zenodo.24544425 | CC BY 4.0 |
| `catarina.npz` | Reanálise ERA5, ECMWF, Copernicus Climate Change Service. Hersbach et al. (2020), https://doi.org/10.1002/qj.3803 | [Licença Copernicus](https://apps.ecmwf.int/datasets/licences/copernicus/), que permite redistribuir e modificar com o aviso abaixo. Desde 02/07/2025, o Climate Data Store distribui seus produtos sob CC BY 4.0 |
| `catarina.npz`, campo `costa` | Linha de costa do Natural Earth, 1:50 milhões | Domínio público |

Modificações: recorte e arredondamento, descritos em [`dados/LEIAME.md`](visualizacao-cientifica/dados/LEIAME.md).

Aviso do Copernicus: contains modified Copernicus Climate Change Service information 2004. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

## Dados, em `visualizacao-informacao/dados`

| Arquivo | Origem | Licença |
|---|---|---|
| `autos.csv` | Quinlan, R. (1993). Auto MPG. UCI Machine Learning Repository. https://doi.org/10.24432/C5859H | CC BY 4.0 |
| `iris.csv` | Fisher, R. (1936). Iris. UCI. https://doi.org/10.24432/C56C76 | CC BY 4.0 |
| `vinhos.csv` | Aeberhard, S.; Forina, M. (1992). Wine. UCI. https://doi.org/10.24432/C5PC7J | CC BY 4.0 |
| `digitos.csv` | Alpaydin, E.; Kaynak, C. (1998). Optical Recognition of Handwritten Digits. UCI. https://doi.org/10.24432/C50P49 | CC BY 4.0 |
| `maquinas.csv` | AI4I 2020 Predictive Maintenance Dataset (2020). UCI. https://doi.org/10.24432/C5HS5C | CC BY 4.0 |
| `municipios.csv` | Dados do IBGE. Coordenadas: [kelvins/municipios-brasileiros](https://github.com/kelvins/municipios-brasileiros). População: [turicas/covid19-br](https://github.com/turicas/covid19-br) | MIT (coordenadas); CC BY-SA 4.0 (população). O arquivo combinado fica sob CC BY-SA 4.0 |
| `estados.json` | [codeforgermany/click_that_hood](https://github.com/codeforgermany/click_that_hood), que cita o CodeGeo como fonte | MIT |
| `dengue.csv` | InfoDengue, https://info.dengue.mat.br. Codeço et al. (2018), https://doi.org/10.1016/j.respe.2018.05.408 | O site os descreve como dados públicos, mas não declara uma licença |
| `machado/` | Machado de Assis, Obra Completa (MEC), pelo corpus `machado` do NLTK | Domínio público |

Modificações: os arquivos foram convertidos, traduzidos, filtrados e, no caso de `estados.json`, simplificados por `dados/prepara.py`. `web/autos.js` deriva de `autos.csv` e segue a mesma licença.

Textos das licenças: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode) e [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/legalcode). Avisos MIT em [`licencas`](licencas).

## Biblioteca

`visualizacao-informacao/web/d3.min.js`: D3 7.9.2, Mike Bostock, licença ISC, em `web/d3-LICENSE.txt`.
