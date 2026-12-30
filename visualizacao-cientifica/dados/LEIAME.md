# Dados reais usados no livro

Lidos por `visci.reais`. Os dois arquivos são recortes, em `.npz` do NumPy.

## `joelho.npz`: tomografia de um joelho

- Conteúdo: `f`, valores em HU (inteiros de 16 bits, arredondados para múltiplos de 4), 158 x 165 x 180 voxels; `h`, espaçamento de 0,9375 x 0,9375 x 1 mm.
- Origem: corpo masculino do Visible Human Project, da National Library of Medicine (EUA), exame a 120 kV feito com o corpo congelado, na versão DICOM distribuída pelo NCI Imaging Data Commons. DOI: 10.5281/zenodo.24544425
- Licença: Creative Commons Atribuição 4.0 (CC BY 4.0). Mudanças: recorte de um joelho e arredondamento.

## `catarina.npz`: furacão Catarina, março de 2004

- Conteúdo, de 55 a 35 graus oeste e de 36 a 20 graus sul, em grade de 0,25 grau: `p`, pressão ao nível do mar, 120 horas a partir de 24 de março, 00 UTC; `u`, `v` (m/s), `w` (Pa/s) e `z` (m) em 27 de março, 12 UTC, em 23 níveis de 1000 a 200 hPa; `costa`, linha de costa. São inteiros de 16 bits: divida `p` por 20, `u` e `v` por 100 e `w` por 1000.
- Origem: reanálise ERA5, ECMWF, Copernicus Climate Change Service (Hersbach e outros, 2020, doi 10.1002/qj.3803). Mudanças: recorte e arredondamento (0,05 hPa na pressão e 0,01 m/s no vento).
- Aviso exigido pela licença Copernicus: contains modified Copernicus Climate Change Service information 2004. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains. Texto da licença: https://apps.ecmwf.int/datasets/licences/copernicus/
- Linha de costa: Natural Earth, 1:50 milhões, domínio público.

A licença MIT do código não se aplica a estes dados.
