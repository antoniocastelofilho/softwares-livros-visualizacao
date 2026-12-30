# Softwares dos livros de visualização

Códigos em Python e JavaScript que acompanham dois livros de Afonso Paiva Neto e Antonio Castelo Filho (ICMC-USP), escritos para o Mestrado Profissional em Matemática, Estatística e Computação Aplicadas à Indústria (MECAI). Os livros estão em versão preliminar, e os códigos podem mudar com eles.

| Pasta | Livro | Pacote | Conteúdo |
|---|---|---|---|
| [`visualizacao-cientifica`](visualizacao-cientifica) | Visualização Científica (MAI5015) | `visci` | grades, isossuperfícies, volumes, campos vetoriais e tensoriais, topologia, estudos com dados reais |
| [`visualizacao-informacao`](visualizacao-informacao) | Visualização de Informação (MAI5017) | `visinfo` | cor, mapas, séries, projeções, grafos, texto, imagem, som e vídeo, exemplos em D3 |

As implementações são curtas e feitas para estudo: os algoritmos estão escritos com NumPy e SciPy, sem bibliotecas gráficas prontas.

![Furacão sintético desenhado pelo exemplo ex00 do pacote visci](docs/furacao.png)

## Instalação

É preciso ter Python 3.11 ou mais novo. Baixe o repositório e, dentro dele:

```
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -e "visualizacao-cientifica[tudo]"
pip install -e "visualizacao-informacao[tudo]"
```

Use `-e`, porque os pacotes leem os dados da pasta `dados` de cada livro. Sem `[tudo]`, são instalados só o NumPy e o SciPy, que bastam para a maioria dos exemplos.

## Uso

```
python visualizacao-cientifica/exemplos/ex00.py      # grava furacao.png e furacao.vtk na pasta atual
python visualizacao-informacao/exemplos/ex00.py
```

O arquivo `exNN.py` é o exemplo do capítulo NN. Os comentários ao lado de cada `print` trazem a saída esperada.

## Testes

```
cd visualizacao-cientifica && python -m pytest
cd visualizacao-informacao && python -m pytest
```

Os testes conferem os pacotes e os números impressos nos livros. O exemplo `ex15b` abre o VTK e precisa de vídeo; em um servidor Linux, use `xvfb-run python -m pytest`.

## Licença e citação

O código está sob a [licença MIT](LICENSE). Os dados e a biblioteca D3 têm licenças próprias, listadas em [TERCEIROS.md](TERCEIROS.md). Para citar, use [CITATION.cff](CITATION.cff).
