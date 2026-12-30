# visinfo

Pacote do livro *Visualização de Informação* (MAI5017), de Afonso Paiva Neto e Antonio Castelo Filho. A instalação está no [README da raiz](../README.md).

| Módulo | Conteúdo |
|---|---|
| `visinfo.arvores` | Hierarquias: desenho de nós e ligações, treemaps e anéis |
| `visinfo.avaliacao` | Experimentos com usuários: planejamento e análise |
| `visinfo.cores` | Espaços de cor, contraste, daltonismo e construção de escalas de cores e paletas |
| `visinfo.dados` | Leitura, limpeza e transformação de tabelas |
| `visinfo.distribuicoes` | Uma e duas variáveis: histograma, densidade, caixa e regressão local |
| `visinfo.escalas` | Escalas: do valor ao pixel, e as marcas dos eixos |
| `visinfo.geo` | Mapas: projeções, simplificação, classes e cartogramas |
| `visinfo.grafos` | Grafos: desenho por forças, por estresse e em camadas, matrizes, centralidade e feixes |
| `visinfo.interacao` | Interação: distorção, seleção coordenada e tempo de apontar |
| `visinfo.midia` | Descritores de imagem, som e vídeo: o que transforma mídia em tabela |
| `visinfo.mineracao` | Agrupamento e avaliação de classificadores, para combinar com visualizações |
| `visinfo.multivariada` | Técnicas para tabelas com muitas colunas |
| `visinfo.percepcao` | Leis psicofísicas e medidas de fidelidade gráfica |
| `visinfo.projecao` | Projeção multidimensional e medidas de qualidade |
| `visinfo.series` | Séries temporais: suavização, decomposição, redução e proporção do gráfico |
| `visinfo.texto` | Texto: do arquivo à matriz de termos, e as formas de mostrá-lo |

- `exemplos/`: programas mostrados no livro, um ou mais por capítulo. `aula01.py` acompanha os slides do capítulo 1.
- `testes/`: conferem o pacote e os números impressos no livro.
- `figuras/gera_figuras.py`: refaz as figuras do livro em `figuras/saida`. Aceita nomes de capítulos, como `cap5 cap6`. Instale a fonte Latin Modern Roman; sem ela, letras acentuadas podem faltar nas figuras.
- `dados/`: dados usados, com as fontes em [`dados/LEIAME.md`](dados/LEIAME.md).
- `web/`: exemplos em D3. Abra `barras.html` ou `painel.html` no navegador; não precisam de internet.

![Painel com visões coordenadas em D3](../docs/painel_d3.png)
