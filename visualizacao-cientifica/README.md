# visci

Pacote do livro *Visualização Científica* (MAI5015), de Afonso Paiva Neto e Antonio Castelo Filho. A instalação está no [README da raiz](../README.md).

| Módulo | Conteúdo |
|---|---|
| `visci.arvore` | Topologia de campos escalares: árvores de junção e de contorno e persistência |
| `visci.campos` | Campos analíticos usados nos exemplos. Pontos são matrizes (..., d) |
| `visci.contorno` | Isolinhas de campos no plano |
| `visci.cor` | Espaços de cor e mapas de cores |
| `visci.grades` | Grades, interpolação, derivadas e gravação em VTK |
| `visci.grandes` | Dados grandes e dependentes do tempo: níveis de detalhe, quantização, composição paralela |
| `visci.ilustra` | Visualização ilustrativa: silhuetas, linhas de forma e hachuras |
| `visci.imagem` | Da geometria à imagem: câmera, rasterização, iluminação e gravação em PNG |
| `visci.iso` | Isossuperfícies: Marching Cubes com tabela calculada e estruturas de aceleração |
| `visci.linhas` | Linhas integrais de campos vetoriais: integração, trajetórias, semeadura, fitas e tubos |
| `visci.reais` | Dados reais usados nos estudos de caso. Fontes e licenças em dados/LEIAME.md |
| `visci.tensores` | Campos de tensores simétricos de ordem 2 |
| `visci.textura` | Visualização densa de campos no plano: LIC e advecção de imagens |
| `visci.topologia` | Topologia de campos no plano, detecção de vórtices e expoente de Lyapunov |
| `visci.volume` | Visualização volumétrica direta por lançamento de raios |

- `exemplos/`: programas mostrados no livro, um ou mais por capítulo.
- `exemplos/raios.html`: lançador de raios em WebGL2; abra no navegador.
- `exemplos/pv_sessao.py`: sessão do ParaView em script. Rode antes o `ex15c.py` e depois `pvpython pv_sessao.py`.
- `slides/`: programas completos dos slides dos capítulos 2 a 16. Os capítulos 0 e 1 usam `ex00.py` e `ex01.py`.
- `dados/`: tomografia de um joelho e furacão Catarina, com as fontes em [`dados/LEIAME.md`](dados/LEIAME.md).
- `testes/`: conferem o pacote e os números impressos no livro.
- `figuras/gera_figuras.py`: refaz as figuras do livro em `figuras/saida`. Aceita nomes de capítulos, como `cap5 cap6`. Instale a fonte Latin Modern Roman; sem ela, letras acentuadas podem faltar nas figuras.

Os exemplos `ex15`, `ex15b` e `ex15c` tratam de VTK, PyVista e ParaView; os dois primeiros e o `slides/cap15.py` precisam de `pip install -e ".[tudo]"`.
