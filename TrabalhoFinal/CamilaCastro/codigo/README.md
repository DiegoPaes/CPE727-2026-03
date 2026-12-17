# CPE727 — Classificação temática de notícias em português

**Autora:** Camila Bueno de Castro  
**Disciplina:** CPE727 — Aprendizado Profundo, COPPE/UFRJ  
**Período:** 2026/03

Projeto de classificação supervisionada de notícias da **Folha de S.Paulo**, com base pública [`emdemor/news-of-the-brazilian-newspaper`](https://huggingface.co/datasets/emdemor/news-of-the-brazilian-newspaper).

**Seis experimentos finalizados**: TF-IDF + regressão logística; BiLSTM; BERTimbau Base; NorBERTo Base longo; NorBERTo Base 128; BERTimbau hierárquico.
O NorBERTo hierárquico 128 é **um sétimo experimento não incluído** neste pacote, porque não havia resultado final confirmado no momento da exportação.

## Base e protocolo

- 79.852 notícias selecionadas em Poder, Mercado, Esporte e Mundo; 46 duplicatas removidas; **79.806 notícias** após deduplicação.
- Treino: **55.864**; validação: **11.971**; teste reservado: **11.971**. Divisão estratificada, semente 42.
- Três seeds de treinamento (42, 43, 44) para os três modelos neurais principais.
- Cinco blocos estratificados **disjuntos do mesmo teste**, usados para descrever dispersão entre grupos de notícias. **Não** constituem cinco treinamentos nem validação cruzada.
- Ambiente de treinamento: GPU NVIDIA H100 80 GB HBM3. Os scripts utilizam diferentes bibliotecas e configurações; os tempos de execução não constituem um benchmark uniformemente controlado.

## F1 macro no teste (execução original)

| Experimento | F1 macro (%) | Análise entre blocos: média ± DP (%) |
|---|---:|---:|
| TF-IDF + regressão logística | 96,60 | 96,60 ± 0,27 |
| BiLSTM (seed 42; blocos usam seed 44) | 91,42 | 91,96 ± 0,67 |
| BERTimbau Base (seed 42) | 95,08 | 95,08 ± 0,44 |
| NorBERTo Base longo (seed 42) | 96,64 | 96,64 ± 0,54 |
| NorBERTo Base 128 (seed 42) | 96,34 | 96,34 ± 0,55 |
| BERTimbau hierárquico (seed 42) | 96,30 | 96,30 ± 0,46 |

O DP dos cinco blocos descreve **variabilidade entre subconjuntos de documentos**. O DP das três seeds, quando disponível, descreve **variabilidade entre execuções de treinamento**. São métricas distintas.

O quadro consolidado está também em [`RESUMO_6_MODELOS.csv`](RESUMO_6_MODELOS.csv).

## Onde encontrar os códigos e resultados

Consulte [MAPA_DOS_EXPERIMENTOS.md](MAPA_DOS_EXPERIMENTOS.md), que liga **cada modelo** a seu script, seed e arquivos de resultados.

- [`codigos/`](codigos/) — scripts e notebooks originais, **sem modificação do conteúdo**.
- [`analise_qualitativa/`](analise_qualitativa/) — previsões alinhadas, cinco blocos e exemplos de erros, **sem novo treinamento**.
- [**`outputs/experimentos_contexto_longo/README.md`**](outputs/experimentos_contexto_longo/README.md) — protocolos e resultados originais da **comparação de cobertura textual** (inclui NorBERTo 128 como controle de entrada curta).
- [`outputs/`](outputs/) — demais métricas, parâmetros, matrizes e resumos, com diretórios originais preservados.
- [**`outputs/repeticoes/README.md`**](outputs/repeticoes/README.md) — **índice das três redes neurais nas seeds 43 e 44**, incluindo links para os notebooks BiLSTM. Checkpoints ausentes são indicados explicitamente.
- [`ferramentas/`](ferramentas/) — scripts **adicionais** desta organização para verificação dos CSVs e avaliação independente da regressão.
- [`historico_exploratorio/`](historico_exploratorio/) — scripts que não devem ser confundidos com os seis protocolos finais.

### Verificação rápida, sem GPU e sem treinar

No diretório raiz do repositório, após instalar `numpy`, `pandas` e `scikit-learn`:

```bash
python ferramentas/verificar_resultados.py
```

O script reconstrói o F1 nos cinco blocos a partir dos **CSVs já salvos**, confere a identidade das notícias e compara os erros entre regressão e NorBERTo. **Não** precisa dos checkpoints.

### Reprodução dos treinamentos

O código utiliza a base pública no Hugging Face e, em vários casos, caminhos absolutos do ambiente de execução original. O arquivo `requirements_original.txt` registra dependências do projeto, mas não representa um ambiente único testado para os seis experimentos: o treinamento NorBERTo foi também registrado com PyTorch 2.6.0+cu124. Dependências, versões, GPU, acesso a pesos pré-treinados e caminhos podem exigir ajustes em outro ambiente.

**Limitações técnicas:** os checkpoints ajustados e o arquivo de índices original não integram esta entrega, e há duas dependências de código ausentes para reavaliar as seeds adicionais do NorBERTo. Os arquivos disponíveis permitem **verificar métricas e previsões salvas**, mas não reproduzir integralmente todas as execuções sem ajustes e recursos adicionais.

## Ambiente Docker e reprodução (exigência da disciplina)

O arquivo `Dockerfile` usa a imagem pública **`pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime`** e instala as dependências de `requirements_docker.txt`. `requirements_original.txt` registra versões do ambiente experimental que podem diferir das usadas na imagem Docker. **O build Docker não foi executado/testado nesta entrega.** Alguns scripts contêm caminhos absolutos do ambiente de treinamento, que podem precisar ser adaptados para novas execuções.

### Construção da imagem

Execute na pasta `codigo/` com Docker instalado:

```bash
docker build -t cpe727-classificacao-folha .
```

### Execução de verificação dos resultados já salvos (sem treinar)

```bash
docker run --rm cpe727-classificacao-folha
```

O comando padrão executa `ferramentas/verificar_resultados.py`, que compara as previsões dos seis modelos no **mesmo teste de 11.971 notícias**. Os CSVs e as tabelas usados nessa conferência fazem parte do pacote. Nenhum download do corpus nem checkpoint é necessário para essa verificação.

### Treinamento/avaliação (requer recursos adicionais)

O corpus público é obtido automaticamente de [`emdemor/news-of-the-brazilian-newspaper`](https://huggingface.co/datasets/emdemor/news-of-the-brazilian-newspaper), via biblioteca `datasets`, pelos scripts originais. Os textos de treino não foram enviados ao GitHub.

Exemplos de comandos de treinamento em um host Linux com **GPU NVIDIA compatível, drivers e NVIDIA Container Toolkit**:

```bash
# Regressão logística TF-IDF: recomputa treino e validação.
docker run --rm cpe727-classificacao-folha python codigos/baseline_folha_completo.py

# BERTimbau Base: gera novo checkpoint; precisa GPU para o script como escrito.
docker run --rm --gpus all cpe727-classificacao-folha python codigos/treinar_bertimbau_folha.py

# NorBERTo 8192, NorBERTo 128 e BERTimbau hierárquico: protocolos independentes.
docker run --rm --gpus all cpe727-classificacao-folha python codigos/experimentos_norberto_bertimbau.py --modelo norberto-longo
docker run --rm --gpus all cpe727-classificacao-folha python codigos/experimentos_norberto_bertimbau.py --modelo norberto-128
docker run --rm --gpus all cpe727-classificacao-folha python codigos/experimentos_norberto_bertimbau.py --modelo bertimbau-hierarquico
```

**Observação importante:** os comandos Docker acima ilustram como iniciar os scripts. Por padrão, os resultados gerados dentro do contêiner se perdem ao encerrá-lo; para persistência, monte um volume de saída apropriado. O treinamento de NorBERTo longo usa entradas de até **8192 tokens** e o ambiente utilizado originalmente dispunha de **NVIDIA H100 de 80 GB**. Não há comprovação de que outro hardware ou imagem reproduza tempos, consumo de memória e resultados idênticos.

Os notebooks BiLSTM (`codigos/bilstm_*.ipynb`) devem ser executados em ambiente Jupyter; incluem material exploratório e não foram convertidos em scripts lineares. Os scripts de teste BERTimbau e NorBERTo precisam dos checkpoints treinados; **não estão incluídos**. Em particular, `avaliar_norberto_seed43.py` e `avaliar_norberto_seed44.py` dependem de módulos não incluídos nesta entrega.

### Resultados esperados

- `analise_qualitativa/`: previsões por notícia, rótulos, blocos e F1 dos cinco subconjuntos estratificados.
- `outputs/experimentos_contexto_longo/`: métricas de validação e teste dos modelos de contexto longo.
- `outputs/repeticoes/`: resultados preservados das sementes adicionais.
- `RESUMO_6_MODELOS.csv`: F1 macro dos seis experimentos finais.

**Limitação de reprodutibilidade:** o comando padrão permite conferir os resultados salvos. A reprodução integral dos seis treinamentos e inferências pode exigir checkpoints, recursos computacionais e ajustes de caminhos que não fazem parte desta entrega. Consulte [o mapa dos experimentos](MAPA_DOS_EXPERIMENTOS.md) para vincular cada modelo a seu código e aos resultados correspondentes.
