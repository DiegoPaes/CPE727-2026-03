# Código — CPE727 Aprendizado Profundo (2026/03)

**Aluno:** Thales Raia — PEE/COPPE/UFRJ.

**Título do artigo:** Classificação automática de sinais de radiofrequência por aprendizado profundo: avaliação da generalização e da eficiência amostral.

Este pacote acompanha `../artigo.pdf` e `../apresentacao.pdf`. O trabalho investiga a classificação de cinco classes de sinais de radiofrequência da base GENESYS (Radar, LTE 5, 10, 15 e 20 MHz). O fluxo reproduz a preparação dos espectrogramas, o particionamento por blocos temporais, os experimentos de classificação, transferência entre condições de SINR e eficiência amostral, bem como as métricas, curvas de perda, matrizes de confusão e comparação de tempos. O artigo apresenta RF-Estatístico, MLP, CNN e AE-CNN.

## 1. Organização dos arquivos

| Arquivo/pasta | Finalidade |
|---|---|
| `config.py`, `genesys_utils.py` | Caminhos portáveis, constantes físicas, funções auxiliares. |
| `01_Caracterizacao_Dataset/` | Inspeção exploratória de metadados SigMF, inventário e espectrogramas. |
| `02_Investigacao_Rotulos/` | Investigação de sobreposição espectral, isolamento e recomposição de sinais, controles de artefatos. |
| `03_Preparacao_Dataset/` | Lote piloto, preservação, redução dimensional, controles negativos, inventário, partições, geração e auditoria do dataset. |
| `04_Modelos_Deep_Learning/` | Carregador D1, arquiteturas, treinamento, controles e experimentos E1, E2, E3. |
| `dados_referencia/` | Manifestos, inventário, decisões da curadoria e hashes da execução original. Arquivos disponibilizados separadamene do repositório GitHub. |
| `resultados_referencia/` | Relatórios CSV/JSON originais, históricos de loss de E1 e figuras metodológicas. Arquivos disponibilizados separadamene do repositório GitHub. |
| `reproduzir.py` | Interface para validação, preparação, treino, avaliação e geração de figuras. |
| `gerar_figuras.py` | Gráficos, matrizes de confusão e tabelas extraídos dos relatórios por semente. |
| `Dockerfile`, `requirements.txt` | Ambiente CPU com versões explícitas das dependências. |
| `.gitignore`, `.dockerignore`, `.gitattributes` | Exclusão de binários e resultados novos; preservação dos hashes dos CSV. |

Os identificadores internos são mantidos no código para rastreabilidade: M0B = RF-Estatístico; M1 = MLP; M2 = CNN; M4 = AE-CNN. M0A (RF-Espectral) e M3 (CNN regularizada) correspondem aos modelos adicionais avaliados na investigação original e não são apresentados no artigo final. Por padrão, a interface executa somente os quatro modelos do artigo. A opção `--modelos todos` reproduz os seis candidatos originais.

## 2. Dados: obtenção e localização

Origem: GENESYS Lab, Northeastern University — conjunto de dados CBRS, disponível em <https://genesys-lab.org/CBRS>. Consulte as condições de acesso e uso do repositório original. Referência científica do banco: DOI [10.1109/MCOM.002.2200682](https://doi.org/10.1109/MCOM.002.2200682), também citada no artigo.

Prepare uma pasta local `dados/` dentro de `codigo/`. Baixe o conjunto público e descompacte os arquivos SigMF da distribuição IEEE_UPLOAD, conservando os nomes e hierarquia originais:

```text
codigo/
  dados/
    IEEE_UPLOAD/
      5M/    *.sigmf-meta, *.sigmf-data
      10M/   *.sigmf-meta, *.sigmf-data
      15M/   *.sigmf-meta, *.sigmf-data
      20M/   *.sigmf-meta, *.sigmf-data
    processados/
      06E3_geracao_dataset_definitivo/
        X.npy       # gerado em preparar ou obtido separadamente
```

Os nomes de todas as 1.792 capturas empregadas na geração dos espectrogramas estão em `dados_referencia/06E2_particionamento_dataset/manifesto_dataset.csv` (coluna `arquivo`); o inventário contém as 1.920 capturas da distribuição. O arquivo processado X.npy é uma matriz NumPy float32 de dimensões (2240, 64, 2398), aproximadamente 1,38 GB (decimal). A curadoria exclui logicamente sete amostras de treino, mantendo os índices físicos do X e 2.233 exemplos utilizáveis. Não renumere, não reorganize e não substitua X por uma matriz cujas amostras estejam em outra ordem.

**Arquivo processado  X.npy:** Não integra o repositório GitHub devido ao seu volume. Pode ser gerado localmente a partir dos dados originais, conforme descrito na seção 4, ou disponibilizado separadamente pelo autor. Após sua obtenção, utilize a verificação de hashes para validar a integridade das amostras.

**Arquivos auxiliares de referência:** as pastas `dados_referencia/`e `resultados_referencia/`não integram o repositório GitHub. Deverão ser obtidas separadamente e extraídas diretamente na pasta `codigo/`, antes da construção da imagem docker e da execução dos procedimentos de reprodução. 

Não faça commit de `dados/`, checkpoints, arquivos I/Q ou novos resultados volumosos. As variáveis de ambiente opcionais `GENESYS_ROOT` e `GENESYS_PROCESSADOS` permitem indicar outros diretórios; se utilizar Docker, devem apontar para diretórios acessíveis **dentro do contêiner**.

## 3. Ambiente e construção da imagem Docker

Requer Docker Engine ou Docker Desktop em modo contêiner Linux. Execute os comandos de dentro de `TrabalhoFinal/ThalesRaia/codigo/`.

Linux/macOS (bash):

```bash
mkdir -p dados 06_Resultados
docker build -t cpe727-thalesraia .
docker run --rm -v "$(pwd)/dados:/app/dados" -v "$(pwd)/06_Resultados:/app/06_Resultados" cpe727-thalesraia python reproduzir.py smoke
```

Windows (PowerShell):

```powershell
New-Item -ItemType Directory -Force dados, 06_Resultados | Out-Null
docker build -t cpe727-thalesraia .
docker run --rm -v "${PWD}/dados:/app/dados" -v "${PWD}/06_Resultados:/app/06_Resultados" cpe727-thalesraia python reproduzir.py smoke
```

O teste `smoke` conferirá os manifestos e executará as arquiteturas e o treinamento breve apenas com tensores sintéticos. Não acessa capturas reais. O Dockerfile usa Python 3.12 e PyTorch CPU; GPU não é necessária. As dependências diretas estão fixadas no `requirements.txt` e as sementes utilizadas nos experimentos são 42, 43, 44, 45 e 46. A imagem é configurada para execução sem interface gráfica.

Para execução nativa fora do Docker, também é possível usar um ambiente Python 3.12:

```bash
python -m venv .venv
# Ativar: source .venv/bin/activate (Linux/macOS)
# Ativar: .venv\Scripts\Activate.ps1 (Windows PowerShell)
python -m pip install -r requirements.txt
python reproduzir.py smoke
```

**Nota de ambiente:** as versões diretas foram fixadas para um ambiente portável novo; não foi preservado um lockfile completo do ambiente Windows original. A geração original registrou NumPy 2.4.6. Diferenças entre versões, sistemas e bibliotecas numéricas podem afetar valores de ponto flutuante e tempos. As verificações por hash e os resultados arquivados permitem detectar divergências. A imagem Docker foi construída e validada em Windows com WSL 2. A reprodução integral com I/Q ainda não foi executada dentro do Docker.

## 4. Execução completa (gerar, treinar, avaliar)

Os comandos abaixo usam bash. No PowerShell, substitua `$(pwd)` por `${PWD}` nos dois volumes. Para executar nativamente, use somente o trecho a partir de `python reproduzir.py`.

### 4.1 Preparação do conjunto de dados

Use o manifesto original incluído para preservar a seleção e as partições. Não é necessário repetir os pilotos exploratórios para treinar os modelos.

```bash
docker run --rm -v "$(pwd)/dados:/app/dados" -v "$(pwd)/06_Resultados:/app/06_Resultados" cpe727-thalesraia python reproduzir.py preparar
```

A etapa gera X.npy e os metadados de processamento, verifica a integridade e compara os hashes das amostras com a referência original. O script permite retomada após interrupção, desde que os parâmetros e arquivos não tenham mudado. O procedimento parte da distribuição real; não substitui I/Q por dados sintéticos. A frequência de amostragem usada (30,72 MHz) e a frequência central (3,6 GHz) são as inferidas/adotadas no artigo.

Se obtiver o X.npy original separadamente, **dispense** o comando preparar e execute:

```bash
docker run --rm -v "$(pwd)/dados:/app/dados" -v "$(pwd)/06_Resultados:/app/06_Resultados" cpe727-thalesraia python reproduzir.py verificar --hashes
```

Na regeneração, é possível que diferenças numéricas causem hashes distintos dos originais; a interface verifica a consistência com o manifesto local recém-gerado e informa quantos hashes correspondem à referência. Documente divergências. Um X externo sem manifesto local precisa corresponder à referência por completo.

### 4.2 Treinamento

```bash
docker run --rm -v "$(pwd)/dados:/app/dados" -v "$(pwd)/06_Resultados:/app/06_Resultados" cpe727-thalesraia python reproduzir.py treinar todos
```

Em vez de `todos`, use `E1`, `E2` ou `E3` para rodar separadamente. A fase de treino tem acesso a treino e validação, não alimenta os classificadores com o teste. Confira `resumo_treino.json` com `status: OK` em cada execução antes da avaliação. Os checkpoints gerados são locais e não participam do repositório.

- E1: condições de aquisição conhecidas; 1.593 exemplos de treino, 320 de validação e 320 de teste.
- E2.1 e E2.2: treina em uma condição de SINR e avalia na outra, e vice-versa; testes alvo e de referência com 160 exemplos cada.
- E3: 8, 16, 40, 80, 160 e 312 exemplos rotulados por classe; validação e teste fixos. O AE é pré-treinado uma vez por semente em 1.593 exemplos de treino sem rótulos e reutilizado nos seis níveis.
- RF-Estatístico: 200 árvores, 11 características; redes: Adam, taxa 0,001, lote 8, máximo 30 épocas, paciência 5, entropia cruzada. AE: 15 épocas, MSE.

### 4.3 Avaliação

Após congelar os modelos/hiperparâmetros e revisar as saídas de treino:

```bash
docker run --rm -v "$(pwd)/dados:/app/dados" -v "$(pwd)/06_Resultados:/app/06_Resultados" cpe727-thalesraia python reproduzir.py avaliar todos
```

A configuração e os hashes dos checkpoints são conferidos antes de avaliar. Para a investigação de seis modelos, adicione `--modelos todos` tanto no treino como na avaliação. Não misture resultados de quatro e seis modelos no mesmo volume: preserve/renomeie a pasta de saída de uma execução antes de iniciar a outra.

### 4.4 Figuras e tabelas

Para reproduzir as principais figuras e tabelas dos experimentos **sem baixar dados nem treinar**:

```bash
docker run --rm -v "$(pwd)/06_Resultados:/app/06_Resultados" cpe727-thalesraia python reproduzir.py figuras --fonte referencia
```

Para gerar as mesmas visualizações a partir dos resultados da nova execução (todos os experimentos devem estar concluídos):

```bash
docker run --rm -v "$(pwd)/06_Resultados:/app/06_Resultados" cpe727-thalesraia python reproduzir.py figuras --fonte execucao
```

O gerador produz gráficos em PNG e PDF e tabelas em CSV para E1, E2, E3, matriz de confusão E1 e E3 com 8 exemplos por classe, métricas (acurácia, acurácia balanceada e macro-F1), hiperparâmetros, diferença alvo–referência, tempos e loss de E1. A faixa sombreada de loss mostra média ± desvio-padrão das sementes disponíveis por época; as execuções interrompidas por early stopping não são extrapoladas. Os valores das métricas nos CSV são frações (0 a 1), exceto diferença em pontos percentuais e tempos em segundos. O estilo gráfico é uma regeneração a partir dos valores, não uma cópia pixel a pixel das figuras do PDF. As imagens metodológicas arquivadas são copiadas apenas ao usar a fonte referência, e identificadas como tais.

### 4.5 Etapas exploratórias e auditoria

As etapas de investigação são entregues também como fontes, para transparência e exame da metodologia, mas não são pré-requisitos do fluxo final porque os manifestos definitivos congelados já estão incluídos. Em ambiente nativo, a partir de `codigo/` (ou dentro de um contêiner com os volumes montados), execute, quando desejar reconstruir os pilotos, na ordem abaixo:

```bash
python 02_Investigacao_Rotulos/04G1_validacao_multibanda.py
python 02_Investigacao_Rotulos/04G2_padronizacao_representacao.py
python 02_Investigacao_Rotulos/04G3_validacao_artefatos.py
python 02_Investigacao_Rotulos/04G4_normalizacao_artefatos.py
python 03_Preparacao_Dataset/06A_preparacao_lote_piloto.py
python 03_Preparacao_Dataset/06B_validacao_preservacao_sinais.py
python 03_Preparacao_Dataset/06C_reducao_dimensional.py
python 03_Preparacao_Dataset/06C2_reducao_assimetrica.py
python 03_Preparacao_Dataset/06D_validacao_final_controles_negativos.py
```

Esses scripts produzem figuras, tabelas e diagnósticos da metodologia em `06_Resultados/`. Os scripts numerados 01–04F2 documentam análises exploratórias anteriores; não são necessários para os experimentos finais. O código de inventário e particionamento (06E1/06E2) registra como o manifesto foi construído. O particionamento recalculado a partir do inventário arquivado foi conferido com os índices, IDs, conjuntos e blocos originais.

Depois de gerar X.npy por `preparar`, podem ser executadas a auditoria (06E4) e a triagem (06E5 e 06E6) a partir dos seus relatórios de geração. A etapa 06E7 documenta a curadoria lógica, dependente da inspeção manual dos oito exemplos sinalizados. Não automatize a decisão visual: utilize `dados_referencia/06E6_triagem_rotulos/revisao_manual.csv` e `dados_referencia/06E7_consolidacao_dataset/decisoes_curadoria.csv` para rastrear a decisão original. O fluxo final utiliza os manifestos D1 congelados, conferidos pelo hash original, independentemente das etapas exploratórias.

Os scripts 07A–07G documentam a validação do ambiente, carregador, arquiteturas, funções de treino e controles preliminares; podem ser executados individualmente. 07A e 07B requerem X; 07C e 07D usam tensores sintéticos; 07E, 07F e 07G usam o D1. Os experimentos propriamente ditos são chamados pela interface `reproduzir.py`.

## 5. Requisitos de hardware e duração

- CPU de 4 núcleos lógicos ou mais; 8 GB de RAM como ponto de partida e 16 GB recomendados, principalmente se executar também os pilotos metodológicos. As redes são executadas em CPU; GPU não é necessária.
- Reserve no mínimo 25 GB livres para as capturas da seleção e X.npy, além de espaço para o restante da distribuição baixada, imagem Docker, checkpoints e saídas. O volume completo poderá precisar consideravelmente mais espaço.
- Figuras a partir da referência: segundos a poucos minutos. A geração dos 2.240 espectrogramas e o treinamento integral podem levar várias horas, dependendo de hardware e armazenamento. No ambiente original, E3 somou cerca de 6.158 s de treinamento supervisionado dos quatro modelos, mais 2.193 s de pré-treino do AE. São valores de referência, não previsão de execução Docker; tempos de inferência não incluem processamento I/Q.

## 6. Resultados esperados

Novos resultados são gravados no volume local `06_Resultados/`:

| Subpasta | Conteúdo |
|---|---|
| `06E3_geracao_dataset_definitivo/` | Manifesto gerado, progresso, resumo e parâmetros. |
| `08A_experimento_E1/` | Históricos, modelos, métricas e predições por semente, resumo de treino e teste. |
| `08B_experimento_E2/E2_1/`, `E2_2/` | Resultados em condições alvo e de referência. |
| `08C_experimento_E3/` | Pré-treino AE, execuções por nível de amostras, resultados agregados. |
| `figuras_referencia/`, `figuras_execucao/` | Figuras PDF/PNG e tabelas CSV correspondentes. |

A referência arquivada apresenta (acurácia balanceada média, cinco sementes):

| Modelo | E1 | E3 (8 rótulos/classe) |
|---|---:|---:|
| RF-Estatístico | 100,000% | 99,750% |
| MLP | 100,000% | 97,812% |
| CNN | 99,938% | 98,062% |
| AE-CNN | 99,812% | 96,625% |

Em E2, RF-Estatístico perde 19,375 e 20,000 pontos percentuais no teste alvo em relação ao teste de referência; as redes mantêm desempenho elevado. Consulte o artigo para os demais resultados e suas limitações. Resultados próximos de 100% são específicos às condições, classes, pré-processamento e partições do estudo, não garantem desempenho em outra base ou aquisição independente.

Após a obtenção e a extração dos arquivos auxiliares de referência, a integridade dos 11 manifestos de curadoria e das 3 fontes originais pode ser confirmada sem a necessidade de baixar os dados brutos de RF:

```bash
docker run --rm cpe727-thalesraia python reproduzir.py verificar --somente-manifestos
```

Os relatórios de referência são mantidos separados das novas execuções para evitar confusão. Não se afirma equivalência binária de modelos treinados novamente em plataformas distintas. O teste de integridade dos manifestos, o particionamento e a geração dos gráficos a partir dos relatórios de referência foram verificados na preparação deste pacote; a construção Docker, as operações do PyTorch com dados sintéticos e a geração de figuras foram testadas com sucesso; a reprodução integral com dados brutos permanece pendente.

