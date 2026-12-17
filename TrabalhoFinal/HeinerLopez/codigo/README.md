<div align="center">

# 🐳 Código do artigo — Classificação binária de lesões de pele

**Comparação de LeNet-5, CNN, ResNet50, ViT-B/16 e ViT-B/32 no dataset HAM10000, reprodutível em um contêiner Docker com GPU**

![Docker](https://img.shields.io/badge/Docker-NVIDIA%20GPU-2496ED?logo=docker&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0%2Bcu124-EE4C2C?logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/timm-1.0.29-8A2BE2)

</div>

---

## Índice

1. [Descrição](#1-descrição)
2. [Organização dos arquivos](#2-organização-dos-arquivos)
3. [Dados](#3-dados)
4. [Construção da imagem Docker](#4-construção-da-imagem-docker)
5. [Execução](#5-execução)
6. [Requisitos de hardware](#6-requisitos-de-hardware)
7. [Resultados esperados](#7-resultados-esperados)
8. [Observações e cuidados](#8-observações-e-cuidados)

---

## 1. Descrição

Este diretório contém o código usado no artigo **"Classificação binária de imagens de lesões de pele: Comparação de modelos LeNet-5, CNN, ResNet50 e Vision Transformer em Dataset HAM10000"** (PEE/COPPE-UFRJ, disciplina CPE727 — Aprendizado Profundo).

O artigo compara cinco modelos na decisão **benigna (BEN) × maligna (MAL)**, **sem data augmentation**:

| Modelo | Origem dos pesos |
|---|---|
| LeNet-5 (linha de base) | treinado do zero |
| CNN (2 convoluções 3×3) | treinado do zero |
| ResNet50 | pré-treinado (ImageNet, via `timm`) |
| ViT-B/16 | pré-treinado (ImageNet, via `timm`) |
| ViT-B/32 | pré-treinado (ImageNet, via `timm`) |

**O que o código faz, e onde isso aparece no artigo**

- Treina cada modelo com **validação cruzada estratificada de 5 folds**, em três experimentos: **E1** (sem ponderação de classe), **E2** (entropia cruzada ponderada, pesos [1,0; 4,12]) e **E3** (E2 com limiar de decisão ajustado pelo índice de Youden em predições *out-of-fold*).
- Avalia cada modelo **uma única vez** no conjunto de teste independente (1.512 imagens).
- Compara os modelos com **Friedman + Nemenyi** (validação cruzada), **McNemar + Holm** e **intervalos de confiança por bootstrap** (teste).
- Gera os mapas **Grad-CAM** e mede custo computacional e tempo de inferência.

O contêiner reproduz o ambiente `ufrj312_gpu` do artigo (Python 3.12, PyTorch 2.6.0 + CUDA 12.4, timm 1.0.29) e **não depende de nenhum diretório de usuário**: os caminhos fixos dos scripts são substituídos dentro da imagem durante a construção, sem modificar os arquivos originais.

---

## 2. Organização dos arquivos

### Neste diretório (`codigo/`)

| Arquivo | Função | Gera / Seção do artigo |
|---|---|---|
| `Dockerfile` | Define a imagem: Python 3.12, dependências, pesos pré-treinados e ajuste dos caminhos | — |
| `requirements.txt` | Versões exatas das bibliotecas (Tabelas X e XI do artigo) | — |
| `run.sh` | Executa os scripts em sequência, ou somente os indicados | — |
| `modelo_cnn.py` | Treina e avalia a **CNN** e a **LeNet-5** (E1, E2 e E3) | Tabelas XXI a XXIV |
| `modelo_transformer.py` | Treina e avalia **ResNet50**, **ViT-B/32** e **ViT-B/16** (E1, E2 e E3) | Tabelas XXI a XXIV |
| `comparar_modelos.py` | Friedman + Nemenyi, McNemar + Holm, bootstrap, comparação com a linha de base e figuras comparativas | Tabelas XXI a XXV; Figs. 12 a 15 |
| `gradcam.py` | Mapas Grad-CAM dos cinco modelos sobre as mesmas 8 imagens do teste | Fig. 16 e Tabela XXVI |
| `benchmark_inferencia.py` | Tempo de inferência (fp32 e fp16; lote 128 e lote 1) | Tabela XXIV |
| `preprocessar_imagens_v3.py` | Preparação das imagens: recorte central 448×448 e redução para 224×224 (Lanczos) | Seção de pré-processamento |

> Os scripts `.py` são os originais. O `Dockerfile` apenas troca os caminhos fixos por `/data/imagens` e `/work/...` na cópia que fica dentro da imagem.

### Ordem de execução dentro do contêiner

| # | Script | Lê | Gera |
|---|---|---|---|
| 1 | `modelo_cnn.py` | `train/`, `test/` | `folds.pkl`, `cnn_*` e `LeNet-5_*` (JSON, resumo), modelos finais, gráficos |
| 2 | `modelo_transformer.py` | `train/`, `test/`, `folds.pkl` | `ResNet50_*`, `ViT-32_*`, `ViT-16_*`, modelos finais, gráficos |
| 3 | `comparar_modelos.py` | `*_resultados.json` | testes estatísticos e gráficos comparativos |
| 4 | `gradcam.py` | `test/`, modelos finais | mapas Grad-CAM |
| 5 | `benchmark_inferencia.py` | — | `benchmark_inferencia.txt` |

O benchmark roda por último e sozinho, para que outros processos não distorçam os tempos medidos.

### Diretórios do computador (host) e dentro do contêiner

| Host | Contêiner | Modo | Conteúdo |
|---|---|---|---|
| `codigo/` (este diretório) | `/app` | — | Arquivos de construção |
| `dados/imagens/` | `/data/imagens` | somente leitura | Imagens já preparadas (`train/` e `test/`) |
| `saida/` | `/work` | leitura e escrita | Resultados, modelos e gráficos |

Os nomes `dados/` e `saida/` são sugestões: qualquer caminho serve. Uma opção para instalação compartilhada, fora de qualquer `/home`, está na [seção 8](#instalação-compartilhada-opcional).

---

## 3. Dados

> ⚠️ **As imagens não fazem parte do repositório.** Elas são grandes e têm licença própria; baixe-as das fontes oficiais abaixo. Mantenha `dados/` e `saida/` fora do controle de versão (ver [`.gitignore`](#gitignore-sugerido)).

### 3.1 De onde vêm

| Conjunto | Fonte | Tamanho |
|---|---|---|
| **Treino** (HAM10000) | Desafio **ISIC 2018, Task 3**: <https://challenge.isic-archive.com/data/#2018> (imagens de treino e `GroundTruth.csv`). O HAM10000 também está no Harvard Dataverse, [doi:10.7910/DVN/DBW86T](https://doi.org/10.7910/DVN/DBW86T). | 10.015 imagens, 7 classes |
| **Teste** (independente) | Mesmo desafio, imagens de teste e `GroundTruth.csv` da Task 3 | 1.512 imagens, 7 classes |

Referência do dataset: P. Tschandl, C. Rosendahl e H. Kittler, *The HAM10000 dataset…*, **Sci. Data**, vol. 5, 180161, 2018, [doi:10.1038/sdata.2018.161](https://doi.org/10.1038/sdata.2018.161).

### 3.2 Como prepará-los

As sete classes são agrupadas em duas: **MAL = MEL, BCC e AKIEC**; **BEN = NV, BKL, DF e VASC**. Cada imagem passa por duas etapas:

1. **Recorte central** de 600×450 para **448×448** (76 pixels removidos de cada lado horizontal).
2. **Redução** para **224×224** com interpolação **Lanczos**, salva em JPEG com `quality=100` e `subsampling=0`.

O arquivo `preprocessar_imagens_v3.py` contém as duas funções (`center_crop` e `resize_image`). Ele tem caminhos fixos no início do arquivo (`DIRETORIO_BASE` etc.): **ajuste-os** para a sua máquina e execute o recorte e depois a redução.

Para separar em `BEN`/`MAL` a partir do `GroundTruth.csv` (colunas `image,MEL,NV,BCC,AKIEC,BKL,DF,VASC`):

```python
import pandas as pd
df = pd.read_csv("ISIC2018_Task3_Training_GroundTruth.csv")
df["classe"] = df[["MEL", "BCC", "AKIEC"]].max(axis=1).map({1.0: "MAL", 0.0: "BEN"})
# copie cada imagem ISIC_xxxxxxx.jpg para dados/imagens/train/<classe>/
```

Repita para o conjunto de teste, gravando em `dados/imagens/test/<classe>/`.

**Duplicatas.** No treino há **2 pares de imagens idênticas** (ambos de classe BEN), detectados pelo hash MD5 do arquivo. Mantenha **uma** imagem de cada par: o treino passa de 10.015 para **10.013** imagens (BEN 8.061 → 8.059). O teste não tem duplicatas e não coincide com nenhuma imagem do treino.

### 3.3 Onde colocar

Estrutura `ImageFolder` em `dados/imagens/`:

```text
dados/imagens/
├── train/            # 10.013 imagens (BEN 8.059 · MAL 1.954)
│   ├── BEN/
│   └── MAL/
└── test/             # 1.512 imagens (BEN 1.205 · MAL 307)
    ├── BEN/
    └── MAL/
```

Os nomes `BEN` e `MAL` importam: o `ImageFolder` os ordena alfabeticamente, então **BEN = 0** e **MAL = 1**. O `run.sh` aborta se `train/` ou `test/` não existirem.

Confira as contagens antes de executar:

```bash
for c in train/BEN train/MAL test/BEN test/MAL; do echo "$c: $(ls dados/imagens/$c | wc -l)"; done
# esperado: 8059, 1954, 1205, 307
```

---

## 4. Construção da imagem Docker

**Pré-requisitos:** Ubuntu com Docker, driver NVIDIA e **NVIDIA Container Toolkit** (ver [`docker_installation.txt`](docker_installation.txt)). Teste a GPU no contêiner:

```bash
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

**Construir** (dentro de `codigo/`):

```bash
docker build -t ufrj-dl .
```

A construção:

- instala as dependências com as versões exatas de `requirements.txt`;
- **para** se alguma biblioteca não puder ser importada (sem `statsmodels` ou `scikit-posthocs`, o `comparar_modelos.py` rodaria sem erro, mas omitiria McNemar e Nemenyi);
- baixa os pesos pré-treinados (ResNet50, ViT-B/16, ViT-B/32), por isso **precisa de internet somente nesta etapa**;
- troca os caminhos fixos dos scripts e falha se restar alguma referência a um diretório de usuário.

---

## 5. Execução

Variáveis para os caminhos (ajuste-as):

```bash
export DADOS=$PWD/dados/imagens     # pasta com train/ e test/
export SAIDA=$PWD/saida             # onde os resultados serão gravados
mkdir -p "$SAIDA"
```

### Pipeline completo (treinar, avaliar, comparar, Grad-CAM e benchmark)

```bash
docker run --rm --gpus all --shm-size=8g \
  -v "$DADOS":/data/imagens:ro \
  -v "$SAIDA":/work \
  ufrj-dl
```

O pipeline completo leva **horas** (ver [seção 6](#6-requisitos-de-hardware)). Para não depender do terminal aberto, use `-d` ou `tmux`.

### Por etapa

Acrescente o nome do script no final do comando:

| Objetivo | Script | Observação |
|---|---|---|
| **Treinar e avaliar** CNN e LeNet-5 | `modelo_cnn.py` | cria `folds.pkl` na primeira execução |
| **Treinar e avaliar** ResNet50 e ViT | `modelo_transformer.py` | reaproveita os mesmos folds |
| **Tabelas e figuras estatísticas** | `comparar_modelos.py` | exige os 5 `*_resultados.json`; não treina |
| **Figura do Grad-CAM** | `gradcam.py` | exige os modelos finais já salvos |
| **Custo e tempo de inferência** | `benchmark_inferencia.py` | com a GPU livre |

Exemplo:

```bash
docker run --rm --gpus all --shm-size=8g \
  -v "$DADOS":/data/imagens:ro -v "$SAIDA":/work \
  ufrj-dl comparar_modelos.py
```

Vários scripts em sequência: `ufrj-dl modelo_cnn.py comparar_modelos.py`.

---

## 6. Requisitos de hardware

| Recurso | Requisito |
|---|---|
| **GPU** | **Obrigatória.** NVIDIA com driver compatível com CUDA 12.4 (≥ 550). **≥ 16 GB de VRAM recomendados**: o artigo usou uma Quadro RTX 5000 (16 GB), e o pico de treino do ViT-B/16 é de **12,6 GB** (lote 128, precisão mista). Com menos VRAM seria preciso reduzir `BATCH_SIZE`, o que altera o protocolo e os resultados. |
| **CPU / RAM** | O artigo usou Intel Core i9-10885H e 64 GB. Recomendados ≥ 16 GB de RAM (4 processos de leitura de dados e `--shm-size=8g`). |
| **Disco** | Da ordem de 10 GB para a imagem Docker (estimativa) e alguns GB para as imagens e as saídas. `modelos/` é a pasta que mais cresce (cada ViT tem cerca de 330 MB por experimento). |
| **Rede** | Só durante o `docker build`, para baixar bibliotecas e pesos pré-treinados. |
| **Sistema** | Ubuntu 22.04 (testado no artigo), Docker e NVIDIA Container Toolkit. |

### Tempo aproximado

Medições do artigo na Quadro RTX 5000 (Tabela XXIV) e uma **estimativa** do treinamento (validação cruzada 5 folds com E1 e E2, mais os modelos finais):

| Modelo | Tempo por época (s) | Épocas finais E1 / E2 | Estimativa de treino |
|---|---|---|---|
| LeNet-5 | 6,0 | 14 / 10 | ≈ 12 min |
| CNN | 6,7 | 21 / 12 | ≈ 18 min |
| ResNet50 | 27,0 | 7 / 9 | ≈ 36 min |
| ViT-B/16 | 52,5 | 8 / 9 | ≈ 75 min |
| ViT-B/32 | 16,2 | 7 / 7 | ≈ 19 min |
| **Total** | | | **≈ 3 h** |

> A estimativa é calculada a partir dos tempos por época e das épocas finais do artigo, **não** de uma execução completa medida. O número de épocas muda de uma execução para outra (parada antecipada). `comparar_modelos.py`, `gradcam.py` e `benchmark_inferencia.py` levam alguns minutos cada.

---

## 7. Resultados esperados

### Onde ficam os resultados

Tudo é gravado em `saida/` (em `/work` no contêiner). Os scripts criam as subpastas sozinhos:

```text
saida/
├── resultados/                    # gerados pelos treinamentos e pela comparação
│   ├── folds.pkl                  # partição dos 5 folds (semente 42), reaproveitada por todos os modelos
│   ├── <modelo>_resultados.json   # métricas, CV, teste, y_true/y_pred/y_prob
│   ├── <modelo>_resumo.txt
│   ├── analise_variancia.txt
│   ├── friedman_nemenyi.txt
│   ├── mcnemar.txt
│   ├── bootstrap_ic.txt
│   └── comparacao_baseline.txt
├── modelos/
│   ├── finais/                    # <nome>_E1.pth e <nome>_E2.pth (usados pelo Grad-CAM)
│   └── folds/                     # checkpoints temporários da validação cruzada
├── graficas/
│   ├── <modelo>_curva_aprendizado.png, _matriz_confusao.png, _roc.png, _pr.png
│   ├── comparativos/              # ROC e PR sobrepostas, boxplot, calibração, matrizes lado a lado, etc.
│   └── gradcam/                   # mapas Grad-CAM e a lista de imagens usadas
└── benchmark_inferencia.txt       # tempos de inferência
```

### Correspondência com o artigo

| No artigo | Arquivo gerado |
|---|---|
| Tabela XXI (desempenho no teste, E2) | `<modelo>_resumo.txt` (linha `[Teste E2]`) e `bootstrap_ic.txt` |
| Tabela XXII (validação cruzada, E2) | `analise_variancia.txt` |
| Tabela XXIII (limiar de Youden, E3) | `<modelo>_resumo.txt` (linha `[Teste E3]`) |
| Tabela XXIV (custo e épocas) | `<modelo>_resumo.txt` e `benchmark_inferencia.txt` |
| Tabela XXV (McNemar com Holm) | `mcnemar.txt` |
| Friedman, Nemenyi e comparação com a LeNet-5 | `friedman_nemenyi.txt`, `comparacao_baseline.txt` |
| Fig. 12 (variabilidade entre folds) | `graficas/comparativos/boxplot_folds.png` |
| Fig. 13 (efeito da ponderação, E1 × E2) | `graficas/comparativos/barras_e1_vs_e2.png` |
| Fig. 14 (matrizes de confusão) | `graficas/comparativos/matrizes_confusao_grade_e1_e2.png` |
| Fig. 15 (curvas ROC e PR) | `graficas/comparativos/roc_sobrepostas.png` e `pr_sobrepostas.png` |
| Fig. 16 e Tabela XXVI (Grad-CAM) | `graficas/gradcam/` |

### Valores de referência (teste, E2, limiar 0,5)

| Modelo | Recall | Precisão | F1 (IC 95%) | AUC-PR | AUC-ROC | MCC |
|---|---|---|---|---|---|---|
| LeNet-5 | 0,834 | 0,315 | 0,457 [0,420; 0,492] | 0,423 | 0,762 | 0,300 |
| CNN | 0,811 | 0,368 | 0,507 [0,468; 0,544] | 0,496 | 0,805 | 0,370 |
| ResNet50 | 0,678 | 0,710 | 0,693 [0,649; 0,734] | 0,751 | 0,894 | 0,618 |
| ViT-B/16 | 0,700 | 0,739 | 0,719 [0,676; 0,759] | 0,772 | 0,932 | 0,650 |
| ViT-B/32 | 0,730 | 0,732 | **0,731** [0,690; 0,769] | 0,778 | 0,929 | 0,662 |

**Conclusões que devem se repetir**

- Os três modelos **pré-treinados** superam a LeNet-5 e a CNN em F1, precisão, MCC, AUC-PR e AUC-ROC.
- A LeNet-5 e a CNN têm o **maior recall**, à custa de muitos falsos positivos (especificidade 0,538 e 0,646).
- **McNemar com Holm:** LeNet-5 e CNN diferem de todos os demais (p-Holm < 10⁻⁶); entre ResNet50, ViT-B/16 e ViT-B/32 **não há diferença detectável** (p-Holm de 0,44 a 0,87).
- **Friedman** sobre o F1 dos 5 folds: χ²(4) = 19,04, p = 0,0008.
- **Sem ponderação (E1)**, a LeNet-5 classifica quase tudo como benigna (recall 0,003).
- O **ViT-B/32** iguala o F1 do ViT-B/16 com treino cerca de **3,2 vezes mais rápido**.

### Tolerância na reprodução

O treinamento **não fixa semente global**: só a partição dos folds (semente 42) e o bootstrap (semente 42) são fixos. Portanto:

- Nos modelos **pré-treinados**, espere variação de até cerca de **0,013** no F1 de teste.
- Nos modelos **treinados do zero**, a variação é maior (no retreino do artigo, a LeNet-5 foi de 0,457 para 0,497 e a CNN de 0,507 para 0,445) e a ordem entre eles pode se inverter.
- A **comparação estatística é determinista**: com os mesmos `*_resultados.json`, o `comparar_modelos.py` reproduz exatamente as tabelas de McNemar, Friedman e bootstrap.

---

## 8. Observações e cuidados

### Dono dos arquivos de saída

O contêiner roda como root, então os arquivos em `saida/` ficam com dono root. Para voltar a poder editá-los:

```bash
sudo chown -R $USER:$USER saida/
```

### Espaço em disco

Confira o espaço antes de começar: `df -h .`. As imagens e os modelos ocupam vários GB, e as figuras usam 600 dpi.

### Reaproveitamento e sobrescrita

- `<modelo>_resultados.json` e `folds.pkl` permitem rodar só `comparar_modelos.py` depois, **sem retreinar**. Não os apague se quiser refazer as comparações.
- Se executar o pipeline de novo sobre a mesma `saida/`, os scripts **sobrescrevem** os arquivos com o mesmo nome. Para guardar uma execução, copie ou renomeie a pasta antes.

### Instalação compartilhada (opcional)

Para um servidor ou computador usado por várias pessoas, em vez de pastas dentro de um `/home`:

```bash
sudo mkdir -p /opt/ufrj-dl /srv/ufrj-dl/imagens /srv/ufrj-dl/saida
sudo groupadd -f ufrj
sudo usermod -aG ufrj $USER          # vale após abrir uma nova sessão
sudo chgrp -R ufrj /opt/ufrj-dl /srv/ufrj-dl
sudo chmod -R 2775 /opt/ufrj-dl /srv/ufrj-dl
```

Copie o conteúdo de `codigo/` para `/opt/ufrj-dl`, as imagens para `/srv/ufrj-dl/imagens`, e execute:

```bash
cd /opt/ufrj-dl && sudo chmod +x run.sh && docker build -t ufrj-dl .

docker run --rm --gpus all --shm-size=8g \
  -v /srv/ufrj-dl/imagens:/data/imagens:ro \
  -v /srv/ufrj-dl/saida:/work \
  ufrj-dl
```

### `.gitignore` sugerido

```gitignore
dados/
saida/
*.pth
*.pkl
```

### Limitações herdadas do artigo

Dataset único, sem data augmentation (os resultados são um limite inferior), uma execução por configuração sem semente global, folds sem agrupamento por lesão (26,2% das lesões têm mais de uma imagem, então a validação cruzada pode ser otimista; o teste é independente) e comparação que mistura arquitetura e pré-treinamento.
