# DeepLearning2026-3: Previsão de Eficiência Politrópica em Compressores Industriais com Deep Learning

Este repositório contém um ecossistema completo para **Análise Exploratória de Dados (EDA)**, um **Pipeline Modular de Deep Learning** em **PyTorch puro**, ambiente containerizado via **Docker (GPU/CPU)** e **documentação científica em LaTeX** para modelagem e previsão de séries temporais multivariadas de sensores reais de um compressor centrífugo industrial (`data/compressor.csv`, extraído da plataforma **Cognite Data Fusion**).

O estudo compara quatro arquiteturas principais — **MLP - Baseline**, **GRU - Padrão (sem regularização)**, **GRU com Regularização** e o modelo híbrido **CNN1D + GRU** (além de suporte legado à **LSTM**) — sob protocolo estrito de **Validação Cruzada Temporal (`TimeSeriesSplit`, 5 folds)** com **zero *data leakage***, avaliação em partição cega de **Teste Holdout (15%)**, exportação pareada **1:1 (PDF + CSV)** e aceleração por GPU (**CUDA / NVIDIA GeForce RTX 3070 Ti**).

---

## Sumário

1. [Visão Geral do Problema e Dados](#1-visão-geral-do-problema-e-dados)
2. [Fundamentação Teórica](#2-fundamentação-teórica)
   - [2.1 Termodinâmica de Compressão Politrópica](#21-termodinâmica-de-compressão-politrópica)
   - [2.2 Amostragem em Historiadores Industriais e o Fenômeno Split-Row](#22-amostragem-em-historiadores-industriais-e-o-fenômeno-split-row)
   - [2.3 Prevenção Rigorosa de Data Leakage e TimeSeriesSplit](#23-prevenção-rigorosa-de-data-leakage-e-timeseriessplit)
   - [2.4 Arquiteturas Neurais Avaliadas](#24-arquiteturas-neurais-avaliadas)
3. [Estrutura do Repositório](#3-estrutura-do-repositório)
4. [Módulos do Pipeline](#4-módulos-do-pipeline)
5. [Instalação e Execução com Docker](#5-instalação-e-execução-com-docker)
   - [5.1 Ambiente Virtual Local (deep-venv)](#51-ambiente-virtual-local-deep-venv)
   - [5.2 Execução com Docker (GPU e CPU)](#52-execução-com-docker-gpu-e-cpu)
6. [Como Executar](#6-como-executar)
   - [6.1 Execução da Análise Exploratória (EDA via Script)](#61-execução-da-análise-exploratória-eda-via-script)
   - [6.2 Treinamento e Avaliação de Deep Learning (CLI)](#62-treinamento-e-avaliação-de-deep-learning-cli)
   - [6.3 Configuração via YAML](#63-configuração-via-yaml)
7. [Métricas de Desempenho e Avaliação](#7-métricas-de-desempenho-e-avaliação)
8. [Resultados, Artefatos e Documentação](#8-resultados-artefatos-e-documentação)
   - [8.1 Artefatos da Análise Exploratória (results/eda/)](#81-artefatos-da-análise-exploratória-resultseda)
   - [8.2 Resultados Experimentais e Artefatos do Pipeline](#82-resultados-experimentais-e-artefatos-do-pipeline)
   - [8.3 Documentação LaTeX (docs/)](#83-documentação-latex-docs)

---

## 1. Visão Geral do Problema e Dados

O arquivo [`data/compressor.csv`](data/compressor.csv) (110,8 MB) reúne leituras reais da plataforma **Cognite Data Fusion** coletadas entre **2019-09-01 03:00:16 e 2020-03-01 02:59:52** (182 dias de operação contínua, totalizando **547.508 registros $\times$ 12 colunas** a uma frequência nominal de 1 amostra a cada 30 segundos), referentes ao **1º Estágio de Compressão (CBM — *Condition-Based Monitoring*)**.

A tarefa consiste em prever o próximo passo (**horizonte = 1**, equivalente a **5 minutos à frente** após reamostragem causal em grade de `5min`) da variável alvo **Eficiência Politrópica Real** (`act_poly_eff` / `PH (CBM) 1st Stage ActCompr Poly Eff`, em %), utilizando uma janela deslizante de **4 horas** (`lookback = 48`) composta pelas 12 variáveis CBM abaixo:

| Família Física | Série *Actual* | Série *Expected* | Série *Deviation* | Unidade / Descrição |
| :--- | :--- | :--- | :--- | :--- |
| **Razão de Pressão ($r_p$)** | `act_press_ratio` | `exp_press_ratio` | `press_rat_dev` | Razão $P_{\text{descarga}} / P_{\text{sucção}}$ |
| **Head Politrópico ($H_p$)** | `act_poly_head` | `exp_poly_head` | `poly_head_dev` | Energia específica transferida ao fluido ($\text{kJ/kg}$) |
| **Potência de Eixo ($W_s$)** | `act_shaft_power` | `exp_shaft_power` | `shaft_pwr_dev` | Potência consumida no eixo ($\text{kW}$) |
| **Eficiência Politrópica ($\eta_p$)** | **`act_poly_eff` (Alvo)** | `exp_poly_eff` | `poly_eff_dev`* | Rendimento termodinâmico da compressão ($\%$) |

> \* **Reconstrução Analítica:** No arquivo bruto, a coluna `PH (CBM) 1st Stage Poly Eff Dev` (`poly_eff_dev_raw`) encontrava-se 100% nula ao longo de toda a série. Como comprovado pela auditoria em [`eda/analise_compressor.ipynb`](eda/analise_compressor.ipynb), o desvio relativo é idêntico à fórmula termodinâmica ($R^2 > 0{,}9999$), sendo reconstruído deterministicamente em tempo $t$ a partir de `act_poly_eff` e `exp_poly_eff`.

---

## 2. Fundamentação Teórica

### 2.1 Termodinâmica de Compressão Politrópica

Em compressores centrífugos industriais, a compressão do gás é modelada pelo processo politrópico:

$$P \cdot v^n = \text{constante}$$

A relação entre a razão de compressão $r_p = \frac{P_2}{P_1}$ e o Head Politrópico $H_p$ é dada por:

$$H_p = \frac{Z_{\text{med}} \cdot R \cdot T_1}{\frac{n-1}{n}} \left[ r_p^{\frac{n-1}{n}} - 1 \right]$$

A eficiência politrópica $\eta_p$ relaciona o trabalho politrópico útil ao consumo real no eixo ($W_s$):

$$\eta_p = \frac{\dot{m} \cdot H_p}{W_s}$$

O desvio percentual CBM entre o ponto medido e o esperado pelo modelo de projeto segue:

$$\text{Dev (\%)} = \frac{\text{Actual} - \text{Expected}}{\text{Expected}} \times 100$$

---

### 2.2 Amostragem em Historiadores Industriais e o Fenômeno *Split-Row*

1. **Assincronia de Varredura (*Split-Row Clock Skew*):** Grupos de tags chegam com diferença de 1 a 2 segundos (`28s + 2s = 30s`), gerando ~5,24% de registros alternados com aparência de valores ausentes. A agregação causal em grade uniforme de `5min` funde essas leituras e eleva a completude para **>99,8%**.
2. **Compressão por Zona Morta (*Deadband*):** Em paradas operacionais, quando as variáveis estabilizam em zero, o historiador estende o intervalo de gravação para 10 minutos (`600s`).

---

### 2.3 Prevenção Rigorosa de *Data Leakage* e `TimeSeriesSplit`

Para garantir avaliação estritamente causal em séries temporais contínuas, os **15% finais** da série são reservados desde o início como **Teste Holdout Cego** (7.764 janelas), enquanto os **85% iniciais** alimentam uma **Validação Cruzada Temporal (`TimeSeriesSplit`) com $K = 5$ folds expansivos**:

```text
Linha do Tempo (01/Set/2019 a 01/Mar/2020 — grade de 5 min)
Fold 1: [Treino k=1]──gap──[Val k=1]
Fold 2: [──────Treino k=2──────]──gap──[Val k=2]
Fold 3: [───────────Treino k=3───────────]──gap──[Val k=3]
Fold 4: [────────────────Treino k=4────────────────]──gap──[Val k=4]
Fold 5: [─────────────────────Treino k=5─────────────────────]──gap──[Val k=5]──gap──[TESTE HOLDOUT (15%)]
```

1. **Separação Cronológica Precoce:** A divisão ocorre **antes** de qualquer imputação ou normalização (sem *shuffling* nem *k-fold* aleatório).
2. **Isolamento de Scalers por Fold:** Em cada fold $k$, o `StandardScaler` executa `.fit()` **exclusivamente nas linhas do Treino $k$**, apenas aplicando `.transform()` na Validação $k$ e no Teste Holdout.
3. **Imputação Causal Limitada:** Lacunas residuais após o filtro físico recebem apenas *forward-fill* (`ffill`, máximo de `3` passos = `15 min`) isolado por partição. Janelas com `NaN` remanescente são descartadas.
4. **Embargo Temporal (*Split Gap*):** Uma barreira entre o fim do treino e o início da validação impede vazamento por autocorrelação na fronteira.
5. **Auditoria em Runtime:** [`TimeSeriesPreprocessor.verify_no_leakage`](ai/preprocessing/preprocessor.py) valida monotonicidade cronológica, interseção nula de timestamps e conformidade estatística dos scalers em cada fold.

---

### 2.4 Arquiteturas Neurais Avaliadas

Todas as arquiteturas recebem janelas multivariadas $\mathbf{X}_t \in \mathbb{R}^{48 \times 12}$ (últimas 4 horas) para prever o escalar $y_{t+1} \in \mathbb{R}$ (eficiência 5 min à frente):

| Modelo | Chave YAML | Parâmetros | Estrutura e Regularização |
| :--- | :--- | :---: | :--- |
| **MLP - Baseline** | `mlp_baseline` | `41.153` | Achata $48 \times 12 \to 576$; 2 camadas densas de 64 neurônios (`ReLU`); sem modelagem sequencial, sem `dropout` e `weight_decay = 0.0`. |
| **GRU - Padrão** | `gru_standard` | `40.001` | GRU pura de 2 camadas ($h = 64$); saída linear direta sobre o último estado oculto; sem `dropout`, sem `LayerNorm` e `weight_decay = 0.0`. |
| **GRU - Regularização** | `gru_regularized` | `42.241` | `input_dropout = 0.10`, GRU de 2 camadas ($h = 64$, `dropout = 0.25`), `LayerNorm`, cabeça MLP (`64 -> 32`, `LayerNorm`, `GELU`, `dropout = 0.125`) e `weight_decay = 5e-4`. |
| **CNN1D + GRU** | `cnn1d_gru` | `69.505` | 2 blocos convolucionais 1D **causais** (*left-replicate padding*, núcleos $k=5, 3$, `BatchNorm1d`, `GELU`) com **atalho residual** somando a entrada, seguidos por GRU 2 camadas ($h = 64$, `dropout = 0.20`), cabeça MLP e `weight_decay = 1e-4`. |
| **LSTM** *(legado)* | `lstm` | `~53k` | Suporte adicional em [`ai/models/lstm.py`](ai/models/lstm.py) via perfil dedicado ou `--model lstm`. |

#### Formulação Recorrente (GRU vs. LSTM)
Na **GRU** (*Gated Recurrent Unit*), o estado oculto $h_t$ unifica memória e saída com duas portas ($z_t$ de atualização e $r_t$ de reinício):

$$\begin{aligned}
z_t &= \sigma(W_z x_t + U_z h_{t-1} + b_z), &
r_t &= \sigma(W_r x_t + U_r h_{t-1} + b_r), \\
\tilde{h}_t &= \tanh(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h), &
h_t &= (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t
\end{aligned}$$

Na **LSTM** (*Long Short-Term Memory*), o estado de célula $c_t$ e o estado oculto $h_t$ são controlados por três portas ($f_t$, $i_t$, $o_t$):

$$\begin{aligned}
f_t &= \sigma(W_f x_t + U_f h_{t-1} + b_f), &
i_t &= \sigma(W_i x_t + U_i h_{t-1} + b_i), \\
\tilde{c}_t &= \tanh(W_c x_t + U_c h_{t-1} + b_c), &
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \\
o_t &= \sigma(W_o x_t + U_o h_{t-1} + b_o), &
h_t &= o_t \odot \tanh(c_t)
\end{aligned}$$

---

## 3. Estrutura do Repositório

```text
DeepLearning2026-3/
├── README.md                          # Documentação geral do repositório
├── requirements.txt                   # Dependências Python do projeto
├── Dockerfile                         # Imagem Docker configurável (GPU CUDA padrão ou CPU)
├── docker-compose.yml                 # Orquestração Docker (train, train-cpu, eda, jupyter)
├── .dockerignore                      # Exclusões do contexto de build Docker
├── run.py                             # Entrypoint CLI na raiz (delega para ai.run)
├── scripts/
│   └── run_eda.py                     # Script autônomo da EDA (exporta PDFs em results/eda/)
├── data/
│   └── compressor.csv                 # Conjunto de dados multivariado (547.508 linhas x 12 tags)
├── eda/
│   └── analise_compressor.ipynb       # Notebook com EDA e auditoria termodinâmica
├── docs/
│   ├── artigo_cientifico.tex          # Artigo científico em LaTeX (formato IEEE 2 colunas)
│   ├── artigo_cientifico.pdf          # Artigo científico compilado (7 páginas)
│   ├── relatorio_treinamento.tex      # Relatório técnico completo de replicabilidade
│   └── relatorio_treinamento.pdf      # Relatório técnico compilado (14 páginas)
├── ai/
│   ├── __init__.py
│   ├── config.yaml                    # Configuração principal (4 modelos, TimeSeriesSplit, bs=64)
│   ├── run.py                         # CLI principal com overrides por argumento
│   ├── pipeline.py                    # Wrapper de compatibilidade para ai.pipeline.pipeline
│   ├── configs/                       # Perfis específicos por experimento/modelo
│   │   ├── config.yaml                # Cópia de perfil completo
│   │   ├── mlp_baseline.yaml          # Perfil isolado MLP Baseline
│   │   ├── gru_standard.yaml          # Perfil isolado GRU Padrão
│   │   ├── gru_regularized.yaml       # Perfil isolado GRU Regularizada
│   │   ├── cnn1d_gru.yaml             # Perfil isolado Híbrido CNN1D + GRU
│   │   ├── gru.yaml                   # Perfil legado GRU
│   │   └── lstm.yaml                  # Perfil legado LSTM
│   ├── loader/
│   │   ├── __init__.py
│   │   └── data_loader.py             # Leitura, parsing temporal e reconstrução de poly_eff_dev
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── preprocessor.py            # TimeSeriesPreprocessor, splits CV/holdout e anti-leakage
│   │   └── dataset.py                 # SlidingWindowDataset em O(1) e DataLoaders PyTorch
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base.py                    # Classe base BaseTimeSeriesForecaster
│   │   ├── mlp.py                     # MLPBaselineForecaster
│   │   ├── gru.py                     # StandardGRUForecaster e RegularizedGRUForecaster
│   │   ├── cnn_gru.py                 # CNN1DGRUForecaster (convoluções causais + atalho residual)
│   │   ├── lstm.py                    # LSTMForecaster (legado)
│   │   └── factory.py                 # Registro de modelos, nomes e resolução de hiperparâmetros
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py                 # HuberLoss, AdamW, GradClip, ReduceLROnPlateau, EarlyStopping
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── evaluator.py               # Métricas físicas, plots PDF+CSV 1:1 e ajustes lineares
│   └── pipeline/
│       ├── __init__.py
│       └── pipeline.py                # Orquestrador CV (5 folds + OOF + Fold 5 final + Holdout)
└── results/
    ├── eda/                           # Gráficos PDF individuais da Análise Exploratória
    ├── ai/                            # Resultados da rodada inicial (bs=128, epochs=25, patience=6)
    └── ai_bs64_ep100_pat15/           # Resultados atuais (bs=64, epochs=100, patience=15)
```

---

## 4. Módulos do Pipeline

### 4.1 Carregador de Dados (`ai.loader.data_loader`)
- Ordena o índice cronológico e consolida eventuais leituras simultâneas.
- Remove colunas 100% nulas (`poly_eff_dev_raw`) e reconstrói analiticamente `poly_eff_dev` no instante $t$.

### 4.2 Pré-processamento e Divisão (`ai.preprocessing.preprocessor`)
- **Reamostragem Causal:** Converte os dados de `30s` para grade regular de `5min`.
- **Filtro Físico:** Marca como `NaN` paradas ($W_s < 4000\text{ kW}$), razão de pressão inválida ($r_p < 1{,}05$) e picos fora da faixa termodinâmica ($\eta_p < 50\%$ ou $> 100\%$).
- **CV Temporal + Holdout:** Gera os 5 folds de `TimeSeriesSplit` (`PreparedCVSplits`) mantendo isolamento estrito de `ffill` e `StandardScaler`.

### 4.3 Criação de Janelas (`ai.preprocessing.dataset`)
- [`SlidingWindowDataset`](ai/preprocessing/dataset.py): Localiza em $O(1)$ via somas cumulativas apenas janelas contínuas $(48 \times 12 \to 1)$ livres de `NaN`.

### 4.4 Modelos Neurais (`ai.models`)
- Herdam de [`BaseTimeSeriesForecaster`](ai/models/base.py) com inicialização ortogonal nos pesos recorrentes e Xavier nas projeções lineares.
- Instanciados dinamicamente por [`ai.models.factory`](ai/models/factory.py) (`build_model`, `resolve_model_training_params`).

### 4.5 Motor de Treinamento (`ai.training.trainer`)
- Implementado em **PyTorch puro** com função de custo **Huber Loss** ($\delta = 1{,}0$), otimizador **AdamW** ($\text{lr} = 10^{-3}$), *Gradient Clipping* (norma $L_2 \le 1{,}0$), agendador `ReduceLROnPlateau` (`factor=0.5`, `patience=3`) e `EarlyStopping` (`patience=15`, `min_delta=1e-5`) restaurando automaticamente o melhor *checkpoint*.

### 4.6 Avaliação, CSV Pareado e Paridade (`ai.evaluation.evaluator`)
- Reverte previsões para a unidade física original (`act_poly_eff` em `%`).
- Exporta **todos os gráficos em PDF vetorial pareados 1-para-1 com arquivos `.csv`** contendo exatamente os dados plotados.
- Gera gráficos individuais de paridade Real vs. Predito com **ajuste linear por mínimos quadrados ($\hat{y} = ax + b$)**, além de gráficos comparativos multi-modelo (`comparison_parity_val.pdf` e `comparison_parity_test.pdf`) registrando os coeficientes (`slope_a`, `intercept_b`) nos respectivos arquivos `.csv`.

---

## 5. Instalação e Execução com Docker

### 5.1 Ambiente Virtual Local (`deep-venv`)

Recomenda-se Python 3.10 a 3.12 (o ambiente local utiliza Python 3.12 em `deep-venv/`):

```bash
# 1. Ativação do ambiente virtual
source deep-venv/bin/activate

# 2. Instalação das dependências
pip install -r requirements.txt

# 3. Verificação de GPU (CUDA)
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### 5.2 Execução com Docker (GPU e CPU)

O projeto possui [`Dockerfile`](Dockerfile), [`.dockerignore`](.dockerignore) e [`docker-compose.yml`](docker-compose.yml) configurados para execução reprodutível sem poluir o host (dados montados em `/app/data:ro` e resultados salvos em `./results`).

#### Usando Docker Compose
```bash
# Treinamento completo na GPU NVIDIA (serviço padrão)
docker compose up --build train

# Treinamento somente em CPU (imagem python:3.12-slim)
docker compose --profile cpu up --build train-cpu

# Executar apenas a Análise Exploratória (EDA)
docker compose --profile eda run --rm eda

# Abrir JupyterLab localmente em http://127.0.0.1:8888
docker compose --profile jupyter up jupyter
```

#### Usando `docker build` / `docker run` diretamente
```bash
# Build da imagem com CUDA (padrão)
docker build -t compressor-dl:latest .

# Build alternativo somente CPU
docker build --build-arg BASE_IMAGE=python:3.12-slim -t compressor-dl:cpu .

# Executar pipeline completo com GPU montando dados e resultados
docker run --rm --gpus all --shm-size=2g \
  -v "$(pwd)/data:/app/data:ro" \
  -v "$(pwd)/results:/app/results" \
  compressor-dl:latest

# Sobrescrever argumentos (exemplo: rodar apenas a GRU Padrão por 30 épocas)
docker run --rm --gpus all --shm-size=2g \
  -v "$(pwd)/data:/app/data:ro" \
  -v "$(pwd)/results:/app/results" \
  compressor-dl:latest python run.py --config ai/config.yaml --model gru_standard --epochs 30 --output-dir results/custom
```

---

## 6. Como Executar

### 6.1 Execução da Análise Exploratória (EDA via Script)

Para gerar os **50 gráficos em PDF vetorial** da EDA em `results/eda/`:

```bash
python scripts/run_eda.py
# Ou com argumentos explícitos:
python scripts/run_eda.py --data-path data/compressor.csv --output-dir results/eda --format pdf
```

### 6.2 Treinamento e Avaliação de Deep Learning (CLI)

```bash
# Pipeline completo padrão (4 modelos + TimeSeriesSplit 5 folds + Teste Holdout)
python run.py --config ai/config.yaml

# Formas alternativas aceitas pelo CLI
python ai/run.py --config ai/config.yaml
python run.py --"ai/config.yaml"

# Perfis individuais por modelo
python run.py --config ai/configs/mlp_baseline.yaml
python run.py --config ai/configs/gru_standard.yaml
python run.py --config ai/configs/gru_regularized.yaml
python run.py --config ai/configs/cnn1d_gru.yaml
```

#### Sobrescritas Rápidas por Linha de Comando
```bash
# Rodar modelos específicos, alterar folds, batch size, épocas ou pasta de saída
python run.py --config ai/config.yaml --model gru_standard,cnn1d_gru --n-splits 5 --batch-size 64 --epochs 100 --output-dir results/experimento
```

### 6.3 Configuração via YAML

Trecho principal de [`ai/config.yaml`](ai/config.yaml):

```yaml
experiment:
  name: "compressor_cbm_forecasting"
  seed: 42
  device: "auto"
  output_dir: "results/ai_bs64_ep100_pat15"
  plot_format: "pdf"

cv:
  enabled: true
  n_splits: 5

preprocessing:
  target_cols: ["act_poly_eff"]
  resample_freq: "5min"
  filter_physical_anomalies: true
  train_ratio: 0.70
  val_ratio: 0.15
  test_ratio: 0.15
  split_gap_steps: 1
  max_ffill_steps: 3
  scaler_type: "standard"

windowing:
  lookback: 48
  horizon: 1

model:
  names: ["mlp_baseline", "gru_standard", "gru_regularized", "cnn1d_gru"]

training:
  epochs: 100
  batch_size: 64
  lr: 0.001
  loss: "huber"
  optimizer: "adamw"
  scheduler: "reduce_on_plateau"
  scheduler_patience: 3
  scheduler_factor: 0.5
  grad_clip_norm: 1.0
  early_stopping_patience: 15
  early_stopping_min_delta: 0.00001
```

---

## 7. Métricas de Desempenho e Avaliação

Todas as métricas são computadas após transformação inversa para a escala física original (`%`):

$$\begin{aligned}
\text{MAE} &= \frac{1}{N} \sum_{i=1}^N |y_i - \hat{y}_i| \\
\text{RMSE} &= \sqrt{\frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2} \\
\text{MAPE (\%)} &= \frac{100}{N} \sum_{i=1}^N \left| \frac{y_i - \hat{y}_i}{y_i} \right| \\
\text{sMAPE (\%)} &= \frac{200}{N} \sum_{i=1}^N \frac{|y_i - \hat{y}_i|}{|y_i| + |\hat{y}_i|} \\
R^2 &= 1 - \frac{\sum_{i=1}^N (y_i - \hat{y}_i)^2}{\sum_{i=1}^N (y_i - \bar{y})^2}
\end{aligned}$$

Nos gráficos de paridade Real vs. Predito, ajusta-se ainda a reta de regressão por mínimos quadrados $\hat{y} = a x + b$, reportando o coeficiente angular ($a$) e o coeficiente linear ($b$).

---

## 8. Resultados, Artefatos e Documentação

### 8.1 Artefatos da Análise Exploratória (`results/eda/`)
O script [`scripts/run_eda.py`](scripts/run_eda.py) exporta 50 gráficos em PDF para `results/eda/`:
- **`results/eda/series_temporais/`**: 12 gráficos individuais (`serie_act_poly_eff.pdf`, etc.) com média horária, tendência diária e paradas operacionais.
- **Diagnósticos e Correlações:** `01_diagnostico_amostragem_delta_t.pdf`, `02_percentual_valores_ausentes.pdf`, `09_distribuicao_<variavel>.pdf`, `10_boxplots_zscore_padronizados.pdf`, `11`–`14` (sazonalidades), `15`–`18` (STL), `19`–`23` (ACF/PACF/Welch), `24_matriz_correlacao_pearson.pdf`, `24_matriz_correlacao_spearman.pdf`, `25`–`28` (dendrograma e mapas termodinâmicos), `29`–`32` (PCA e K-Means) e `33`–`36` (anomalias, CUSUM e volatilidade).

---

### 8.2 Resultados Experimentais e Artefatos do Pipeline

Resultados mais recentes obtidos em `NVIDIA GeForce RTX 3070 Ti` (`batch_size=64`, `epochs=100`, `patience=15`, salvos em `results/ai_bs64_ep100_pat15/`; a rodada inicial com `batch_size=128`, `epochs=25`, `patience=6` encontra-se preservada em `results/ai/`):

#### Validação Cruzada Temporal (`TimeSeriesSplit`, 5 Folds — Média $\pm$ Desvio Padrão)

| Modelo | RMSE | MAE | MAPE (%) | sMAPE (%) | $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MLP - Baseline | $0{,}5701 \pm 0{,}0818$ | $0{,}4188 \pm 0{,}0651$ | $0{,}50 \pm 0{,}08$ | $0{,}50 \pm 0{,}08$ | $0{,}6968 \pm 0{,}1895$ |
| **GRU - Padrão** | **$\mathbf{0{,}4824 \pm 0{,}0773}$** | **$\mathbf{0{,}3479 \pm 0{,}0520}$** | **$\mathbf{0{,}42 \pm 0{,}07}$** | **$\mathbf{0{,}42 \pm 0{,}07}$** | **$\mathbf{0{,}7836 \pm 0{,}1431}$** |
| GRU - Regularização | $0{,}5993 \pm 0{,}1810$ | $0{,}4138 \pm 0{,}0868$ | $0{,}50 \pm 0{,}11$ | $0{,}50 \pm 0{,}11$ | $0{,}6962 \pm 0{,}1605$ |
| CNN1D + GRU | $0{,}5442 \pm 0{,}1420$ | $0{,}3761 \pm 0{,}0718$ | $0{,}45 \pm 0{,}09$ | $0{,}45 \pm 0{,}09$ | $0{,}7439 \pm 0{,}1531$ |

#### Avaliação no Teste Holdout (Partição Cega — 7.764 Janelas) e Retas de Paridade ($\hat{y} = a x + b$)

| Modelo | RMSE | MAE | MAPE (%) | $R^2$ | Reta Val (Fold 5) | Reta Teste |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MLP - Baseline | $0{,}4959$ | $0{,}3734$ | $0{,}45$ | $0{,}6487$ | $0{,}7328x + 22{,}3559$ | $0{,}6515x + 28{,}8650$ |
| **GRU - Padrão** | **$\mathbf{0{,}4432}$** | **$\mathbf{0{,}3241}$** | **$\mathbf{0{,}39}$** | **$\mathbf{0{,}7194}$** | **$\mathbf{0{,}8608x + 11{,}7022}$** | **$\mathbf{0{,}7743x + 18{,}7496}$** |
| GRU - Regularização | $0{,}4778$ | $0{,}3500$ | $0{,}42$ | $0{,}6739$ | $0{,}7562x + 20{,}4348$ | $0{,}7077x + 24{,}2719$ |
| CNN1D + GRU | $0{,}4610$ | $0{,}3402$ | $0{,}41$ | $0{,}6964$ | $0{,}8045x + 16{,}3807$ | $0{,}6747x + 27{,}0040$ |

#### Estrutura de Saídas (`results/ai_bs64_ep100_pat15/`)

```text
results/ai_bs64_ep100_pat15/
├── cv_summary_metrics.csv                  # Resumo CV (média, DP, mín/máx), OOF e Teste Holdout
├── cv_folds_metrics_all_models.csv         # Métricas detalhadas por fold e modelo
├── metrics_comparison.csv                  # Tabela consolidada (cv_mean, cv_oof, test)
├── pipeline_report.json                    # Auditoria completa, hiperparâmetros e metadados
├── timeseries_split_diagram.{pdf,csv}      # Diagrama da divisão temporal (5 folds + Holdout)
├── comparison_{rmse,mae,mape_pct,smape_pct,r2}.{pdf,csv}
├── comparison_cv_{rmse,mae,mape_pct,smape_pct,r2}.{pdf,csv}
├── cv_folds_evolution_{rmse,mae,mape_pct,smape_pct,r2}.{pdf,csv}
├── comparison_parity_{val,test}.{pdf,csv}  # Paridade comparativa multi-modelo + ajustes lineares
├── comparison_test_zoom_all_models.{pdf,csv}
└── <mlp_baseline|gru_standard|gru_regularized|cnn1d_gru>/
    ├── checkpoints/best_<modelo>.pt        # Melhores pesos (Fold 5)
    ├── fold_1/ ... fold_5/                 # Artefatos isolados de cada fold (PDF + CSV + .pt)
    ├── training_history.csv                # Histórico por época (loss, val_loss, lr, grad_norm)
    ├── loss_train_val.{pdf,csv}
    ├── learning_rate.{pdf,csv}
    ├── grad_norm.{pdf,csv}
    ├── predictions_{val,test,cv_oof}.csv
    ├── {series,zoom,parity,residuals}_{val,test}.{pdf,csv}
    └── {series,parity,residuals}_cv_oof.{pdf,csv}
```

---

### 8.3 Documentação LaTeX (`docs/`)

- [`docs/artigo_cientifico.tex`](docs/artigo_cientifico.tex) / [`docs/artigo_cientifico.pdf`](docs/artigo_cientifico.pdf): artigo científico em formato IEEE duas colunas (7 páginas, com numeração), apresentando o estudo comparativo completo, diagramas TikZ, tabelas de hiperparâmetros e resultados atualizados.
- [`docs/relatorio_treinamento.tex`](docs/relatorio_treinamento.tex) / [`docs/relatorio_treinamento.pdf`](docs/relatorio_treinamento.pdf): relatório técnico detalhado para replicação integral do pipeline da rodada inicial.
