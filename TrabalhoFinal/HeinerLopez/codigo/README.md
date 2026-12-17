<div align="center">

# 🐳 ufrj-dl

**Contêiner Docker com GPU para executar, em sequência, o pipeline de classificação de lesões de pele (HAM10000)**

![Docker](https://img.shields.io/badge/Docker-NVIDIA%20GPU-2496ED?logo=docker&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0%2Bcu124-EE4C2C?logo=pytorch&logoColor=white)
![timm](https://img.shields.io/badge/timm-1.0.29-8A2BE2)
![Ubuntu](https://img.shields.io/badge/Ubuntu-22.04-E95420?logo=ubuntu&logoColor=white)

</div>

---

## 📖 Descrição geral

Este repositório empacota em um contêiner Docker o ambiente `ufrj312_gpu` (Python 3.12, PyTorch 2.6.0 + CUDA 12.4, timm 1.0.29) e cinco scripts que, executados em sequência, treinam, comparam e analisam cinco modelos de classificação binária (benigna × maligna) de lesões de pele:

**LeNet-5 · CNN · ResNet50 · ViT-B/16 · ViT-B/32**

O contêiner **não depende de nenhum diretório de usuário** (`/home/<usuário>`): o código fica em `/opt/ufrj-dl`, e as imagens e as saídas em `/srv/ufrj-dl`. Os caminhos fixos dos scripts são substituídos dentro da imagem durante o build, sem modificar os arquivos originais.

**O que o pipeline faz:**

- treina os cinco modelos com validação cruzada estratificada de 5 folds (experimentos E1, E2 e E3);
- compara os modelos com Friedman + Nemenyi, McNemar + Holm e intervalos de confiança por bootstrap;
- gera mapas Grad-CAM e mede o tempo de inferência;
- grava métricas, modelos, tabelas e gráficos na pasta de saída.

---

## 🗂️ Organização dos arquivos

### Pasta de construção — `/opt/ufrj-dl/`

| Arquivo | Função |
|---|---|
| `Dockerfile` | Define a imagem: Python 3.12, dependências, pesos pré-treinados e ajuste dos caminhos |
| `requirements.txt` | Versões exatas das bibliotecas, tiradas do ambiente `ufrj312_gpu` |
| `run.sh` | Executa os scripts em sequência (ou somente os indicados) |
| `LEIAME.txt` | Instruções resumidas de uso |
| `modelo_cnn.py` | Treina e avalia a **CNN** e a **LeNet-5** (E1, E2 e E3) |
| `modelo_transformer.py` | Treina e avalia **ResNet50**, **ViT-B/32** e **ViT-B/16** (E1, E2 e E3) |
| `comparar_modelos.py` | Friedman + Nemenyi, McNemar + Holm, bootstrap, comparação com a linha de base e figuras comparativas |
| `gradcam.py` | Mapas Grad-CAM dos cinco modelos sobre as mesmas imagens do teste |
| `benchmark_inferencia.py` | Tempo de inferência (fp32 e fp16, lote 128 e lote 1) |

> Os cinco scripts `.py` são os originais, sem modificações.

### Ordem de execução

| # | Script | Lê | Gera |
|---|---|---|---|
| 1 | `modelo_cnn.py` | `train/`, `test/` | `*_resultados.json`, `folds.pkl`, modelos finais, gráficos |
| 2 | `modelo_transformer.py` | `train/`, `test/`, `folds.pkl` | `*_resultados.json`, modelos finais, gráficos |
| 3 | `comparar_modelos.py` | `*_resultados.json` | testes estatísticos e gráficos comparativos |
| 4 | `gradcam.py` | `test/`, modelos finais | mapas Grad-CAM |
| 5 | `benchmark_inferencia.py` | — | `benchmark_inferencia.txt` |

O benchmark roda por último e sozinho, para que outros processos não distorçam os tempos medidos.

### Diretórios no computador (host)

| Diretório | Dentro do contêiner | Modo | Conteúdo |
|---|---|---|---|
| `/opt/ufrj-dl/` | `/app` | — | Arquivos de construção (contexto do `docker build`) |
| `/srv/ufrj-dl/imagens/` | `/data/imagens` | somente leitura | Imagens de entrada (`train/` e `test/`) |
| `/srv/ufrj-dl/saida/` | `/work` | leitura e escrita | Resultados, modelos e gráficos |

---

## ✅ Requisitos

- Ubuntu com **Docker** instalado (ver [`docker_installation.txt`](docker_installation.txt)).
- **Driver NVIDIA** e **NVIDIA Container Toolkit**, para o contêiner enxergar a GPU (`docker run --gpus all`).
- Imagens organizadas no formato `ImageFolder` (ver [Estrutura das imagens](#-estrutura-das-imagens)).

---

## 🚀 Procedimento

### 1. Criar os diretórios e dar permissão

```bash
sudo mkdir -p /opt/ufrj-dl /srv/ufrj-dl/imagens /srv/ufrj-dl/saida
sudo groupadd -f ufrj
sudo usermod -aG ufrj $USER          # vale após abrir uma nova sessão
sudo chgrp -R ufrj /opt/ufrj-dl /srv/ufrj-dl
sudo chmod -R 2775 /opt/ufrj-dl /srv/ufrj-dl
```

### 2. Copiar os arquivos para os diretórios

**2.1** Instalar o `unzip`, se ainda não tiver:

```bash
sudo apt-get install -y unzip
```

**2.2** Extrair direto em `/opt/ufrj-dl` (sem a subpasta `docker/`):

```bash
sudo unzip -j ~/Downloads/docker_ufrj.zip -d /opt/ufrj-dl
```

**2.3** Conferir:

```bash
ls -l /opt/ufrj-dl
```

**2.4** Copiar os 5 scripts para a mesma pasta (ajuste o caminho de origem):

```bash
sudo cp /caminho/dos/scripts/{modelo_cnn,modelo_transformer,comparar_modelos,gradcam,benchmark_inferencia}.py /opt/ufrj-dl/
```

**2.5** Reaplicar as permissões e conferir que o `run.sh` é executável:

```bash
sudo chgrp -R ufrj /opt/ufrj-dl
sudo chmod -R 2775 /opt/ufrj-dl
sudo chmod +x /opt/ufrj-dl/run.sh
ls -l /opt/ufrj-dl
```

### 3. Construir o contêiner

```bash
cd /opt/ufrj-dl && docker build -t ufrj-dl .
```

> A construção baixa os pesos pré-treinados (ResNet50, ViT-B/16 e ViT-B/32), por isso precisa de internet **só nessa etapa**. Se alguma biblioteca não puder ser importada, o build é interrompido de propósito.

### 4. Executar o contêiner

```bash
docker run --rm --gpus all --shm-size=8g \
  -v /srv/ufrj-dl/imagens:/data/imagens:ro \
  -v /srv/ufrj-dl/saida:/work \
  ufrj-dl
```

O pipeline completo leva **horas** de treinamento. Para executar **somente um script**, acrescente o nome no final:

```bash
docker run --rm --gpus all --shm-size=8g \
  -v /srv/ufrj-dl/imagens:/data/imagens:ro \
  -v /srv/ufrj-dl/saida:/work \
  ufrj-dl comparar_modelos.py
```

---

## ⚠️ Dois cuidados

> [!WARNING]
> **Dono dos arquivos de saída.** O contêiner roda como root, então os arquivos em `/srv/ufrj-dl/saida` ficam com dono root. Para voltar a poder editá-los, use:
> ```bash
> sudo chown -R $USER:ufrj /srv/ufrj-dl/saida
> ```

> [!WARNING]
> **Espaço em disco.** Se `/opt` ou `/srv` estiverem em uma partição pequena, lembre que as imagens e os modelos ocupam vários GB. Confira com:
> ```bash
> df -h /srv /opt
> ```

---

## 📁 Especificações

### 🖼️ Estrutura das imagens

`/srv/ufrj-dl/imagens` guarda as imagens de entrada. Dentro do contêiner aparece como `/data/imagens`, montada em **modo somente leitura**, então o pipeline não consegue alterar nem apagar os dados originais.

Precisa ter a estrutura do `ImageFolder`, com as duas classes em cada conjunto:

```text
/srv/ufrj-dl/imagens/
├── train/            # 10.013 imagens (BEN 8.059 · MAL 1.954)
│   ├── BEN/
│   └── MAL/
└── test/             # 1.512 imagens (BEN 1.205 · MAL 307)
    ├── BEN/
    └── MAL/
```

Os nomes `BEN` e `MAL` importam: o `ImageFolder` os ordena alfabeticamente, então **BEN = 0** e **MAL = 1**. Os scripts leem `train/` e `test/`, e o `run.sh` aborta se algum dos dois não existir. Esse é o conjunto já limpo (sem as 2 duplicatas) e o mesmo `test` para todos os modelos.

### 📦 Estrutura da saída

`/srv/ufrj-dl/saida` guarda tudo o que o pipeline gera. Dentro do contêiner é `/work`, com leitura e escrita. Os scripts criam as subpastas sozinhos:

```text
/srv/ufrj-dl/saida/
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

---

## 💡 Pontos importantes

- Os arquivos `<modelo>_resultados.json` e o `folds.pkl` são o que permite rodar só `comparar_modelos.py` depois, **sem retreinar**. Não os apague se quiser refazer as comparações.
- `modelos/` é a pasta que mais cresce (os ViT têm cerca de 330 MB cada, por modelo e por experimento) e `graficas/` usa figuras de 600 dpi. Confira o espaço com `df -h /srv`.
- Se rodar o pipeline de novo sobre a mesma `saida`, os scripts **sobrescrevem** os arquivos com o mesmo nome. Para guardar uma execução, copie ou renomeie a pasta antes.
- O treinamento não fixa uma semente global (só a partição dos folds e o bootstrap têm semente fixa). Por isso, as métricas dos modelos treinados do zero podem variar um pouco entre execuções, enquanto a comparação estatística é determinista para um mesmo conjunto de `*_resultados.json`.

---

## 🔧 Opcional: fixar as versões que faltam

O `pip freeze` não informa a versão de 5 pacotes instalados pelo conda (`mplcairo`, `pandas`, `statsmodels`, `tqdm` e `pillow`). Para fixá-las no `requirements.txt`, execute no ambiente `ufrj312_gpu`:

```bash
python -c "import pandas, statsmodels, tqdm, PIL; print('pandas==%s statsmodels==%s tqdm==%s pillow==%s' % (pandas.__version__, statsmodels.__version__, tqdm.__version__, PIL.__version__))"
pip list --format=freeze | grep -i mplcairo
```

Depois, substitua as linhas sem versão do `requirements.txt` pelos valores obtidos.
