# Código — Representações auto-supervisionadas fora do domínio do ImageNet

Trabalho final de CPE727 (Aprendizado Profundo, PEE/COPPE/UFRJ, 2026/3), de Jomar Júnior de Souza Pereira.
Artigo: [`../artigo.pdf`](../artigo.pdf). Apresentação: [`../apresentacao.pdf`](../apresentacao.pdf).

## 1. Descrição

O código responde à pergunta do artigo: continuar o pré-treino de um MAE nas imagens do próprio domínio compensa
a falta de escala? Ele compara sete modelos (ResNet-18 do zero, ResNet-50 supervisionada com e sem regularização,
MAE, DINO, DINOv2 e o MAE com pré-treino continuado) em dois domínios distantes do ImageNet, EuroSAT e
DermaMNIST-C, com k = 5, 20, 100 e 500 rótulos por classe, em linear probe, kNN e fine-tuning, com 5 sementes
pareadas. Os scripts baixam os dados, fazem a busca de hiperparâmetros, o pré-treino continuado do MAE e as
1.174 execuções, e geram as tabelas e figuras do artigo e da apresentação.

## 2. Organização dos arquivos

```
src/ood_ssl/
├── dataloaders/   EuroSAT e DermaMNIST-C (divisão corrigida por lesão), amostragem k-shot, aumentos de dados
├── models/        backbones (timm/torchvision), linear probe, kNN, fine-tuning, MAE continuado
├── experiments/   configurações, manifestos, executor retomável, métricas
└── paths.py       pastas de dados e resultados (todas sob OOD_ROOT)
configs/           manifestos JSONL (uma linha por execução) e best_hp_frozen.json (hiperparâmetros usados)
scripts/           pipelines, preparo dos dados, smoke test, vazão, análise, CKA, status
tests/             testes (pytest)
analysis/          resultados agregados das execuções do trabalho (saída de scripts/analyze.py)
slides/, report/   fontes LaTeX da apresentação e do artigo; números e tabelas gerados a partir de analysis/
Dockerfile         ambiente (Python 3.12, PyTorch 2.11 com CUDA 12.8)
pyproject.toml, uv.lock   dependências com versões fixas
```

Tudo o que é pesado (dados, pesos pré-treinados, features, checkpoints, resultados) fica em `OOD_ROOT`. Na
imagem Docker, `OOD_ROOT=/data`, um volume montado da máquina.

## 3. Dados

Os dados não estão no repositório. `scripts/prepare_data.py` baixa os dois conjuntos para `OOD_ROOT/data`
(cerca de 1,2 GB):

- **EuroSAT RGB** (Helber et al., 2019), Zenodo 7711810. Licença MIT; dados Copernicus Sentinel-2 modificados.
  Divisão: 20.600 treino / 1.000 validação / 5.400 teste.
- **DermaMNIST-C** 224 px (Abhishek, Jain e Hamarneh, 2024), Zenodo 12739457, com a divisão corrigida por lesão.
  Licença CC BY 4.0; as imagens derivam do HAM10000 (Tschandl et al., 2018), sob CC BY-NC 4.0. Uso acadêmico.
  Divisão: 8.215 treino / 225 validação / 1.227 teste.

Os pesos pré-treinados (timm, Hugging Face, torchvision) são baixados automaticamente para `OOD_ROOT/cache`.

## 4. Construção da imagem Docker

```bash
docker build -t cpe727-jomarpereira .
mkdir -p ood_data
```

## 5. Execução

Testes e smoke test (ponta a ponta com dados sintéticos; rodam na CPU, em alguns minutos):

```bash
docker run --rm --shm-size=8g -v "$PWD/ood_data:/data" cpe727-jomarpereira pytest -m "not slow"
docker run --rm --shm-size=8g -v "$PWD/ood_data:/data" cpe727-jomarpereira python scripts/smoke_test.py
```

Experimento completo (requer GPU e NVIDIA Container Toolkit), na ordem:

```bash
docker run --rm --gpus all --shm-size=8g -v "$PWD/ood_data:/data" cpe727-jomarpereira python scripts/prepare_data.py
docker run --rm --gpus all --shm-size=8g -v "$PWD/ood_data:/data" cpe727-jomarpereira scripts/pipeline.sh
docker run --rm --gpus all --shm-size=8g -v "$PWD/ood_data:/data" cpe727-jomarpereira scripts/pipeline_extra.sh
docker run --rm --gpus all --shm-size=8g -v "$PWD/ood_data:/data" cpe727-jomarpereira scripts/pipeline_extra2.sh
```

- `pipeline.sh`: mede a vazão, faz a busca de hiperparâmetros (k = 100, semente 0, conjunto de validação),
  congela as escolhas, faz o pré-treino continuado do MAE (`MAE_HOURS`, padrão 2 h por conjunto) e roda a fila
  principal (linear probe, kNN e fine-tuning).
- `pipeline_extra.sh`: fine-tuning do DINO e do DINOv2.
- `pipeline_extra2.sh`: análises adicionais (pooling [CLS; média], sementes 5–9 no DermaMNIST-C, SSL4EO-S12, CKA).

O executor pula toda execução cujo resultado já existe, então os scripts podem ser interrompidos e relançados.
Para usar os mesmos hiperparâmetros do artigo em vez de refazer a seleção, copie `configs/best_hp_frozen.json`
para `ood_data/best_hp.json` antes de rodar. As sementes são fixas (0–4, e 5–9 nas análises adicionais).

Gerar as tabelas e figuras a partir dos resultados:

```bash
docker run --rm -v "$PWD/ood_data:/data" cpe727-jomarpereira python scripts/analyze.py --root /data --out /data/analysis
```

Os números do artigo e da apresentação vêm de `analysis/`, por `report/gen_tables.py` e `slides/gen_tikz.py`.
A compilação dos PDFs precisa de uma distribuição TeX local com `latexmk`, que não está na imagem:

```bash
python slides/gen_tikz.py && (cd slides && latexmk -pdf -outdir=build main.tex)
python report/gen_tables.py && (cd report && latexmk -pdf -outdir=build main.tex)
```

`--shm-size=8g` dá memória compartilhada aos 8 processos que carregam os dados na GPU (o padrão do Docker, 64 MB,
não basta). Sem GPU, os dados são carregados no processo principal; a variável `OOD_NUM_WORKERS` muda esse
número. Fora do Docker, o mesmo ambiente é instalado com `uv sync --extra dev`, e os comandos acima rodam com
`uv run`.

## 6. Requisitos de hardware

- **Experimento completo:** GPU NVIDIA com driver 570 ou mais recente. O trabalho usou uma NVIDIA L40 (48 GB)
  com 9 vCPUs: as 1.174 execuções levaram cerca de 13 h, das quais 2,8 h foram o pré-treino continuado do MAE.
- **Disco:** a imagem ocupa vários GB (quase tudo bibliotecas CUDA); `ood_data` precisa de cerca de 20 GB
  (dados, pesos pré-treinados, features, checkpoints e resultados).
- **Testes e smoke test:** só CPU.

## 7. Resultados esperados

As saídas ficam em `ood_data/` (`OOD_ROOT`):

- `results/<run_id>.json`: métricas de teste de cada execução (acurácia, F1-macro, acurácia balanceada, AUC);
  `results/preds/<run_id>.npz`: probabilidades de teste;
- `checkpoints/mae_cont__<conjunto>.pt`: codificadores do MAE com pré-treino continuado;
- `logs/`: logs dos pipelines, curva de perda do MAE e hiperparâmetros escolhidos;
- `analysis/`: tabelas (`summary.csv`, `comparisons.csv`, ...) e figuras geradas por `scripts/analyze.py`.

A pasta `analysis/` deste repositório traz os valores obtidos no trabalho, para comparação. Por exemplo, a métrica
primária (F1-macro no EuroSAT, acurácia balanceada no DermaMNIST-C, em %) no fine-tuning com k = 500 (no
DermaMNIST-C, o conjunto de treino completo), média de 5 sementes:

| Modelo | EuroSAT | DermaMNIST-C |
|---|---|---|
| ResNet-18 do zero | 92,7 | 66,2 |
| ResNet-50 supervisionada | 97,8 | 79,8 |
| ResNet-50 supervisionada + regularização | 97,4 | 73,2 |
| MAE (ImageNet) | 97,6 | 82,4 |
| MAE continuado | 97,9 | 86,4 |
| DINO | 98,3 | 86,0 |
| DINOv2 | 98,1 | 85,1 |

O ganho do pré-treino continuado (MAE continuado − MAE ImageNet) no linear probe do EuroSAT vai de +14,8 p.p.
(k = 5) a +2,5 p.p. (k = 500). Pequenas diferenças em relação a esses valores são esperadas em outra GPU ou
versão de driver.
