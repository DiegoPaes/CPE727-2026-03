# Visão Computacional

Seminário 10 da CPE727 (Aprendizado Profundo, 2026/03), apresentado em 26/11/2026 por **Jomar Júnior de Souza Pereira**.

Referência base: Zhang et al., *Dive into Deep Learning* (d2l.ai), cap. 14, com o cap. 8 como ponte. O fio condutor é
**o quê → onde → quais pixels → sintetizar**: classificação, detecção, segmentação e síntese de imagens, cada parte
construída sobre a anterior e com resultados próprios (média ± desvio de 3 sementes nas versões principais).

| Parte | Conteúdo |
|---|---|
| I · Backbones | VGG, NiN, GoogLeNet, ResNet |
| II · Classificação | Imagenette, data augmentation, transfer learning (Imagenette e EuroSAT) |
| III · Detecção | Anchor boxes, IoU, SSD, família R-CNN, mAP, YOLO e RetinaNet (Pascal VOC 2007) |
| IV · Segmentação | Transposed convolution, FCN, Mask R-CNN, U-Net, Panoptic Quality (Pascal VOC 2012) |
| V · Visão sem convolução | Linha do tempo: ViT, Swin, ConvNeXt, DETR, Mask2Former, SAM |
| VI · Síntese de imagens | Transferência de estilo (Gatys et al.) e difusão (DDPM, Latent Diffusion, DiT) |

## Arquivos

- `slides.pdf`: a apresentação (32 slides e o backup B1–B20).
- `main.tex`, `referencias.bib`, `img/`: fontes. Tema DEXPI (Michael Wiedau, CC BY-SA 4.0); créditos das
  imagens em `img/CREDITOS.txt`.
- `exemplos/`: um notebook por arquitetura ou conceito (01–25), a biblioteca comum `cv_common.py`, os resultados de
  todos os treinos (`resultados*.json`) e os scripts que geram as figuras dos slides (`slide*.py`).

## Compilar os slides

```bash
latexmk -pdf -outdir=build main.tex && cp build/main.pdf slides.pdf
```

## Rodar os exemplos

Os treinos usaram uma GPU NVIDIA de 24 GB; os notebooks já trazem as saídas, então dá para ler sem rodar.

```bash
cd exemplos
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

- Imagenette, Imagewoof e EuroSAT são baixados sozinhos para `exemplos/data/`. O Pascal VOC 2007 e 2012 deve ser
  extraído à mão em `exemplos/data/voc/VOCdevkit/`; os pesos do Hugging Face vão para `exemplos/data/hf/`.
- Cada notebook declara os experimentos e grava em `resultados*.json`; o que já está gravado não é treinado de novo.
- `CV_QUICK=1` faz um teste rápido (2 épocas, 256 imagens, resultados à parte).
- `./rodar_todos.sh` executa os notebooks de classificação e detecção em série.
