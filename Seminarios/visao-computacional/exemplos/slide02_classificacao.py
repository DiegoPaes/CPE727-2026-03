"""Slide 02, painel "Classificação": ResNet-18 pré-treinada no ImageNet (torchvision) aplicada à foto dos gatos.

Uso (da raiz do workspace):  .venv/bin/python notebooks/slide02_classificacao.py
Pré-processamento padrão dos pesos (lado menor 256, recorte central 224, normalização do ImageNet).
Os números do top-3 vão à mão para o main.tex (slide 02).
"""
from pathlib import Path

import torch
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

FOTO = Path(__file__).resolve().parents[1] / "img/gatos.jpg"

weights = ResNet18_Weights.IMAGENET1K_V1
model = resnet18(weights=weights).eval()
x = weights.transforms()(Image.open(FOTO).convert("RGB")).unsqueeze(0)
with torch.no_grad():
    probs = model(x).softmax(dim=1)[0]
for p, k in zip(*probs.topk(5)):
    print(f"{weights.meta['categories'][k]:20s} {100 * p:5.1f}%")
