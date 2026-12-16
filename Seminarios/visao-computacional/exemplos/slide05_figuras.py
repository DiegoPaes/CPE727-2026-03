"""Slide 05: imagens da foto dos gatos com data augmentation e exemplos da EuroSAT.

Uso (da raiz do workspace):  .venv/bin/python notebooks/slide05_figuras.py
Grava em img/:
  aug-original.jpg, aug-recorte.jpg, aug-cores.jpg, aug-randaugment.jpg  (224×224, sorteios fixos)
  eurosat-<classe>.jpg                                                     (64×64 ampliadas para 224×224)
As transformações são as mesmas dos experimentos (cv_common.transforms_for), sem a normalização.
"""
from pathlib import Path

import torch
from PIL import Image
from torchvision import datasets
from torchvision import transforms as T

RAIZ = Path(__file__).resolve().parents[1]
IMG = RAIZ / "img"
FOTO = IMG / "gatos.jpg"

foto = Image.open(FOTO).convert("RGB")
base = [T.Resize(256)]
VERSOES = {
    "original": [*base, T.CenterCrop(224)],
    "recorte": [*base, T.RandomCrop(224), T.RandomHorizontalFlip(p=1.0)],   # espelhada, para ficar visível
    "cores": [*base, T.RandomCrop(224), T.RandomHorizontalFlip(),
              T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)],
    "randaugment": [*base, T.RandomCrop(224), T.RandomHorizontalFlip(), T.RandAugment(num_ops=2, magnitude=9)],
}
SEMENTES = {"original": 0, "recorte": 3, "cores": 5, "randaugment": 11}
for nome, tfs in VERSOES.items():
    torch.manual_seed(SEMENTES[nome])
    T.Compose(tfs)(foto).save(IMG / f"aug-{nome}.jpg", quality=92)
    print("aug", nome)

eurosat = datasets.EuroSAT(RAIZ / "notebooks/data")
for classe in ("Forest", "River", "Industrial", "AnnualCrop"):
    c = eurosat.classes.index(classe)
    k = next(i for i, t in enumerate(eurosat.targets) if t == c)
    eurosat[k][0].resize((224, 224), Image.BICUBIC).save(IMG / f"eurosat-{classe.lower()}.jpg", quality=92)
    print("eurosat", classe)
