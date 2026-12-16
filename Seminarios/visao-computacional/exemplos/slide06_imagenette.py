"""Slide 06 (Imagenette): uma imagem por classe (recorte central quadrado, 200 px) e as contagens de treino/validação.

Uso (da raiz do workspace):  .venv/bin/python notebooks/slide06_imagenette.py
Imagens escolhidas à mão entre as 8 primeiras de cada classe no treino (ordem alfabética dos arquivos), evitando rostos
em primeiro plano; grava img/imagenette-<k>.jpg (k = 0..9, na ordem das classes).
"""
from pathlib import Path

from PIL import Image

NB = Path(__file__).resolve().parent
RAIZ = NB / "data" / "imagenette2-320"
IMG = NB.parent / "img"
CLASSES = [("n01440764", "tench", 1), ("n02102040", "English springer", 1), ("n02979186", "cassette player", 4),
           ("n03000684", "chain saw", 2), ("n03028079", "church", 7), ("n03394916", "French horn", 3),
           ("n03417042", "garbage truck", 6), ("n03425413", "gas pump", 0), ("n03445777", "golf ball", 0),
           ("n03888257", "parachute", 3)]

tot = {"train": 0, "val": 0}
for k, (wnid, nome, i) in enumerate(CLASSES):
    n = {s: len(list((RAIZ / s / wnid).iterdir())) for s in tot}
    for s in tot:
        tot[s] += n[s]
    f = sorted((RAIZ / "train" / wnid).iterdir())[i]
    im = Image.open(f).convert("RGB")
    m = min(im.size)
    im = im.crop(((im.width - m) // 2, (im.height - m) // 2, (im.width + m) // 2, (im.height + m) // 2))
    im.resize((200, 200), Image.BICUBIC).save(IMG / f"imagenette-{k}.jpg", quality=88)
    print(f"{k} {nome:17s} treino {n['train']:4d}  validação {n['val']:3d}  ({f.name})")
print("total:", tot, "| tamanho:", Image.open(f).size, "(lado menor 320 px)")
