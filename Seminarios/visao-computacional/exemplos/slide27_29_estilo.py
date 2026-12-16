"""Figuras dos slides 27–29 (transferência de estilo), a partir das saídas do notebook 25.

Grava em img/:
  estilo-obra-<nome>.jpg       a obra, recortada no centro para 4:3 (640 × 480)
  estilo-res-<nome>.jpg        o resultado da receita base (semente 0, 500 avaliações)
  estilo-passo-<n>.jpg         a síntese com Visconti depois de n avaliações (0, 20, 50, 150, 500)
  estilo-resnet-<obra>-<we>.jpg a mesma síntese com a ResNet-18 como régua (backup B20), w_e = 1e8 e 1e10

Uso: .venv/bin/python notebooks/slide27_29_estilo.py   (depois de rodar o notebook 25)
"""
from pathlib import Path

from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
NB = RAIZ / "notebooks/25-transferencia-estilo/saidas"
EST = RAIZ / "notebooks/data/estilo"
IMG = RAIZ / "img"

# nome curto → (arquivo da obra, experimento do notebook)
OBRAS = {
    "visconti": ("visconti-moca-no-trigal.jpg", "base"),
    "castagneto": ("castagneto-porto-rio.jpg", "s__castagneto_porto_rio"),
    "almeida": ("almeida-junior-caipira.jpg", "s__almeida_junior_caipira"),
    "vangogh": ("noite-estrelada.jpg", "s__noite_estrelada"),
    "hokusai": ("grande-onda.jpg", "s__grande_onda"),
    "monet": ("monet-impressao.jpg", "s__monet_impressao"),
    "munch": ("munch-grito.jpg", "s__munch_grito"),
}


def recortar(img, alvo=4 / 3):
    w, h = img.size
    if w / h > alvo:
        nw = round(h * alvo)
        return img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    nh = round(w / alvo)
    return img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))


def salvar(img, nome):
    img.convert("RGB").save(IMG / nome, quality=90)
    print("gravado", nome)


for curto, (obra, exp) in OBRAS.items():
    salvar(recortar(Image.open(EST / obra)).resize((640, 480), Image.LANCZOS), f"estilo-obra-{curto}.jpg")
    salvar(Image.open(NB / f"{exp}_s0_it500.png"), f"estilo-res-{curto}.jpg")
for n in (0, 20, 50, 150, 500):
    salvar(Image.open(NB / f"base_s0_it{n}.png"), f"estilo-passo-{n}.jpg")
for curto, nome in (("visconti", "visconti"), ("vangogh", "noite")):
    for we in ("1e+08", "1e+10"):
        exp = "".join(ch if ch.isalnum() else "_" for ch in f"r: ResNet-18, {nome}, w_e = {we}")
        salvar(Image.open(NB / f"{exp}_s0_it500.png"), f"estilo-resnet-{curto}-{we.replace('+', '')}.jpg")
