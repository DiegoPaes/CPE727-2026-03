"""Slides 02 e 11–15 (segmentação): figuras da foto dos gatos e números, a partir dos notebooks 10–13.

Uso (da raiz do workspace):  .venv/bin/python notebooks/slide11_15_segmentacao.py
Carrega as classes dos próprios notebooks e os checkpoints da semente 0; grava PNGs em img/ (só a área da foto, sem o
preenchimento) e imprime os valores que vão à mão para o main.tex.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torch import nn
from torch.nn import functional as F

import cv_common as cc

NB = Path(__file__).resolve().parent
IMG = NB.parent / "img"
FOTO = IMG / "gatos.jpg"
from torchvision.models import ResNet18_Weights  # noqa: E402
from torchvision.models.detection import FasterRCNN, MaskRCNN  # noqa: E402
from torchvision.models.detection.anchor_utils import AnchorGenerator  # noqa: E402
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone  # noqa: E402
from torchvision.ops import MultiScaleRoIAlign, poolers, roi_pool  # noqa: E402

g = {"torch": torch, "torchvision": torchvision, "nn": nn, "F": F, "cc": cc, "np": np, "math": __import__("math"),
     "PESOS": ResNet18_Weights.IMAGENET1K_V1, "S": cc.SEG_SIZE, "FasterRCNN": FasterRCNN, "MaskRCNN": MaskRCNN,
     "AnchorGenerator": AnchorGenerator, "resnet_fpn_backbone": resnet_fpn_backbone, "MultiScaleRoIAlign": MultiScaleRoIAlign,
     "poolers": poolers, "roi_pool": roi_pool, "VOID": -1, "ndimage": __import__("scipy.ndimage", fromlist=["x"])}
for rel, ids in (("10-fcn/fcn.ipynb", ["fcn-05", "fcn-08"]), ("11-unet/unet.ipynb", ["unet-05", "unet-08"]),
                 ("12-mask-rcnn/mask_rcnn.ipynb", ["mrc-11"]), ("13-panoptic-quality/panoptic_quality.ipynb", ["pq-10"])):
    cc.notebook_cells(rel, ids, g)


def carregar(m, caminho):
    m.load_state_dict(torch.load(caminho, map_location="cpu"))
    return m.to(cc.DEVICE).eval()


fcn32 = carregar(g["FCN"]("32s", pretrained=False), cc.ckpt_of("10-fcn", "FCN", "FCN-32s"))
fcn8 = carregar(g["FCN"]("8s", pretrained=False), cc.ckpt_of("10-fcn", "FCN", "FCN-8s"))
unet = carregar(g["UNetResNet"](pretrained=False), cc.ckpt_of("11-unet", "UNet", "U-Net + ResNet-18"))
mrcnn = carregar(g["MaskRCNN18"](), cc.ckpt_of("12-mask-rcnn", "MaskRCNN", "Mask R-CNN"))

S = cc.SEG_SIZE
img = Image.open(FOTO).convert("RGB")
w0, h0 = img.size
s = S / max(w0, h0)
NW, NH = round(w0 * s), round(h0 * s)
x = torch.zeros(1, 3, S, S)
x[0, :, :NH, :NW] = torch.from_numpy(np.array(img.resize((NW, NH), Image.BILINEAR))).permute(2, 0, 1) / 255
foto = (x[0, :, :NH, :NW].permute(1, 2, 0).numpy() * 255).astype(np.uint8)

with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    sem = {n: m(x.to(cc.DEVICE)).argmax(1)[0].cpu() for n, m in (("fcn32", fcn32), ("fcn8", fcn8), ("unet", unet))}
    inst = mrcnn.detect(x.to(cc.DEVICE))[0]

CORES = {0: (40, 40, 40), 8: (220, 60, 60), 18: (60, 160, 90), 9: (230, 160, 40), 15: (90, 120, 220)}  # fundo, gato, sofá


def misturar(base, rgb, mascara, alfa=0.6):
    out = base.astype(float)
    out[mascara] = (1 - alfa) * out[mascara] + alfa * np.array(rgb)
    return out


def salvar(arr, nome):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(IMG / nome)
    print("gravado", nome)


# semântica: cada classe com a sua cor sobre a foto (fundo escurecido)
for n, p in sem.items():
    p = p[:NH, :NW].numpy()
    out = foto.astype(float) * 0.35
    for c in np.unique(p):
        if c == 0:
            continue
        out[p == c] = 0.25 * foto[p == c] + 0.75 * np.array(CORES.get(int(c), (200, 200, 60)))
    salvar(out, f"seg-sem-{n}.png")
    print(f"  {n}: classes", [cc.SEG_CLASSES[c] for c in np.unique(p)])

# instâncias: máscaras do Mask R-CNN (score ≥ 0,8; entre 0,5 e 0,8 há detecções parciais dos mesmos gatos), cada uma com uma cor; a foto por baixo
paleta = [(230, 120, 40), (150, 70, 200), (60, 160, 90), (40, 150, 220), (220, 60, 60), (200, 200, 60)]
out = foto.astype(float)
print("Mask R-CNN (score ≥ 0,8):")
k = 0
for i in inst["scores"].float().argsort(descending=True).tolist():
    sc = float(inst["scores"][i])
    if sc < 0.8:
        continue
    m = (inst["masks"][i, 0] > 0.5).cpu().numpy()[:NH, :NW]
    out = misturar(out, paleta[k % len(paleta)], m, 0.55)
    b = (inst["boxes"][i].float().cpu() / torch.tensor([NW, NH, NW, NH])).tolist()
    print(f"  {cc.SEG_CLASSES[int(inst['labels'][i])]:6s} {sc:.2f} caixa (fração da foto) {[round(v, 3) for v in b]} "
          f"cor {paleta[k % len(paleta)]}")
    k += 1
salvar(out, "seg-instancias.png")

# panóptica (heurística do notebook 13): cada segmento uma cor; fundo cinza
ids, cls = g["panoptica_de_instancias"](inst)
ids = ids[:NH, :NW].numpy()
out = foto.astype(float) * 0.35
for i, c in cls.items():
    m = ids == i
    cor = (60, 60, 60) if i == 0 else paleta[(i - 1) % len(paleta)]
    out[m] = 0.25 * foto[m] + 0.75 * np.array(cor) if i else 0.6 * foto[m] * 0.35 + 0.4 * np.array(cor)
print("panóptica:", {i: cc.SEG_CLASSES[c] for i, c in cls.items()})
salvar(out, "seg-panoptica.png")

# números
res = json.loads((NB / "resultados_segmentacao.json").read_text())
for k_, v in res.items():
    ms = [r["miou"] for r in v["runs"].values()]
    mb = [r["miou_borda"] for r in v["runs"].values()]
    print(f"{k_:42s} mIoU {np.mean(ms):.3f} ± {np.std(ms, ddof=1) if len(ms) > 1 else 0:.3f}  borda {np.mean(mb):.3f}  "
          f"params {v['params']:,}  s/ep {v['runs']['0']['sec_per_epoch']:.1f}")
ins = json.loads((NB / "resultados_instancias.json").read_text())
for k_, v in ins.items():
    r = v["runs"]["0"]
    print(k_, {kk: (round(vv, 3) if isinstance(vv, float) else [round(t, 3) for t in vv])
               for kk, vv in r.get("mascara", {}).items()}, "caixa", round(r["caixa"]["ap"], 3))
