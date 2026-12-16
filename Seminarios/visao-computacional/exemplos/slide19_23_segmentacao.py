"""Slides 19–23 (segmentação, revisão de 18/11): figuras novas e números, a partir dos notebooks 10 e 12.

Uso (da raiz do workspace):  .venv/bin/python notebooks/slide19_23_segmentacao.py [partes]
  partes: dados (slide 19), tconv (slide 20), perda (slide 22), mascara (slide 23); sem argumento: todas.
Carrega as classes dos próprios notebooks e os checkpoints da semente 0; grava PNGs em img/ e imprime os números que
vão à mão para o main.tex.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torch import nn
from torch.nn import functional as F

import cv_common as cc

PARTES = set(sys.argv[1:]) or {"dados", "tconv", "perda", "mascara"}
NB = Path(__file__).resolve().parent
IMG = NB.parent / "img"
FOTO = IMG / "gatos.jpg"
S = cc.SEG_SIZE


def salvar(arr, nome, escala=1):
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if escala != 1:
        im = im.resize((im.width * escala, im.height * escala), Image.NEAREST)
    im.save(IMG / nome)
    print("gravado", nome)


def valida(data, i):
    nw, nh = data["valid"][i].tolist()
    return nw, nh


# ---------------------------------------------------------------- slide 19: o conjunto de dados
if "dados" in PARTES:
    tr, va = cc.voc_seg_data("train"), cc.voc_seg_data("val")
    print(f"VOC 2012 segmentação: treino {len(tr['ids'])}, validação {len(va['ids'])}")
    # frações de pixels (só a área da imagem, sem o preenchimento): fundo, objetos, borda void
    tot = fundo = void = 0
    classes_por_img = []
    for i in range(len(tr["ids"])):
        nw, nh = valida(tr, i)
        y = tr["labels"][i, :nh, :nw]
        tot += y.numel(); fundo += int((y == 0).sum()); void += int((y == cc.IGNORE).sum())
        classes_por_img.append(len([c for c in y.unique().tolist() if c not in (0, cc.IGNORE)]))
    print(f"  pixels: fundo {fundo / tot:.1%}, objetos {(tot - fundo - void) / tot:.1%}, borda void {void / tot:.1%}")
    cpi = np.array(classes_por_img)
    print(f"  classes de objeto por imagem: média {cpi.mean():.2f}; 1: {(cpi == 1).mean():.0%}, ≥2: {(cpi >= 2).mean():.0%}")
    n_inst = sum(len(cc.voc_instances(tr, i)["labels"]) for i in range(len(tr["ids"])))
    print(f"  instâncias no treino: {n_inst} ({n_inst / len(tr['ids']):.1f} por imagem)")
    # amostras: escolhidas à mão (≥ 2 classes, borda visível)
    for k, img_id in enumerate(("2007_000063", "2007_000584", "2007_001825")):
        i = tr["ids"].index(img_id)
        nw, nh = valida(tr, i)
        foto = tr["images"][i, :, :nh, :nw].permute(1, 2, 0).numpy()
        rot = cc.colorize(tr["labels"][i, :nh, :nw]).numpy()
        salvar(foto, f"voc12-{k}-foto.jpg")
        salvar(rot, f"voc12-{k}-rotulo.png")
        nomes = [cc.SEG_CLASSES[c] for c in tr["labels"][i, :nh, :nw].unique().tolist() if c != cc.IGNORE]
        print(f"  amostra {k}: {img_id} ({nw}×{nh}) classes {nomes}")

# ---------------------------------------------------------------- slide 20: transposed convolution
if "tconv" in PARTES:
    X = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    K = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
    for s in (1, 2):
        t = nn.ConvTranspose2d(1, 1, 2, stride=s, bias=False)
        t.weight.data = K[None, None]
        print(f"transposed conv 2×2, stride {s}:\n{t(X[None, None])[0, 0].detach().int()}")

    def kernel_bilinear(k):
        # o kernel bilinear (Long et al., 2015; o mesmo do d2l, 14.11.2)
        f = (k + 1) // 2
        c = f - 1 if k % 2 == 1 else f - 0.5
        og = (torch.arange(k).reshape(-1, 1), torch.arange(k).reshape(1, -1))
        return (1 - torch.abs(og[0] - c) / f) * (1 - torch.abs(og[1] - c) / f)

    print("kernel bilinear 4×4 (×2):\n", kernel_bilinear(4).numpy().round(3))
    foto = torch.from_numpy(np.array(Image.open(FOTO).convert("RGB").resize((320, 240)))).permute(2, 0, 1).float()
    pequena = F.interpolate(foto[None], size=(30, 40), mode="area")            # um "feature map" 8× menor
    t = nn.ConvTranspose2d(3, 3, 16, stride=8, padding=4, bias=False)
    t.weight.data.zero_()
    for c in range(3):
        t.weight.data[c, c] = kernel_bilinear(16)
    grande = t(pequena).detach()[0]
    print("ampliada:", tuple(pequena.shape[2:]), "→", tuple(grande.shape[1:]))
    salvar(pequena[0].permute(1, 2, 0).numpy(), "tconv-pequena.png", escala=8)
    salvar(grande.permute(1, 2, 0).numpy(), "tconv-bilinear.png")

# ---------------------------------------------------------------- slide 22: a perda por pixel (FCN-8s)
if "perda" in PARTES:
    g = {"torch": torch, "torchvision": torchvision, "nn": nn, "F": F, "cc": cc, "np": np,
         "PESOS": torchvision.models.ResNet18_Weights.IMAGENET1K_V1, "S": S}
    cc.notebook_cells("10-fcn/fcn.ipynb", ["fcn-05", "fcn-08"], g)
    fcn = g["FCN"]("8s", pretrained=False)
    fcn.load_state_dict(torch.load(cc.ckpt_of("10-fcn", "FCN", "FCN-8s"), map_location="cpu"))
    fcn = fcn.to(cc.DEVICE).eval()
    va = cc.voc_seg_data("val")
    i = va["ids"].index("2007_000129") if "2007_000129" in va["ids"] else 0
    for img_id in ("2007_002094", "2007_003188", "2007_000129"):
        if img_id in va["ids"]:
            i = va["ids"].index(img_id); break
    nw, nh = valida(va, i)
    x = va["images"][i:i + 1].float().div(255).to(cc.DEVICE)
    y = va["labels"][i].long().to(cc.DEVICE)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        z = fcn(x).float()
    p = z.softmax(1)[0]
    pred = z.argmax(1)[0]
    ce = F.cross_entropy(z, y[None], ignore_index=cc.IGNORE, reduction="none")[0]
    ok = y != cc.IGNORE
    print(f"perda: imagem {va['ids'][i]}; média por pixel {ce[ok].mean():.3f}; acerto por pixel "
          f"{(pred[ok] == y[ok]).float().mean():.1%}; pixels {int(ok[:nh, :nw].sum())}")
    banda = cc.boundary_band(y[None].cpu(), 5)[0].to(cc.DEVICE)
    print(f"  perda média na faixa de borda {ce[ok & banda].mean():.3f} × no interior {ce[ok & ~banda].mean():.3f}")
    foto = va["images"][i, :, :nh, :nw].permute(1, 2, 0).numpy()
    salvar(foto, "seg-perda-foto.jpg")
    salvar(cc.colorize(y.cpu()[:nh, :nw]).numpy(), "seg-perda-rotulo.png")
    salvar(cc.colorize(pred.cpu()[:nh, :nw]).numpy(), "seg-perda-previsto.png")
    import matplotlib.pyplot as plt
    mapa = ce.clamp(max=4).cpu().numpy()[:nh, :nw] / 4
    rgb = (plt.get_cmap("magma")(mapa)[..., :3] * 255)
    rgb[~ok.cpu().numpy()[:nh, :nw]] = 200                                   # void em cinza
    salvar(rgb, "seg-perda-mapa.png")
    b = banda.cpu().numpy()[:nh, :nw]
    sob = foto.astype(float) * 0.45
    sob[b] = 0.3 * foto[b] + 0.7 * np.array([255, 210, 0])
    salvar(sob, "seg-borda.png")
    # "tudo fundo": acurácia por pixel e mIoU no conjunto de validação
    conf = torch.zeros(21, 21, dtype=torch.long)
    for j in range(len(va["ids"])):
        yy = va["labels"][j]
        conf += cc.seg_confusion(torch.zeros_like(yy), yy)
    s = cc.seg_scores(conf)
    print(f"tudo fundo, validação: acurácia por pixel {s['pixacc']:.1%}, mIoU {s['miou']:.1%} "
          f"(IoU do fundo {s['iou'][0]:.1%})")

# ---------------------------------------------------------------- slide 23: a máscara do Mask R-CNN
if "mascara" in PARTES:
    from torchvision.models.detection import FasterRCNN, MaskRCNN
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
    from torchvision.ops import MultiScaleRoIAlign, poolers, roi_align, roi_pool
    g = {"torch": torch, "torchvision": torchvision, "nn": nn, "F": F, "cc": cc, "np": np,
         "PESOS": torchvision.models.ResNet18_Weights.IMAGENET1K_V1, "S": S, "FasterRCNN": FasterRCNN,
         "MaskRCNN": MaskRCNN, "AnchorGenerator": AnchorGenerator, "resnet_fpn_backbone": resnet_fpn_backbone,
         "MultiScaleRoIAlign": MultiScaleRoIAlign, "poolers": poolers, "roi_pool": roi_pool}
    cc.notebook_cells("12-mask-rcnn/mask_rcnn.ipynb", ["mrc-11"], g)
    m = g["MaskRCNN18"]()
    m.load_state_dict(torch.load(cc.ckpt_of("12-mask-rcnn", "MaskRCNN", "Mask R-CNN"), map_location="cpu"))
    m = m.to(cc.DEVICE).eval()
    # treino: o alvo de máscara de uma instância (gato) = a máscara verdadeira recortada na caixa, 28 × 28
    tr = cc.voc_seg_data("train")
    gato = cc.SEG_CLASSES.index("cat")
    i = tr["ids"].index("2007_001825")                                       # a mesma imagem do slide 19
    inst = cc.voc_instances(tr, i)
    k = int((inst["labels"] == gato).nonzero()[0])
    caixa = inst["boxes"][k]
    alvo = roi_align(inst["masks"][k][None, None].float(), [caixa[None]], 28, aligned=True)[0, 0] >= 0.5
    print(f"alvo de máscara: {tr['ids'][i]}, caixa {caixa.tolist()}, 28×28 com {int(alvo.sum())} pixels 'gato'")
    nw, nh = valida(tr, i)
    foto = tr["images"][i, :, :nh, :nw].permute(1, 2, 0).numpy().astype(float)
    mk = inst["masks"][k][:nh, :nw].numpy()
    foto[mk] = 0.5 * foto[mk] + 0.5 * np.array([60, 200, 110])
    x1, y1, x2, y2 = [int(v) for v in caixa.tolist()]
    foto[y1:y1 + 2, x1:x2] = foto[y2 - 2:y2, x1:x2] = 255
    foto[y1:y2, x1:x1 + 2] = foto[y1:y2, x2 - 2:x2] = 255
    salvar(foto, "mrc-alvo-foto.jpg")
    salvar(alvo.float().numpy() * 255, "mrc-alvo-28.png", escala=8)
    # predição na foto: a saída 28 × 28 da head de máscara (logits da classe prevista) para o gato malhado
    capt = {}
    h = m.net.roi_heads.mask_predictor.register_forward_hook(lambda mod, a, o: capt.__setitem__("z", o.detach()))
    img = Image.open(FOTO).convert("RGB")
    s_ = S / max(img.size)
    nw, nh = round(img.width * s_), round(img.height * s_)
    x = torch.zeros(1, 3, S, S)
    x[0, :, :nh, :nw] = torch.from_numpy(np.array(img.resize((nw, nh), Image.BILINEAR))).permute(2, 0, 1) / 255
    with torch.no_grad():
        d = m.detect(x.to(cc.DEVICE))[0]
    h.remove()
    for j, (b, sc, l) in enumerate(zip(d["boxes"].tolist(), d["scores"].tolist(), d["labels"].tolist())):
        if sc >= 0.8:
            print(f"  detecção {j}: {cc.SEG_CLASSES[l]} {sc:.2f} caixa {[round(v) for v in b]}")
    j = next(j for j, (l, sc, b) in enumerate(zip(d["labels"].tolist(), d["scores"].tolist(), d["boxes"].tolist()))
             if l == gato and sc >= 0.8 and b[0] > 0.4 * nw)                 # o malhado (à direita)
    z28 = capt["z"][j, gato].float().sigmoid().cpu().numpy()
    print(f"  máscara 28×28 do malhado: {(z28 >= 0.5).sum()} pixels ≥ 0,5")
    import matplotlib.pyplot as plt
    salvar(plt.get_cmap("viridis")(z28)[..., :3] * 255, "mrc-pred-28.png", escala=8)
    fotoc = np.array(img.resize((nw, nh), Image.BILINEAR)).astype(float)
    mk = (d["masks"][j, 0, :nh, :nw] >= 0.5).cpu().numpy()
    fotoc[mk] = 0.45 * fotoc[mk] + 0.55 * np.array([150, 70, 200])
    x1, y1, x2, y2 = [int(v) for v in d["boxes"][j].tolist()]
    fotoc[y1:y1 + 2, x1:x2] = fotoc[min(y2, nh) - 2:min(y2, nh), x1:x2] = 255
    fotoc[y1:y2, x1:x1 + 2] = fotoc[y1:y2, min(x2, nw) - 2:min(x2, nw)] = 255
    salvar(fotoc, "mrc-pred-foto.jpg")
