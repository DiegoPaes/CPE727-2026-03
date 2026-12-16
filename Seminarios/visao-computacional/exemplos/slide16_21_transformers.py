"""Slides 16–21 (visão sem convolução): figuras e números, a partir dos notebooks 14–20.

Uso (da raiz do workspace):  .venv/bin/python notebooks/slide16_21_transformers.py [partes...]
Partes: vit (slide 17), detr (slide 20), m2f (slide 21), sam (slide 21). Sem argumentos, todas as disponíveis.
Grava PNGs em img/ e imprime os valores que vão à mão para o main.tex.
"""
import json
import sys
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
PARTES = sys.argv[1:] or ["vit", "detr", "m2f", "sam"]
g = {"torch": torch, "torchvision": torchvision, "nn": nn, "F": F, "cc": cc, "np": np, "math": __import__("math")}


def salvar(arr, nome):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(IMG / nome)
    print("gravado", nome)


def cmap(v, nome="viridis"):
    import matplotlib
    return (matplotlib.colormaps[nome](np.clip(v, 0, 1))[..., :3] * 255).astype(np.uint8)


if "vit" in PARTES:
    cc.notebook_cells("14-self-attention/self_attention.ipynb", ["att-03"], g)
    cc.notebook_cells("15-vit/vit.ipynb", ["vit-03", "vit-06", "vit-08"], g)
    from torchvision.models import ViT_B_16_Weights
    W = ViT_B_16_Weights.IMAGENET1K_V1
    vit = g["vit_do_torchvision"](torchvision.models.vit_b_16(weights=W)).to(cc.DEVICE).eval()
    # similaridade dos positional embeddings (3 posições), 14 × 14 ampliado para 140 × 140, com a posição marcada
    pos = F.normalize(vit.pos[0, 1:].detach().float(), dim=-1)
    sim = (pos @ pos.T).reshape(14, 14, 14, 14).cpu().numpy()
    for (i, j) in ((0, 0), (7, 7), (3, 11)):
        m = cmap((sim[i, j] + 0.2) / 1.2)
        m = np.kron(m, np.ones((10, 10, 1), dtype=np.uint8))
        m[i * 10:(i + 1) * 10, j * 10:(j + 1) * 10] = [255, 60, 60]
        salvar(m, f"vit-pos-{i}-{j}.png")
    # attention rollout do CLS sobre a foto (224 × 224, o recorte que o ViT vê)
    foto = W.transforms()(Image.open(FOTO).convert("RGB"))[None].to(cc.DEVICE)
    vit.guardar_atencao(True)
    with torch.no_grad():
        p = vit(foto).softmax(-1)[0]
    R = torch.eye(197, device=cc.DEVICE)
    for blk in vit.blocos:
        A = blk.att.pesos[0].float().mean(0)
        A = (A + torch.eye(197, device=cc.DEVICE)) / 2
        R = (A / A.sum(-1, keepdim=True)) @ R
    mapa = R[0, 1:].reshape(14, 14)
    mapa = F.interpolate((mapa / mapa.max())[None, None], 224, mode="bilinear")[0, 0].cpu().numpy()
    base = cc.denormalize(foto[0]).numpy() * 255
    sobre = 0.45 * base + 0.55 * cmap(mapa, "inferno")
    salvar(sobre, "vit-rollout.png")
    salvar(base, "vit-entrada.png")
    print("ViT-B/16 na foto:", [(W.meta["categories"][i], round(float(p[i]), 3)) for i in p.topk(3).indices.tolist()])


def sobrepor(base, mapa, alfa=0.55, nome="jet"):
    return (1 - alfa) * base + alfa * cmap(mapa, nome)


if "detr" in PARTES:
    from torchvision.models import ResNet18_Weights
    from torchvision.ops import box_convert
    g.update({"PESOS": ResNet18_Weights.IMAGENET1K_V1, "box_convert": box_convert, "CLASSES": cc.VOC_CLASSES})
    cc.notebook_cells("18-detr/detr.ipynb", ["dtr-11"], g)
    detr = g["DETR"]().to(cc.DEVICE)
    detr.load_state_dict(torch.load(cc.ckpt_of("18-detr", "DETR", "DETR (ResNet-18)"), map_location=cc.DEVICE))
    detr.eval()
    img = Image.open(FOTO).convert("RGB")
    xf = torch.from_numpy(np.array(img.resize((320, 320)))).permute(2, 0, 1)[None].float().div(255).to(cc.DEVICE)
    detr.guardar = True
    with torch.no_grad():
        lg, cx = detr(xf)[-1]
    detr.guardar = False
    prob = lg.float().softmax(-1)[0, :, :-1]
    s, l = prob.max(-1)
    sel = (s >= 0.5).nonzero().flatten().tolist()
    att = detr.dec[-1].pesos_cruz[0].float()
    bx = box_convert(cx[0].float(), "cxcywh", "xyxy").clamp(0, 1).cpu()
    base = np.array(img.resize((640, 480))).astype(float)
    for q in sel:
        a = F.interpolate(att[q].reshape(1, 1, 10, 10), (480, 640), mode="bilinear")[0, 0].cpu().numpy()
        salvar(sobrepor(base * 0.9, a / a.max(), 0.5), f"detr-atencao-q{q}.png")
        print(f"DETR query {q}: {cc.VOC_CLASSES[int(l[q])]} {float(s[q]):.3f}, caixa (x0, y0, x1, y1) normalizada "
              f"{[round(v, 3) for v in bx[q].tolist()]}  (y para o TikZ, de baixo: {1 - bx[q, 3]:.3f} a {1 - bx[q, 1]:.3f})")
    det = json.load(open(NB / "resultados_deteccao.json"))
    tr = json.load(open(NB / "resultados_detr.json"))
    for chave, res in (("SSD", det), ("FasterRCNN", det), ("DETR", tr)):
        for k, v in res.items():
            if k.split("/")[0] == chave and k.split("/")[1] in ("SSD", "Faster R-CNN", "DETR (ResNet-18)"):
                h = v["runs"]["0"]["history"]
                ep = h.get("eval_epoch") or h.get("map_epoch")
                vals = h.get("map50") or h.get("map")
                print(k, list(zip(ep, [round(100 * x, 1) for x in vals])) if ep and vals else list(h))

if "m2f" in PARTES:
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    nome = "facebook/mask2former-swin-tiny-coco-panoptic"
    proc = AutoImageProcessor.from_pretrained(nome)
    m2f = Mask2FormerForUniversalSegmentation.from_pretrained(nome).to(cc.DEVICE).eval()
    img = Image.open(FOTO).convert("RGB").resize((640, 480))
    with torch.no_grad():
        out = m2f(**proc(images=img, return_tensors="pt").to(cc.DEVICE))
    pan = proc.post_process_panoptic_segmentation(out, target_sizes=[(480, 640)])[0]
    seg = pan["segmentation"].cpu().numpy()
    cores = {"cat": [[230, 120, 40], [40, 170, 230]], "couch": [[150, 90, 200]], "wall-other-merged": [[110, 200, 120]]}
    usadas = {}
    rgb = np.array(img).astype(float) * 0.35
    for s_ in pan["segments_info"]:
        rot = m2f.config.id2label[s_["label_id"]]
        k = usadas.get(rot, 0)
        usadas[rot] = k + 1
        cor = np.array(cores.get(rot, [[200, 200, 200]])[k % len(cores.get(rot, [[0]]))])
        m = seg == s_["id"]
        rgb[m] = 0.35 * np.array(img)[m] + 0.65 * cor
        print(f"Mask2Former: segmento {s_['id']} {rot} score {s_['score']:.2f} área {m.mean():.3f} cor {cor.tolist()}")
    borda = np.zeros_like(seg, bool)
    borda[1:] |= seg[1:] != seg[:-1]
    borda[:, 1:] |= seg[:, 1:] != seg[:, :-1]
    rgb[borda] = 255
    salvar(rgb, "m2f-panoptica.png")

if "sam" in PARTES:
    from transformers import SamModel, SamProcessor
    proc = SamProcessor.from_pretrained("facebook/sam-vit-base")
    sam = SamModel.from_pretrained("facebook/sam-vit-base").to(cc.DEVICE).eval()
    img = Image.open(FOTO).convert("RGB")
    W, H = img.size
    with torch.no_grad():
        emb = sam.get_image_embeddings(proc(images=img, return_tensors="pt")["pixel_values"].to(cc.DEVICE))
    pequena = np.array(img.resize((640, 480))).astype(float)
    for nome, (x, y) in {"preto": (384, 480), "malhado": (1024, 540)}.items():
        p = proc(images=img, input_points=[[[x, y]]], return_tensors="pt").to(cc.DEVICE)
        with torch.no_grad():
            o = sam(image_embeddings=emb, input_points=p["input_points"])
        mk = proc.image_processor.post_process_masks(o.pred_masks.cpu(), p["original_sizes"].cpu(),
                                                     p["reshaped_input_sizes"].cpu())[0][0]
        sc = o.iou_scores[0, 0].cpu()
        for k in range(3):
            m = np.array(Image.fromarray(mk[k].numpy().astype(np.uint8) * 255).resize((640, 480))) > 127
            arr = pequena * 0.45
            arr[m] = 0.3 * pequena[m] + 0.7 * np.array([60, 200, 120])
            salvar(arr, f"sam-{nome}-{k + 1}.png")
        print(f"SAM clique {nome} em ({x / W:.3f}, {1 - y / H:.3f}) [x, y de baixo]: IoUs previstas "
              f"{[round(float(v), 3) for v in sc]}, escolhida {int(sc.argmax()) + 1}; áreas {[round(float(m.float().mean()), 3) for m in mk]}")
