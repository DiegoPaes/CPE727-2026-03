"""Slides 06–15 (detecção): números e coordenadas para as figuras em TikZ, a partir do notebook 09.

Uso (da raiz do workspace):  .venv/bin/python notebooks/slide06_15_deteccao.py [partes]
  partes: foto, avaliacao, rf, rotulagem, voc, hardneg (sem argumento: todas)
Carrega as funções e as classes do próprio notebook (09-deteccao/deteccao.ipynb, células de código) e os
checkpoints da semente 0; imprime os valores que vão à mão para o main.tex. Caixas em fração da imagem (0–1),
origem no canto superior esquerdo.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

PARTES = set(sys.argv[1:]) or {"foto", "avaliacao", "rf", "rotulagem", "voc", "hardneg"}
NB = Path(__file__).resolve().parent / "09-deteccao"
os.chdir(NB)  # os checkpoints ficam em 09-deteccao/checkpoints
src = {c["id"]: "".join(c["source"]) for c in json.load(open("deteccao.ipynb"))["cells"] if c["cell_type"] == "code"}
g = {}
for cid in ("det-01", "det-03", "det-05", "det-08", "det-11", "det-13s", "det-13t", "det-15", "det-16", "det-18", "det-21",
            "det-23", "det-34s"):
    s = src[cid]
    s = {"det-03": lambda t: t.split("fig, axes")[0],
         "det-11": lambda t: t.split("fig, axes")[0],
         "det-16": lambda t: t[t.index("def para_coco"):t.index("LIMIARES =")] + "LIMIARES = tuple(np.round(np.arange(0.5, 0.96, 0.05), 2))\n",
         "det-21": lambda t: t.split("frcnn = FasterRCNN18()")[0],
         "det-34s": lambda t: t.split("amostra = ")[0]}.get(cid, lambda t: t)(s)
    if cid == "det-16":
        s = "import contextlib, io\nfrom pycocotools.coco import COCO\nfrom pycocotools.cocoeval import COCOeval\n" + s
    exec(s, g)
cc, torch, iou = g["cc"], g["torch"], g["iou"]
CLASSES = cc.VOC_CLASSES


def r3(t):
    return [round(float(v), 3) for v in t]


# ---------------------------------------------------------------- referência à mão (os dois gatos)
GT = torch.tensor([[0.1039, 0.3729, 0.5023, 0.6375], [0.5094, 0.3312, 1.0, 0.6479]])
print("anotação à mão (preto, malhado):", [r3(b) for b in GT])

# ---------------------------------------------------------------- modelos da semente 0
exps = {e.name: e for e in g["EXPERIMENTOS"]}


def carregar(nome):
    m = exps[nome].build().to(cc.DEVICE)
    m.load_state_dict(torch.load(cc.ckpt_path(g["ARCH"], nome), map_location=cc.DEVICE))
    return m.eval()


ssd, frcnn = carregar("SSD"), carregar("Faster R-CNN")
x = (g["foto"].float() / 255).unsqueeze(0).to(cc.DEVICE)
with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cc.AMP):
    antes = ssd.detect(x, antes_do_nms=True)[0]
    depois = ssd.detect(x)[0]
    duas = frcnn.detect(x)[0]
for titulo, d in (("SSD antes do NMS", antes), ("SSD depois do NMS", depois), ("Faster R-CNN", duas)):
    m = d["scores"] >= 0.3
    b, s, l = d["boxes"][m].float().cpu(), d["scores"][m].float().cpu(), d["labels"][m].cpu()
    print(f"\n{titulo}: {int(m.sum())} caixas com score ≥ 0,3")
    for bi, si, li in sorted(zip(b, s.tolist(), l.tolist()), key=lambda t: -t[1])[:60 if titulo.startswith("SSD a") else 10]:
        print(f"  {CLASSES[li - 1]:10s} {si:.2f}  {r3(bi)}  IoU com a anotação: {r3(iou(bi[None], GT)[0])}")

# ---------------------------------------------------------------- anchors (sem modelo)
TAM, MAPAS, PROP = g["TAMANHOS"], g["MAPAS"], g["PROPORCOES"]
print("\nanchors na célula do centro do gato preto (x 0,30; y 0,50):")
for m in ("layer3", "layer4", "extra1"):
    L = MAPAS[m]
    a = g["gerar_anchors"](L, L, TAM[m], PROP).reshape(L, L, 4, 4)[int(0.50 * L), int(0.30 * L)]
    print(f"  {m} ({L}×{L}): " + "; ".join(str(r3(v)) for v in a))
ANC = g["ANCHORS"]
o = iou(ANC, GT)
for k, nome in enumerate(("preto", "malhado")):
    pos = (o[:, k] >= 0.5).nonzero().flatten()
    melhor = o[:, k].argmax()
    print(f"\n{nome}: {len(pos)} anchors com IoU ≥ 0,5 de {len(ANC)}; a melhor: IoU {o[melhor, k]:.2f} {r3(ANC[melhor])}")
    for i in pos[o[pos, k].argsort(descending=True)].tolist():
        print(f"   IoU {o[i, k]:.2f}  {r3(ANC[i])}")
cls, _ = g["rotular"](ANC, GT, torch.tensor([8, 8]))
print(f"rotulagem da foto: {int((cls > 0).sum())} positivas, {int((cls == 0).sum())} de fundo")

# ---------------------------------------------------------------- avaliação no teste (semente 0)
if "avaliacao" in PARTES:
    teste_dl = cc.DetLoader(g["teste"])
    ANOT = g["ANOTACOES_TESTE"]
    for nome, model in (("SSD", ssd), ("Faster R-CNN", frcnn)):
        dets = cc.det_predict(model, teste_dl)
        r = g["avaliar"](dets, ANOT, g["LIMIARES"])
        print(f"\n{nome}: AP (média das 20 classes) por limiar de IoU:", dict(zip(g["LIMIARES"], r3(r["ap"].mean(1)))))
        print(f"  mAP@0,5 {r['map50']:.3f}  AP@[0,5:0,95] (VOC, todos os pontos) {r['map']:.3f}")
        for classe in ("cat", "person"):
            c = CLASSES.index(classe) + 1
            rev, prec = r["curvas"][c]
            env = np.maximum.accumulate(prec[::-1])[::-1]
            pts = [(round(float(rr), 3), round(float(pp), 3)) for rr, pp in zip(rev, env)]
            amostra = [pts[0]] + [pts[int(i)] for i in np.linspace(1, len(pts) - 1, 40)]
            print(f"  {classe}: AP@0,5 {r['ap'][0, c - 1]:.3f}; envelope (recall, precisão): {amostra}")
        if nome == "SSD":
            print("  varredura do NMS (limiar: mAP@0,5, AP, detecções/imagem com score ≥ 0,3):")
            for lim in (0.3, 0.45, 0.6, 0.75, 0.9, 1.0):
                model.limiar_nms = lim
                d = cc.det_predict(model, teste_dl)
                rr = g["avaliar"](d, ANOT, g["LIMIARES"])
                print(f"    {lim:.2f}: {rr['map50']:.3f}  {rr['map']:.3f}  {np.mean([(t['scores'] >= 0.3).sum().item() for t in d]):.1f}")
            model.limiar_nms = 0.45

# ---------------------------------------------------------------- dados
validos = [~d for d in g["teste"]["difficult"]]
n = torch.tensor([int(v.sum()) for v in validos])
print("\nobjetos por imagem no teste (sem difficult):", {k: int((n == k).sum()) for k in range(0, 6)},
      "≥6:", int((n >= 6).sum()), "máximo:", int(n.max()))

IMG = Path(__file__).resolve().parents[1] / "img"

# ---------------------------------------------------------------- receptive field (slide 12 e backup B9)
import matplotlib.pyplot as plt


if "rf" in PARTES:
    print("\nreceptive field teórico (r, passo):", {m: g["fim"][m] for m in g["MAPAS"]})
    amostra = g["teste"]["images"][:256]
    for mapa in ("layer2", "layer3", "layer4"):
        gm = g["campo_efetivo"](ssd, mapa, amostra)
        cy, cx = np.unravel_index(int(gm.argmax()), gm.shape)
        print(f"  {mapa}: efetivo (90% da massa) {g['lado_90'](gm)} px; pico em ({cx}, {cy}) px")
        plt.imsave(IMG / f"erf-{mapa}.png", (gm ** 0.5).numpy(), cmap="magma")
    print("gravado: img/erf-layer2.png, erf-layer3.png, erf-layer4.png (320 × 320, raiz quadrada do gradiente médio)")

# ---------------------------------------------------------------- rotulagem das anchors (slide 11)
# Cinco anchors do SSD na foto e a matriz de IoU com os dois gatos; a atribuição gulosa do d2l (14.4.3): o maior
# elemento da matriz, descartar a linha e a coluna, repetir; depois, as anchors restantes com IoU ≥ 0,5.
if "rotulagem" in PARTES:
    ANC = g["ANCHORS"]
    M = iou(ANC, GT)
    rng = torch.Generator().manual_seed(0)
    escolha = {
        "melhor do preto": int(M[:, 0].argmax()),
        "melhor do malhado": int(M[:, 1].argmax()),
        "2ª do malhado": int(M[:, 1].argsort(descending=True)[1]),
        "preto, IoU 0,3–0,5": int(((M[:, 0] > 0.3) & (M[:, 0] < 0.45)).nonzero()[0]),
        "longe": int(((M.max(1).values == 0) & g["canto_para_centro"](ANC)[:, 2].gt(0.2) & (ANC.min(1).values >= 0)
                        & (ANC.max(1).values <= 1)).nonzero()[-1]),
    }
    # ordem de apresentação A0…A4 (embaralhada para a atribuição gulosa não seguir a ordem das linhas)
    ordem = ["preto, IoU 0,3–0,5", "melhor do malhado", "longe", "melhor do preto", "2ª do malhado"]
    idx = torch.tensor([escolha[k] for k in ordem])
    X = M[idx].clone()
    print("\nrotulagem (5 anchors × 2 gatos; colunas: preto, malhado):")
    for k, (nome, i) in enumerate(zip(ordem, idx.tolist())):
        print(f"  A{k} ({nome:18s}) caixa {r3(ANC[i])}  IoU {r3(X[k])}")
    livre = X.clone()
    passos = []
    for _ in range(2):
        v = livre.max()
        a, b = divmod(int(livre.argmax()), 2)
        passos.append((a, b, float(v)))
        livre[a, :] = -1; livre[:, b] = -1
    print("  atribuição gulosa:", [(f"A{a}", ("preto", "malhado")[b], round(v, 3)) for a, b, v in passos])
    for k in range(5):
        if k not in [p[0] for p in passos]:
            b = int(X[k].argmax())
            print(f"  A{k}: melhor IoU {X[k, b]:.3f} com o {('preto', 'malhado')[b]} →",
                  "positiva" if X[k, b] >= 0.5 else "fundo")
    i = escolha["melhor do malhado"]
    print("  deslocamento-alvo da melhor do malhado:", r3(g["codificar"](ANC[i:i + 1], GT[1:2])[0]))
    cls, _ = g["rotular"](ANC, GT, torch.tensor([8, 8]))
    print(f"  foto inteira: {int((cls > 0).sum())} positivas, {int((cls == 0).sum())} de fundo")

# ---------------------------------------------------------------- amostras do VOC 2007 (slide 08)
# Quatro imagens do trainval com vários objetos e classes diferentes, na proporção original, com as caixas anotadas.
if "voc" in PARTES:
    from PIL import Image, ImageDraw, ImageFont
    tr = g["treino"]
    paleta = [(230, 120, 40), (60, 160, 90), (40, 150, 220), (220, 60, 60), (150, 70, 200), (200, 180, 40)]
    fonte = ImageFont.load_default(size=13)
    # escolhidas à mão entre as de 3–6 objetos e 2+ classes, em paisagem, sem rostos em primeiro plano
    escolhidas = [tr["ids"].index(i) for i in ("000579", "000699", "001263", "000880")]
    for n, k in enumerate(escolhidas):
        foto = Image.open(cc.VOC_ROOT / "JPEGImages" / f"{tr['ids'][k]}.jpg").convert("RGB")
        w, h = foto.size
        d = ImageDraw.Draw(foto)
        cores = {}
        for b, l, dif in zip(tr["boxes"][k].tolist(), tr["labels"][k].tolist(), tr["difficult"][k].tolist()):
            if dif:
                continue
            cor = cores.setdefault(l, paleta[len(cores) % len(paleta)])
            x1, y1, x2, y2 = b[0] * w, b[1] * h, b[2] * w, b[3] * h
            d.rectangle([x1, y1, x2, y2], outline=cor, width=3)
            nome = CLASSES[l - 1]
            tw = d.textlength(nome, font=fonte)
            d.rectangle([x1, max(0, y1 - 16), x1 + tw + 6, max(16, y1)], fill=cor)
            d.text((x1 + 3, max(0, y1 - 16) + 1), nome, fill="white", font=fonte)
        foto.save(IMG / f"voc-amostra-{n}.jpg", quality=88)
        print(f"gravado voc-amostra-{n}.jpg: {tr['ids'][k]} ({w}×{h}),",
              ", ".join(CLASSES[l - 1] for l, dif in zip(tr["labels"][k].tolist(), tr["difficult"][k].tolist()) if not dif))
    # contagens por classe no trainval (sem difficult) e tamanhos no teste
    cont = torch.bincount(torch.cat([l[~d] for l, d in zip(tr["labels"], tr["difficult"])]), minlength=21)[1:]
    print("objetos por classe (trainval, sem difficult):", dict(zip(CLASSES, cont.tolist())))
    lados = torch.cat([((b[v][:, 2:] - b[v][:, :2]) * s).prod(1).sqrt()
                       for b, v, s in zip(g["teste"]["boxes"], validos, g["teste"]["sizes"].float())])
    print(f"tamanhos no teste (√área): pequenos {(lados < 32).float().mean():.1%}, médios "
          f"{((lados >= 32) & (lados < 96)).float().mean():.1%}, grandes {(lados >= 96).float().mean():.1%}")

# ---------------------------------------------------------------- hard negatives na foto (slide 14)
# O SSD treinado (semente 0) na foto: das anchors de fundo, as 3 × (nº de positivas) de maior entropia cruzada — a regra
# do hard negative mining no treino. Desenhadas sobre a foto 320 × 320 (como a rede a vê).
if "hardneg" in PARTES:
    from PIL import Image, ImageDraw
    import torch.nn.functional as F
    ANC = g["ANCHORS"].to(cc.DEVICE)
    cls_alvo, _ = g["rotular"](ANC, GT.to(cc.DEVICE), torch.tensor([8, 8], device=cc.DEVICE))
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cc.AMP):
        scores, _ = ssd(x)
    scores = scores[0].float()
    ce = F.cross_entropy(scores, cls_alvo, reduction="none")
    pos, neg = cls_alvo > 0, cls_alvo == 0
    n_hard = 3 * int(pos.sum())
    perda_neg = ce.masked_fill(~neg, -1.0)
    hard = perda_neg.topk(n_hard).indices
    prob = scores.softmax(-1)
    print(f"\nhard negatives: {int(pos.sum())} positivas → {n_hard} negativas de maior perda (de {int(neg.sum())})")
    m = iou(ANC[hard].cpu(), GT)
    melhor = m.max(1).values
    print(f"  IoU com algum gato: mediana {melhor.median():.2f}; ≥ 0,3: {(melhor >= 0.3).sum()}; 0 (sem gato): {(melhor == 0).sum()}")
    print(f"  p(fundo) nelas: mediana {prob[hard, 0].median():.3f} (todas as de fundo: {prob[neg, 0].median():.4f})")
    cl = prob[hard, 1:].argmax(1).cpu() + 1
    print("  classe mais provável:", {CLASSES[c - 1]: int((cl == c).sum()) for c in cl.unique().tolist()})
    print(f"  perda: hard {ce[hard].sum():.1f} de {ce[neg].sum():.1f} ({ce[hard].sum() / ce[neg].sum():.0%}) do fundo; "
          f"o resto ({int(neg.sum()) - n_hard} anchors) {ce[neg].sum() - ce[hard].sum():.1f}")
    print("  as 12 piores (perda, classe prevista e probabilidade, IoU com um gato, caixa):")
    for i in hard[:12].tolist():
        c = int(prob[i, 1:].argmax()) + 1
        print(f"    {ce[i]:.2f}  {CLASSES[c - 1]:8s} {prob[i, c]:.2f}  IoU {float(iou(ANC[i:i+1].cpu(), GT).max()):.2f}  {r3(ANC[i].cpu())}")
    # figura: as 5 piores, com a classe prevista e a IoU com o gato; as caixas anotadas tracejadas (640 px, nítido)
    from PIL import ImageFont
    S2 = 640
    foto = Image.fromarray(g["foto"].permute(1, 2, 0).numpy()).convert("RGB").resize((S2, S2), Image.BICUBIC)
    escuro = Image.blend(foto, Image.new("RGB", foto.size, "black"), 0.3)
    d = ImageDraw.Draw(escuro)
    fonte = ImageFont.load_default(size=40)
    for b0 in GT.tolist():                                            # anotação: tracejado branco
        x1, y1, x2, y2 = [v * (S2 - 1) for v in b0]
        for k in range(int(x1), int(x2), 14):
            d.line([(k, y1), (min(k + 7, x2), y1)], fill="white", width=3); d.line([(k, y2), (min(k + 7, x2), y2)], fill="white", width=3)
        for k in range(int(y1), int(y2), 14):
            d.line([(x1, k), (x1, min(k + 7, y2))], fill="white", width=3); d.line([(x2, k), (x2, min(k + 7, y2))], fill="white", width=3)
    cores = [(240, 50, 50), (255, 140, 0), (255, 210, 0), (230, 80, 200), (80, 200, 255)]
    for n, i in enumerate(hard[:5].tolist()):
        x1, y1, x2, y2 = (ANC[i].clamp(0, 1) * (S2 - 1)).tolist()
        d.rectangle([x1, y1, x2, y2], outline=cores[n], width=5)
    for n, i in enumerate(hard[:5].tolist()):                          # números por cima de todas as caixas
        x1, y1, x2, y2 = (ANC[i].clamp(0, 1) * (S2 - 1)).tolist()
        lx, ly = (x2 - 34, y2 - 46) if n in (0, 4) else (x1 + 4, y1 + 2)
        d.rectangle([lx, ly, lx + 30, ly + 44], fill=cores[n])
        d.text((lx + 5, ly), str(n + 1), fill="black", font=fonte)
    escuro.save(IMG / "ssd-hard-negatives.png")
    print("gravado ssd-hard-negatives.png")
