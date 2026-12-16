"""Slides 22–25 (sintetizar imagens): figuras e números, a partir dos notebooks 21–24.

Uso (da raiz do workspace):  .venv/bin/python notebooks/slide22_25_sintese.py [partes...]
Partes: ddpm (slide 22), unet (slide 23), ldm (slide 24), dit (slides 25 e 02). Sem argumentos, todas.
Grava PNGs em img/ e imprime os valores que vão à mão para o main.tex.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

import cv_common as cc

NB = Path(__file__).resolve().parent
IMG = NB.parent / "img"
FOTO = IMG / "gatos.jpg"
PARTES = sys.argv[1:] or ["ddpm", "unet", "ldm", "dit"]
g = {"torch": torch, "nn": nn, "F": F, "cc": cc, "np": np, "math": __import__("math"), "plt": plt, "Image": Image}


def salvar(arr, nome):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(IMG / nome)
    print("gravado", nome)


if "ddpm" in PARTES:
    g["T"] = 1000
    cc.notebook_cells("21-ddpm/ddpm.ipynb", ["ddp-03", "ddp-05", "ddp-08", "ddp-10"], g)
    # processo forward na foto (cronograma linear do DDPM), 320 × 240
    img = Image.open(FOTO).convert("RGB").resize((320, 240))
    x0 = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 127.5 - 1
    torch.manual_seed(0)
    eps = torch.randn_like(x0)
    for tipo in ("linear", "cosseno"):
        c = g["cronograma"](tipo)
        for t in (0, 250, 500, 750, 999):
            xt = g["q_amostra"](x0[None], torch.tensor([t]), eps[None], c)[0]
            salvar(((xt.clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).numpy(), f"ddpm-{tipo}-t{t + 1}.png")
            print(f"  {tipo} t = {t + 1}: √ᾱ = {float(c['alpha_bar'][t].sqrt()):.2f}")
    # amostras 2D (3.000 pontos, mesmos limites em todas)
    dados = g["rolo"](3000, torch.Generator().manual_seed(0))

    def disperso(x, nome, cor="#1f5fa8"):
        fig = plt.figure(figsize=(2.2, 2.2), dpi=150)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.scatter(*x.cpu().numpy().T, s=0.9, c=cor, linewidths=0)
        ax.set_xlim(-2.05, 2.05); ax.set_ylim(-2.05, 2.05); ax.set_aspect("equal"); ax.axis("off")
        fig.savefig(IMG / nome, facecolor="white"); plt.close(fig)
        print("gravado", nome)

    disperso(dados, "ddpm-2d-dados.png", "#333333")
    torch.manual_seed(1)
    disperso(torch.randn(3000, 2), "ddpm-2d-ruido.png", "#888888")
    for nome, arq, com_t, tipo in (("base", "base", True, "linear"), ("a: sem embedding de t", "sem-t", False, "linear")):
        mod = g["Denoiser2D"](com_tempo=com_t).to(cc.DEVICE)
        mod.load_state_dict(torch.load(cc.ckpt_of("21-ddpm", "DDPM-2D", nome), map_location=cc.DEVICE))
        mod.eval()
        c = g["cronograma"](tipo)
        torch.manual_seed(0)
        disperso(g["amostrar_ddpm"](mod, 3000, c), f"ddpm-2d-{arq}.png")
        if nome == "base":
            for s in (20, 5):
                torch.manual_seed(0)
                disperso(g["amostrar_ddim"](mod, 3000, c, passos=s), f"ddpm-2d-ddim{s}.png")


if "unet" in PARTES:
    g["T"] = T = 1000
    cc.notebook_cells("21-ddpm/ddpm.ipynb", ["ddp-05", "ddp-08", "ddp-10"], g)
    cc.notebook_cells("22-unet-denoiser/unet_denoiser.ipynb", ["und-05", "und-08"], g)
    C_LIN = g["cronograma"]("linear")

    def grade(x, nome, lado=4):
        """lado × lado amostras em [-1, 1], cada uma ampliada 4× (vizinho mais próximo), 1 px de branco entre elas."""
        x = ((x[: lado * lado].float().clamp(-1, 1) + 1) * 127.5).round().byte().cpu()
        x = x.repeat_interleave(4, -1).repeat_interleave(4, -2)                       # (n, 3, 128, 128)
        s = x.shape[-1]
        out = np.full((lado * (s + 2) - 2, lado * (s + 2) - 2, 3), 255, np.uint8)
        for k, im in enumerate(x):
            r, c = divmod(k, lado)
            out[r * (s + 2):r * (s + 2) + s, c * (s + 2):c * (s + 2) + s] = im.permute(1, 2, 0).numpy()
        salvar(out, nome)

    modelos = {}
    for nome, arq, kw in (("U-Net de difusão", "base", {}), ("a: sem timestep embedding", "sem-t", {"tempo": False}),
                          ("b: sem skip connections", "sem-skip", {"skip": False})):
        m = g["UNetDifusao"](**kw).to(cc.DEVICE)
        m.load_state_dict(torch.load(cc.ckpt_of("22-unet-denoiser", "UNetDifusao", nome), map_location=cc.DEVICE))
        modelos[arq] = m.eval()
        # as mesmas 64 amostras da seção 5 do notebook (DDIM 100, semente 1); o slide usa as 16 primeiras
        torch.manual_seed(1)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cc.AMP):
            x = g["amostrar_ddim"](m, 64, C_LIN, 100, dim=(3, 32, 32))
        grade(x, f"unet-amostras-{arq}.png")

    # trajetória de x̂0 (a mesma da seção 6 do notebook: semente 4, 6 amostras, DDPM 1.000 passos)
    torch.manual_seed(4)
    b_, a_, ab = (C_LIN[k].to(cc.DEVICE) for k in ("beta", "alpha", "alpha_bar"))
    x = torch.randn(6, 3, 32, 32, device=cc.DEVICE)
    with torch.no_grad():
        for t in range(T - 1, -1, -1):
            eps = modelos["base"](x, torch.full((6,), t, device=cc.DEVICE))
            if t in (999, 750, 500, 300, 150, 0):
                x0 = ((x - (1 - ab[t]).sqrt() * eps) / ab[t].sqrt()).clamp(-1, 1)
                for k in range(6):
                    im = ((x0[k] + 1) * 127.5).round().byte().cpu().repeat_interleave(4, -1).repeat_interleave(4, -2)
                    salvar(im.permute(1, 2, 0).numpy(), f"unet-x0-{k}-t{t + 1}.png")
            x = (x - b_[t] / (1 - ab[t]).sqrt() * eps) / a_[t].sqrt()
            if t > 0:
                x = x + b_[t].sqrt() * torch.randn_like(x)


if "ldm" in PARTES:
    from diffusers import AutoencoderKL
    import torchvision
    g["T"] = T = 1000
    g["vae"] = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(cc.DEVICE).eval().requires_grad_(False)
    g["ESCALA"] = 0.18215
    cc.notebook_cells("21-ddpm/ddpm.ipynb", ["ddp-05", "ddp-08", "ddp-10"], g)
    cc.notebook_cells("22-unet-denoiser/unet_denoiser.ipynb", ["und-05", "und-08"], g)
    cc.notebook_cells("23-latent-diffusion/latent_diffusion.ipynb", ["ldm-03", "ldm-08"], g)
    C_LIN = g["cronograma"]("linear")
    # a foto como no notebook (lado menor 256, recorte central 256 × 256), os 4 canais do latente e a reconstrução
    tf = torchvision.transforms.Compose([torchvision.transforms.Resize(256), torchvision.transforms.CenterCrop(256),
                                         torchvision.transforms.ToTensor()])
    foto = tf(Image.open(FOTO).convert("RGB"))[None].to(cc.DEVICE) * 2 - 1
    zf = g["codificar"](foto)
    rec = g["decodificar"](zf)
    para_png = lambda x: ((x[0].float().cpu() + 1) * 127.5).permute(1, 2, 0).numpy()
    salvar(para_png(foto), "ldm-foto.png")
    salvar(para_png(rec), "ldm-reconstrucao.png")
    print(f"  reconstrução da foto: {g['psnr'](rec, foto):.1f} dB")
    for k in range(4):
        z = zf[0, k].cpu().numpy().repeat(8, 0).repeat(8, 1)
        plt.imsave(IMG / f"ldm-latente-{k + 1}.png", z, cmap="RdBu")
        print("gravado", f"ldm-latente-{k + 1}.png")
    # amostras: as mesmas da seção 5 do notebook (40 = 4 por classe, semente 2, DDIM 50), com w = 1, 2 e 4
    modelo = g["UNetCondicionada"](base=64).to(cc.DEVICE)
    modelo.load_state_dict(torch.load(cc.ckpt_of("23-latent-diffusion", "LatentDiffusion", "U-Net latente condicionada"),
                                      map_location=cc.DEVICE))
    modelo.eval()
    y = torch.arange(40, device=cc.DEVICE) % 10
    for w in (1.0, 2.0, 4.0):
        torch.manual_seed(2)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z = g["amostrar_ddim"](g["guiado"](modelo, w, y), 40, C_LIN, 50, dim=(4, 32, 32))
        x = g["decodificar"](z.float())
        for i in range(20):                                                  # as 2 primeiras de cada classe
            salvar(para_png(x[i:i + 1]), f"ldm-w{w:.0f}-c{i % 10}-{i // 10}.png")


if "dit" in PARTES:
    from diffusers import AutoencoderKL, DiTPipeline, DPMSolverMultistepScheduler
    g["T"] = T = 1000
    g["vae"] = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(cc.DEVICE).eval().requires_grad_(False)
    g["ESCALA"] = 0.18215
    cc.notebook_cells("21-ddpm/ddpm.ipynb", ["ddp-05", "ddp-08", "ddp-10"], g)
    cc.notebook_cells("22-unet-denoiser/unet_denoiser.ipynb", ["und-05", "und-08"], g)
    cc.notebook_cells("23-latent-diffusion/latent_diffusion.ipynb", ["ldm-03", "ldm-08"], g)
    cc.notebook_cells("24-dit/dit.ipynb", ["dit-03", "dit-06"], g)
    C_LIN = g["cronograma"]("linear")
    para_png = lambda x: ((x[0].float().cpu() + 1) * 127.5).permute(1, 2, 0).numpy()
    # (o notebook 24 grava como "LatentDiffusion/<nome>": o ARCH vem das células do notebook 23)
    # DiT-S/2 e DiT-S/4: as mesmas 40 amostras da seção 3 do notebook (semente 2, DDIM 50, w = 4) — o mesmo ruído inicial
    # das amostras da U-Net latente do slide 24
    y = torch.arange(40, device=cc.DEVICE) % 10
    for nome, arq, p in (("DiT-S/2", "s2", 2), ("a: DiT-S/4", "s4", 4)):
        m = g["DiT"](p=p).to(cc.DEVICE)
        m.load_state_dict(torch.load(cc.ckpt_of("24-dit", "LatentDiffusion", nome), map_location=cc.DEVICE))
        m.eval()
        torch.manual_seed(2)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z = g["amostrar_ddim"](g["guiado"](m, 4.0, y), 40, C_LIN, 50, dim=(4, 32, 32))
        x = g["decodificar"](z.float())
        for i in range(20):
            salvar(para_png(x[i:i + 1]), f"dit-{arq}-w4-c{i % 10}-{i // 10}.png")
        del m
    # DiT-XL/2 dos autores, classe 281 (tabby cat): as mesmas 8 imagens da seção 4 do notebook
    pipe = DiTPipeline.from_pretrained("facebook/DiT-XL-2-256", torch_dtype=torch.float16).to(cc.DEVICE)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    gen = torch.Generator(device=cc.DEVICE).manual_seed(0)
    imgs = pipe(class_labels=[281] * 8, num_inference_steps=25, guidance_scale=4.0, generator=gen).images
    for k, im in enumerate(imgs):
        im.save(IMG / f"dit-xl-tabby-{k}.png")
        im.crop((0, 32, 256, 224)).save(IMG / f"dit-xl-tabby-{k}-43.png")                 # recorte 4:3 (slide 02)
        print("gravado", f"dit-xl-tabby-{k}.png")
