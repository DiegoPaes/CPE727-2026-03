"""Figuras e contas dos slides de backup B1–B8 (só CPU, sem treino).

Partes (argumento; sem argumento, todas):
  vgg        B1: parâmetros e MACs da VGG-11 com pares 3×3 × a mesma rede com uma 5×5 no lugar de cada par
  ddpm       B5: o peso λ_t que o L_simple descarta (cronograma linear, T = 1000), em coordenadas para o TikZ
  tabuleiro  B7: grava img/tab-*.png — a contagem de sobreposições (k = 3 e k = 4, stride 2) e uma transposed conv
             k = 64 / stride 32 (a da FCN-32s) com início aleatório × bilinear, num mapa 10 × 10 da foto
  gate       B8: parâmetros de uma U-Net com e sem attention gates (larguras 64…1024 e 16…256)

Uso: .venv/bin/python notebooks/slideB1_B8_backup.py [parte ...]
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

RAIZ = Path(__file__).resolve().parents[1]
IMG = RAIZ / "img"


def vgg():
    # VGG-11 (configuração A): blocos (nº de convs, canais); entrada 224, cada bloco termina em max pooling
    blocos = [(1, 64), (1, 128), (2, 256), (2, 512), (2, 512)]

    def conta(k_par):
        c_in, lado, par, mac = 3, 224, 0, 0
        for n, c in blocos:
            ks = [3] * n if n == 1 or k_par == 3 else [5]       # o par de 3×3 vira uma 5×5
            for k in ks:
                p = k * k * c_in * c + c
                par += p
                mac += k * k * c_in * c * lado * lado
                c_in = c
            lado //= 2
        return par, mac

    for k in (3, 5):
        p, m = conta(k)
        print(f"VGG-11, pares {'3×3+3×3' if k == 3 else 'uma 5×5'}: convs {p / 1e6:.2f} M parâmetros, {m / 1e9:.2f} G MACs, "
              f"{sum(n if k == 3 else 1 for n, _ in blocos)} camadas de conv")


def ddpm():
    T = 1000
    beta = torch.linspace(1e-4, 0.02, T, dtype=torch.float64)
    alfa = 1 - beta
    abar = torch.cumprod(alfa, 0)
    # peso do termo L_{t-1} do bound com σ_t² = β_t: λ_t = β_t² / (2 σ_t² α_t (1 − ᾱ_t)) = β_t / (2 α_t (1 − ᾱ_t))
    lam = beta / (2 * alfa * (1 - abar))
    ts = [1, 2, 3, 5, 10, 20, 50, 100, 200, 400, 600, 800, 1000]
    print("t, λ_t, log10 λ_t:")
    for t in ts:
        print(f"  {t:5d}  {lam[t - 1].item():.4g}  {np.log10(lam[t - 1].item()):+.3f}")
    print("λ_1 / λ_1000 =", f"{(lam[0] / lam[-1]).item():.0f}")


def bilinear(k):
    f = (k + 1) // 2
    c = f - 1 if k % 2 == 1 else f - 0.5
    og = np.ogrid[:k, :k]
    return torch.tensor((1 - abs(og[0] - c) / f) * (1 - abs(og[1] - c) / f), dtype=torch.float32)


def salvar(arr, nome, escala=1):
    arr = np.clip(arr, 0, 1)
    img = Image.fromarray((arr * 255).astype(np.uint8))
    if escala != 1:
        img = img.resize((img.width * escala, img.height * escala), Image.NEAREST)
    img.save(IMG / nome)
    print("gravado", nome, img.size)


def tabuleiro():
    import matplotlib
    cmap = matplotlib.colormaps["Blues"]
    # 1) quantas vezes cada pixel de saída recebe um carimbo: entrada e kernel de uns
    for k in (3, 4):
        x = torch.ones(1, 1, 8, 8)
        y = F.conv_transpose2d(x, torch.ones(1, 1, k, k), stride=2)[0, 0]
        y = y[k:k + 8, k:k + 8]                                              # o interior, longe da borda
        print(f"k = {k}, stride 2: valores no interior {sorted(set(y.flatten().tolist()))}")
        salvar(cmap(0.15 + 0.85 * y.numpy() / 4)[..., :3], f"tab-sobreposicao-k{k}.png", escala=24)
    # 2) mesmo com k = 4 (sobreposição uniforme), pesos quaisquer: três transposed convs k = 4 / stride 2 (×8) com a
    #    init padrão do PyTorch, numa entrada constante 16 × 16; contra três (nearest ×2 + conv 3×3), também aleatórias
    #    (o "resize-convolution" de Odena et al., 2016). Uma entrada constante deveria dar uma saída constante.
    torch.manual_seed(0)
    tconv = nn.Sequential(*[nn.ConvTranspose2d(8 if i else 1, 8 if i < 2 else 1, 4, stride=2, padding=1) for i in range(3)])
    resize = nn.Sequential(*[m for i in range(3) for m in (nn.Upsample(scale_factor=2, mode="nearest"),
                             nn.Conv2d(8 if i else 1, 8 if i < 2 else 1, 3, padding=1, padding_mode="replicate"))])
    x = torch.ones(1, 1, 16, 16)
    with torch.no_grad():
        yt, yr = tconv(x)[0, 0, 40:88, 40:88], resize(x)[0, 0, 40:88, 40:88]          # 48 × 48 do interior
    for nome, y in (("transposed conv", yt), ("resize + conv", yr)):
        print(f"{nome}: desvio / |média| no interior = {y.std().item() / y.mean().abs().item():.3f}")
    esc = (yt - yt.mean()).abs().max()
    for nome, y in (("tconv", yt), ("resize", yr)):
        salvar(cmap(0.55 + 0.45 * ((y - y.mean()) / esc).numpy())[..., :3], f"tab-constante-{nome}.png", escala=4)
    # 3) a transposed conv da FCN-32s (k = 64, stride 32, padding 16) num mapa 8 × 10 da foto: bilinear × aleatória
    foto = Image.open(IMG / "gatos.jpg").convert("RGB").resize((320, 256), Image.LANCZOS)
    x = torch.tensor(np.asarray(foto), dtype=torch.float32).permute(2, 0, 1)[None] / 255
    pequeno = F.interpolate(x, size=(8, 10), mode="area")                     # 8 × 10: ×32 = 256 × 320
    w_bil = bilinear(64)[None, None].repeat(3, 1, 1, 1)
    camada = nn.ConvTranspose2d(3, 3, 64, stride=32, padding=16, groups=3, bias=False)  # init padrão do PyTorch
    with torch.no_grad():
        y_bil = F.conv_transpose2d(pequeno, w_bil, stride=32, padding=16, groups=3)
        y_ale = camada(pequeno)
    e = np.repeat(np.repeat(pequeno[0].permute(1, 2, 0).numpy(), 32, 0), 32, 1)[16:-16, 16:-16]
    salvar(e, "tab-entrada.png")                                              # mesmo recorte das saídas
    salvar(y_bil[0, :, 16:-16, 16:-16].permute(1, 2, 0).numpy(), "tab-bilinear.png")
    a = y_ale[0, :, 16:-16, 16:-16].permute(1, 2, 0).numpy()
    salvar((a - a.min()) / (a.max() - a.min()), "tab-aleatorio.png")


def gate():
    class DuplaConv(nn.Sequential):
        def __init__(self, a, b):
            super().__init__(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                             nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

    class Gate(nn.Module):
        # Oktay et al. (2018): α = σ(ψᵀ ReLU(W_x x + W_g g)); x̂ = α · x
        def __init__(self, c_x, c_g, c_int):
            super().__init__()
            self.wx = nn.Conv2d(c_x, c_int, 1, stride=2, bias=False)
            self.wg = nn.Conv2d(c_g, c_int, 1)
            self.psi = nn.Conv2d(c_int, 1, 1)

    def unet(base, com_gate):
        c = [base * 2 ** k for k in range(5)]
        m = nn.ModuleList([DuplaConv(3, c[0])] + [DuplaConv(c[k - 1], c[k]) for k in range(1, 5)])
        for k in range(4, 0, -1):
            m.append(nn.ConvTranspose2d(c[k], c[k - 1], 2, stride=2))
            m.append(DuplaConv(2 * c[k - 1], c[k - 1]))
            if com_gate:
                m.append(Gate(c[k - 1], c[k], c[k - 1] // 2))
        m.append(nn.Conv2d(c[0], 1, 1))
        return sum(p.numel() for p in m.parameters())

    for base in (64, 16):
        sem, com = unet(base, False), unet(base, True)
        print(f"U-Net base {base}: {sem / 1e6:.2f} M; com gates {com / 1e6:.2f} M (+{com - sem:,} = {100 * (com - sem) / sem:.1f}%)")


PARTES = {"vgg": vgg, "ddpm": ddpm, "tabuleiro": tabuleiro, "gate": gate}
if __name__ == "__main__":
    for p in sys.argv[1:] or PARTES:
        print(f"== {p}")
        PARTES[p]()
