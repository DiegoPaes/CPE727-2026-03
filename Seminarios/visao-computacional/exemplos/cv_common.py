"""Código compartilhado pelos notebooks (AlexNet, VGG, NiN, GoogLeNet, ResNet, aumento de dados, transfer learning).

O que muda de um notebook para outro é só a arquitetura; dados, laço de treino,
resumo camada a camada, execução dos experimentos e gráficos ficam aqui, iguais
para todos — assim a comparação entre as redes é justa (mesmos dados, mesma
receita de treino, mesmas métricas).

`train_one_epoch` e `evaluate` são as versões escritas no notebook 01 (AlexNet), com o forward em
precisão mista (bfloat16, `AMP`).

Experimentos
------------
Cada notebook declara uma lista de `Experiment` e chama `run_experiments`. Cada
execução (experimento × semente) é gravada em `notebooks/resultados.json`, com o
histórico completo por época; ao rodar o notebook de novo, execuções já gravadas
são lidas do arquivo em vez de treinadas outra vez (use `force=True` para refazer).

Variável de ambiente `CV_QUICK=1`: modo de teste rápido (poucas imagens, 2 épocas,
resultados num arquivo à parte) — serve para checar que o notebook roda do começo
ao fim antes de gastar horas de GPU.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NOTEBOOKS = Path(__file__).resolve().parent
DATA = NOTEBOOKS / "data"
QUICK = os.environ.get("CV_QUICK") == "1"
os.environ.setdefault("HF_HOME", str(DATA / "hf"))  # pesos do Hugging Face (DETR, Mask2Former, SAM, DiT) em notebooks/data/hf
# Precisão mista (bfloat16) no forward: metade da memória de ativações e ~2× mais rápido numa RTX 4090.
# Vale para todas as redes, então a comparação continua justa. CV_AMP=0 desliga.
AMP = DEVICE == "cuda" and os.environ.get("CV_AMP", "1") == "1"
RESULTS = NOTEBOOKS / ("resultados_quick.json" if QUICK else "resultados.json")
LOG = NOTEBOOKS / "logs" / ("quick.log" if QUICK else "treino.log")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # estatísticas da ImageNet

# Receita de treino comum a todas as redes (a da AlexNet, §5 do artigo; a VGG usa a mesma, §3.1).
EPOCHS = 2 if QUICK else 40
BATCH = 128
LR = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
PATIENCE = 3  # épocas sem melhora na validação antes de dividir o lr por 10

IMAGEWOOF_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-320.tgz"
IMAGEWOOF_NAMES = {  # wnid → raça (README do fast.ai)
    "n02086240": "Shih-Tzu", "n02087394": "Rhodesian ridgeback", "n02088364": "beagle",
    "n02089973": "English foxhound", "n02093754": "Border terrier", "n02096294": "Australian terrier",
    "n02099601": "golden retriever", "n02105641": "Old English sheepdog", "n02111889": "Samoyed",
    "n02115641": "dingo",
}


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def log(msg: str) -> None:
    """Imprime e acrescenta ao log de treino (útil para acompanhar uma execução longa)."""
    print(msg, flush=True)
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a") as f:
        f.write(f"{time.strftime('%H:%M:%S')}  {msg}\n")


# ----------------------------------------------------------------------------- dados
def _resize_for(crop: int) -> int:
    """Lado menor antes do recorte: 256 para 224/227 (artigos); proporcional para outros tamanhos."""
    return 256 if crop in (224, 227) else round(crop * 256 / 224)


def transforms_for(crop: int, augment: str = "paper"):
    """Pré-processamento de treino e de validação.

    augment:
      - "paper": lado menor redimensionado, recorte aleatório e espelhamento (AlexNet §4.1);
      - "flip":  só o espelhamento horizontal (recorte central, como na validação);
      - "crop":  só o recorte aleatório (sem espelhamento);
      - "color": "paper" + variação de brilho, contraste, saturação e matiz;
      - "randaugment": "paper" + RandAugment (Cubuk et al., 2020; 2 operações, magnitude 9);
      - "strong": recorte com escala aleatória, cores, rotação e apagamento aleatório;
      - "none":  só o recorte central, igual à validação.
    """
    resize = _resize_for(crop)
    norm = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    val_tf = transforms.Compose([transforms.Resize(resize), transforms.CenterCrop(crop), *norm])
    if augment == "paper":
        train_tf = transforms.Compose([transforms.Resize(resize), transforms.RandomCrop(crop),
                                       transforms.RandomHorizontalFlip(), *norm])
    elif augment == "flip":
        train_tf = transforms.Compose([transforms.Resize(resize), transforms.CenterCrop(crop),
                                       transforms.RandomHorizontalFlip(), *norm])
    elif augment == "crop":
        train_tf = transforms.Compose([transforms.Resize(resize), transforms.RandomCrop(crop), *norm])
    elif augment == "color":
        train_tf = transforms.Compose([transforms.Resize(resize), transforms.RandomCrop(crop),
                                       transforms.RandomHorizontalFlip(),
                                       transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
                                       *norm])
    elif augment == "randaugment":
        train_tf = transforms.Compose([transforms.Resize(resize), transforms.RandomCrop(crop),
                                       transforms.RandomHorizontalFlip(),
                                       transforms.RandAugment(num_ops=2, magnitude=9), *norm])
    elif augment == "strong":
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(crop, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.RandomRotation(degrees=10),
            *norm,
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
        ])
    elif augment == "none":
        train_tf = val_tf
    else:
        raise ValueError(f"augment desconhecido: {augment}")
    return train_tf, val_tf


def _imagewoof_root() -> Path:
    root = DATA / "imagewoof2-320"
    if not root.exists():
        from torchvision.datasets.utils import download_and_extract_archive
        download_and_extract_archive(IMAGEWOOF_URL, download_root=str(DATA))
    return root


EUROSAT_TRAIN, EUROSAT_VAL = 500, 250  # imagens por classe (de 2.000–3.000), sorteio fixo


def eurosat_split(seed: int = 0):
    """Divisão fixa e estratificada da EuroSAT (não há divisão oficial): índices de treino e de validação."""
    ds = datasets.EuroSAT(DATA, download=not (DATA / "eurosat").exists())
    rng = np.random.default_rng(seed)
    targets = np.array(ds.targets)
    train_idx, val_idx = [], []
    for c in range(len(ds.classes)):
        idx = rng.permutation(np.flatnonzero(targets == c))
        train_idx += idx[:EUROSAT_TRAIN].tolist()
        val_idx += idx[EUROSAT_TRAIN:EUROSAT_TRAIN + EUROSAT_VAL].tolist()
    return sorted(train_idx), sorted(val_idx), ds.classes


def subset_fraction(ds, fraction: float, seed: int = 0):
    """Uma fração fixa do conjunto de treino (sorteio com semente fixa: o mesmo subconjunto em todas as execuções)."""
    n = len(ds)
    idx = np.random.default_rng(seed).permutation(n)[:round(n * fraction)]
    return Subset(ds, sorted(idx.tolist()))


def datasets_for(crop: int = 224, augment: str = "paper", dataset: str = "imagenette", fraction: float = 1.0):
    train_tf, val_tf = transforms_for(crop, augment)
    if dataset == "imagenette":
        download = not (DATA / "imagenette2-320").exists()
        train_ds = datasets.Imagenette(DATA, split="train", size="320px", download=download, transform=train_tf)
        val_ds = datasets.Imagenette(DATA, split="val", size="320px", transform=val_tf)
        classes = [names[0] for names in train_ds.classes]
    elif dataset == "imagewoof":
        root = _imagewoof_root()
        train_ds = datasets.ImageFolder(root / "train", transform=train_tf)
        val_ds = datasets.ImageFolder(root / "val", transform=val_tf)
        classes = [IMAGEWOOF_NAMES.get(c, c) for c in train_ds.classes]
    elif dataset == "eurosat":
        train_idx, val_idx, classes = eurosat_split()
        train_ds = Subset(datasets.EuroSAT(DATA, transform=train_tf), train_idx)
        val_ds = Subset(datasets.EuroSAT(DATA, transform=val_tf), val_idx)
    else:
        raise ValueError(f"dataset desconhecido: {dataset}")
    if fraction < 1.0:
        train_ds = subset_fraction(train_ds, fraction)
    if QUICK:  # poucas imagens, espalhadas pelas classes
        train_ds = Subset(train_ds, range(0, len(train_ds), len(train_ds) // 256))
        val_ds = Subset(val_ds, range(0, len(val_ds), len(val_ds) // 256))
    return train_ds, val_ds, classes


def imagenette_loaders(crop: int = 224, batch: int = BATCH, workers: int = 8, augment: str = "paper",
                       dataset: str = "imagenette", fraction: float = 1.0):
    """DataLoaders de treino e validação (Imagenette 320px; dataset="imagewoof" ou "eurosat" para os outros)."""
    train_ds, val_ds, classes = datasets_for(crop, augment, dataset, fraction)
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=workers,
                          pin_memory=True, drop_last=True, persistent_workers=True)
    val_dl = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=workers,
                        pin_memory=True, persistent_workers=True)
    return train_dl, val_dl, classes


def denormalize(img: torch.Tensor) -> torch.Tensor:
    """Desfaz a normalização (C, H, W) → (H, W, C) em [0, 1], para mostrar."""
    mean, std = torch.tensor(MEAN)[:, None, None], torch.tensor(STD)[:, None, None]
    return (img.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0)


def show_batch(images, labels, classes, preds=None, n=8):
    fig, axes = plt.subplots(1, n, figsize=(2.2 * n, 2.6))
    for k, (ax, img, y) in enumerate(zip(axes, images, labels)):
        ax.imshow(denormalize(img))
        title = classes[y] if preds is None else f"{classes[preds[k]]}\n(real: {classes[y]})"
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------- inspeção
def summarize(model: nn.Module, input_size=(1, 3, 224, 224), show: bool = True):
    """Forma de saída e parâmetros de cada camada "folha" (sem submódulos)."""
    rows, hooks = [], []

    def hook(module, inp, out):
        n = sum(p.numel() for p in module.parameters(recurse=False))
        rows.append((module.__class__.__name__, tuple(out.shape[1:]), n))

    for m in model.modules():
        if next(m.children(), None) is None:  # camada folha
            hooks.append(m.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(input_size, device=next(model.parameters()).device))
    model.train(was_training)
    for h in hooks:
        h.remove()
    total = sum(r[2] for r in rows)
    if show:
        print(f"{'camada':<20}{'saída':<20}{'parâmetros':>14}")
        for name, shape, n in rows:
            print(f"{name:<20}{str(shape):<20}{n:>14,}")
        print(f"{'TOTAL':<40}{total:>14,}")
    return out, total


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_weights(model: nn.Module) -> int:
    """Só os pesos (sem bias) das convoluções e Linear: não muda ao acrescentar BatchNorm ou usar bias=False."""
    return sum(m.weight.numel() for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear)))


def count_macs(model: nn.Module, input_size=(1, 3, 224, 224)) -> int:
    """Multiplicações-acumulações de um forward (inferência, uma imagem)."""
    from torch.utils.flop_counter import FlopCounterMode
    was_training = model.training
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(torch.zeros(input_size, device=next(model.parameters()).device))
    model.train(was_training)
    return counter.get_total_flops() // 2


def init_he_(model: nn.Module, mode: str = "fan_in") -> nn.Module:
    """Inicialização de He (2015) nas convoluções; N(0, 0,01) nas Linear; bias zero."""
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode=mode, nonlinearity="relu")
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
        else:
            continue
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    return model


def resnet18(num_classes: int = 10, pretrained: bool = False) -> nn.Module:
    """A ResNet-18 padrão dos notebooks (a do torchvision: mesmas formas de pesos que a do notebook 06).

    pretrained=False: inicialização de He (`fan_out`), como no notebook 06.
    pretrained=True:  pesos do ImageNet-1k (IMAGENET1K_V1) e uma head nova com `num_classes` saídas.
    """
    from torchvision.models import ResNet18_Weights
    from torchvision.models import resnet18 as tv_resnet18
    if not pretrained:
        return init_he_(tv_resnet18(num_classes=num_classes), mode="fan_out")
    model = tv_resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    nn.init.normal_(model.fc.weight, 0, 0.01)
    nn.init.zeros_(model.fc.bias)
    return model


# ----------------------------------------------------------------------------- treino
def _logits(outputs):
    # Redes com classificadores auxiliares devolvem (principal, aux1, aux2) no modo de treino.
    return outputs[0] if isinstance(outputs, (tuple, list)) else outputs


def train_one_epoch(model, loader, optimizer, loss_fn, mix=None):
    """Uma época de treino. `mix(images, labels) → (images, targets)` mistura o batch (mixup, CutMix):
    a perda usa os alvos misturados; a acurácia de treino, os rótulos originais."""
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        targets = labels
        if mix is not None:
            images, targets = mix(images, labels)
        optimizer.zero_grad()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=AMP):
            outputs = model(images)
            loss = loss_fn(outputs, targets)
        total_loss += loss.item() * images.size(0)
        _, preds = torch.max(_logits(outputs), 1)
        total_correct += (preds == labels).sum().item()
        total_samples += images.size(0)
        loss.backward()
        optimizer.step()
    return total_loss / total_samples, total_correct / total_samples


def evaluate(model, loader, loss_fn):
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=AMP):
                outputs = model(images)
                loss = loss_fn(outputs, labels)
            total_loss += loss.item() * images.size(0)
            _, preds = torch.max(_logits(outputs), 1)
            total_correct += (preds == labels).sum().item()
            total_samples += images.size(0)
    return total_loss / total_samples, total_correct / total_samples


def aux_loss(weight: float = 0.3):
    """Perda da GoogLeNet com classificadores auxiliares: principal + weight × (aux1 + aux2) (§5)."""
    ce = nn.CrossEntropyLoss()

    def loss_fn(outputs, labels):
        if isinstance(outputs, (tuple, list)):
            main, *aux = outputs
            return ce(main, labels) + weight * sum(ce(a, labels) for a in aux)
        return ce(outputs, labels)

    return loss_fn


def fit(model, train_dl, val_dl, epochs: int = EPOCHS, lr: float = LR, momentum: float = MOMENTUM,
        weight_decay: float = WEIGHT_DECAY, patience: int = PATIENCE, ckpt: str | Path | None = "best.pt",
        loss_fn=None, tag: str = "", mix=None, param_groups=None):
    """Receita da AlexNet: SGD + momentum, lr ÷10 quando a validação estagna (ReduceLROnPlateau).

    `param_groups(model, lr) → [{"params": ..., "lr": ...}, ...]`: lr diferente por grupo (ex.: head × backbone);
    só os parâmetros com requires_grad entram no otimizador. Para se a perda virar nan/inf (divergência).
    """
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    groups = param_groups(model, lr) if param_groups else [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(groups, lr=lr, momentum=momentum, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.1, patience=patience)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": [], "time": []}
    best = 0.0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tl, ta = train_one_epoch(model, train_dl, optimizer, loss_fn, mix=mix)
        vl, va = evaluate(model, val_dl, loss_fn)
        scheduler.step(va)
        dt = time.time() - t0
        for k, v in zip(history, (tl, ta, vl, va, optimizer.param_groups[0]["lr"], dt)):
            history[k].append(v)
        if va > best:
            best = va
            if ckpt:
                torch.save(model.state_dict(), ckpt)
        lrs = "/".join(f"{g['lr']:.0e}" for g in optimizer.param_groups)
        log(f"{tag}época {epoch:2d}  treino {tl:.3f}/{ta:.1%}  validação {vl:.3f}/{va:.1%}  "
            f"lr {lrs}  ({dt:.0f}s)")
        if not math.isfinite(tl):
            log(f"{tag}a perda divergiu (nan/inf) — treino interrompido")
            break
    log(f"{tag}melhor acurácia de validação: {best:.1%}")
    return history


# ----------------------------------------------------------------------------- experimentos
@dataclass
class Experiment:
    """Uma configuração de treino. `build` devolve o modelo já inicializado (na CPU)."""
    name: str
    build: Callable[[], nn.Module]
    note: str = ""
    crop: int = 224
    augment: str = "paper"
    dataset: str = "imagenette"
    epochs: int = EPOCHS
    lr: float = LR
    momentum: float = MOMENTUM
    weight_decay: float = WEIGHT_DECAY
    loss_fn: Callable | None = None
    seeds: tuple[int, ...] = (0,)
    keep: bool = False  # guardar o melhor checkpoint (para as análises)
    main: bool = False  # versão "principal" da arquitetura (vai para a comparação do slide 03)
    fraction: float = 1.0  # fração do conjunto de treino (sorteio fixo)
    mix: Callable | None = None  # mistura de batches no treino (mixup, CutMix)
    param_groups: Callable | None = None  # lr por grupo de parâmetros (ex.: head × backbone)
    patience: int = PATIENCE  # épocas sem melhora antes de dividir o lr por 10

    def config(self) -> dict:
        cfg = {"crop": self.crop, "augment": self.augment, "dataset": self.dataset, "epochs": self.epochs,
               "lr": self.lr, "momentum": self.momentum, "weight_decay": self.weight_decay, "amp": AMP}
        # os campos novos só entram quando usados: os resultados já gravados continuam valendo
        if self.fraction != 1.0:
            cfg["fraction"] = self.fraction
        if self.mix is not None:
            cfg["mix"] = _fn_name(self.mix)
        if self.param_groups is not None:
            cfg["param_groups"] = _fn_name(self.param_groups)
        if self.patience != PATIENCE:
            cfg["patience"] = self.patience
        return cfg


def _fn_name(fn) -> str:
    """Nome estável de uma função (ou functools.partial) para identificar a configuração."""
    if hasattr(fn, "func"):
        args = ", ".join([*map(repr, fn.args), *(f"{k}={v!r}" for k, v in fn.keywords.items())])
        return f"{fn.func.__name__}({args})"
    return fn.__name__


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def ckpt_path(arch: str, name: str, seed: int = 0) -> Path:
    """Onde fica o checkpoint de um experimento com keep=True (pasta checkpoints/ do notebook)."""
    folder = Path.cwd() / ("checkpoints_quick" if QUICK else "checkpoints")
    folder.mkdir(exist_ok=True)
    return folder / f"{_slug(arch)}_{_slug(name)}_s{seed}.pt"


def load_results() -> dict:
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else {}


def _save_results(results: dict) -> None:
    tmp = RESULTS.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    tmp.replace(RESULTS)


def run_experiments(arch: str, experiments: list[Experiment], force: bool = False, workers: int = 8) -> None:
    """Treina, em série, cada experimento × semente que ainda não está em resultados.json."""
    loaders = {}
    for exp in experiments:
        key = f"{arch}/{exp.name}"
        for seed in exp.seeds:
            results = load_results()
            entry = results.get(key)
            done = entry and entry.get("config") == exp.config() and str(seed) in entry.get("runs", {})
            ckpt = ckpt_path(arch, exp.name, seed) if (exp.keep and seed == exp.seeds[0]) else None
            if done and not force and (ckpt is None or ckpt.exists()):
                r = entry["runs"][str(seed)]
                print(f"✔ {exp.name} (semente {seed}): já treinado — melhor validação {r['best_val_acc']:.1%}")
                continue
            lk = (exp.crop, exp.augment, exp.dataset, exp.fraction)
            if lk not in loaders:
                loaders = {lk: imagenette_loaders(exp.crop, workers=workers, augment=exp.augment,
                                                  dataset=exp.dataset, fraction=exp.fraction)}
            train_dl, val_dl, _ = loaders[lk]
            log(f"=== {key}  (semente {seed}) — {exp.note}")
            seed_everything(seed)
            model = exp.build().to(DEVICE)
            try:
                history = fit(model, train_dl, val_dl, epochs=exp.epochs, lr=exp.lr, momentum=exp.momentum,
                              weight_decay=exp.weight_decay, ckpt=ckpt or Path.cwd() / ".tmp_best.pt",
                              loss_fn=exp.loss_fn, tag=f"[{exp.name} s{seed}] ", mix=exp.mix,
                              param_groups=exp.param_groups, patience=exp.patience)
            except torch.OutOfMemoryError:
                # Não derruba o notebook inteiro: registra e segue; rodar de novo completa o que faltou.
                log(f"!!! {key} (semente {seed}): sem memória na GPU — pulado")
                del model
                torch.cuda.empty_cache()
                continue
            (Path.cwd() / ".tmp_best.pt").unlink(missing_ok=True)
            va = [v if math.isfinite(v) else 0.0 for v in history["val_acc"]]
            run = {
                "best_val_acc": max(va),
                "best_epoch": int(np.argmax(va)) + 1,
                "final_val_acc": va[-1],
                "final_train_acc": history["train_acc"][-1],
                "sec_per_epoch": float(np.mean(history["time"])),
                "diverged": not math.isfinite(history["train_loss"][-1]),
                "history": history,
            }
            results = load_results()
            if key not in results or results[key].get("config") != exp.config():
                results[key] = {"arch": arch, "name": exp.name, "note": exp.note, "main": exp.main,
                                "config": exp.config(), "runs": {}}
            results[key].update(params=count_parameters(model), note=exp.note, main=exp.main,
                                macs=count_macs(model, (1, 3, exp.crop, exp.crop)))
            results[key]["runs"][str(seed)] = run
            _save_results(results)
            del model
            if DEVICE == "cuda":
                torch.cuda.empty_cache()


def _stats(entry: dict, field: str = "best_val_acc"):
    vals = [r[field] for r in entry["runs"].values()]
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else None), len(vals)


def _fmt_acc(mean, std):
    return f"{mean:.1%}" + (f" ± {std:.1%}" if std is not None else "")


def results_table(arch: str | None = None, names: list[str] | None = None, main_only: bool = False) -> list[dict]:
    rows = []
    for key, e in load_results().items():
        if arch and e["arch"] != arch:
            continue
        if names and e["name"] not in names:
            continue
        if main_only and not e.get("main"):
            continue
        m, s, n = _stats(e)
        rows.append({"key": key, "arch": e["arch"], "name": e["name"], "params": e["params"],
                     "macs": e.get("macs", 0), "mean": m, "std": s,
                     "n": n, "final": _stats(e, "final_val_acc")[0], "train": _stats(e, "final_train_acc")[0],
                     "sec": _stats(e, "sec_per_epoch")[0], "note": e["note"],
                     "diverged": any(r.get("diverged") for r in e["runs"].values())})
    if names:
        rows.sort(key=lambda r: names.index(r["name"]))
    return rows


def show_results(arch: str | None = None, names: list[str] | None = None, main_only: bool = False) -> None:
    """Tabela: melhor acurácia de validação (média ± desvio padrão entre sementes), treino final, tempo."""
    rows = results_table(arch, names, main_only)
    if not rows:
        print("ainda não há resultados")
        return
    w = max(len(r["key"] if not arch else r["name"]) for r in rows) + 2
    print(f"{'experimento':<{w}}{'parâmetros':>13}{'G MACs':>8}{'melhor val.':>18}{'sem.':>5}"
          f"{'treino final':>14}{'s/época':>9}")
    for r in rows:
        name = r["key"] if not arch else r["name"]
        acc = "divergiu" if r["diverged"] and r["mean"] < 0.11 else _fmt_acc(r["mean"], r["std"])
        train = "—" if not math.isfinite(r["train"]) else f"{r['train']:.1%}"
        print(f"{name:<{w}}{r['params']:>13,}{r['macs'] / 1e9:>8.2f}{acc:>18}{r['n']:>5}{train:>14}{r['sec']:>9.1f}")


def plot_experiments(arch: str, names: list[str] | None = None, seed: int = 0) -> None:
    """Curvas de validação (e de treino, tracejadas) de cada experimento, numa mesma figura."""
    results = load_results()
    entries = [e for e in results.values() if e["arch"] == arch and (not names or e["name"] in names)]
    if names:
        entries.sort(key=lambda e: names.index(e["name"]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2))
    for k, e in enumerate(entries):
        run = e["runs"].get(str(seed)) or next(iter(e["runs"].values()))
        h, color = run["history"], f"C{k % 10}"
        ep = range(1, len(h["val_acc"]) + 1)
        a1.plot(ep, h["val_acc"], color=color, label=e["name"])
        a1.plot(ep, h["train_acc"], color=color, ls="--", lw=0.8, alpha=0.6)
        a2.plot(ep, h["val_loss"], color=color, label=e["name"])
    a1.set_xlabel("época"); a1.set_ylabel("acurácia (— validação, -- treino)"); a1.grid(alpha=0.3)
    a2.set_xlabel("época"); a2.set_ylabel("perda de validação"); a2.grid(alpha=0.3)
    a2.set_ylim(top=min(3.0, a2.get_ylim()[1]))
    a1.legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.show()


def plot_history(history):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.5))
    ep = range(1, len(history["train_loss"]) + 1)
    a1.plot(ep, history["train_loss"], label="treino")
    a1.plot(ep, history["val_loss"], label="validação")
    a1.set_xlabel("época"); a1.set_ylabel("loss"); a1.legend()
    a2.plot(ep, history["train_acc"], label="treino")
    a2.plot(ep, history["val_acc"], label="validação")
    a2.set_xlabel("época"); a2.set_ylabel("acurácia"); a2.legend()
    plt.tight_layout()
    plt.show()


def plot_results(main_only: bool = True, keys: list[str] | None = None) -> None:
    """Parâmetros (escala log) × melhor acurácia de validação (média ± desvio padrão)."""
    rows = [r for r in results_table(main_only=main_only and not keys) if not keys or r["key"] in keys]
    if not rows:
        print("ainda não há resultados")
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for k, r in enumerate(rows):
        ax.errorbar(r["params"], r["mean"], yerr=r["std"] or 0, fmt="o", color=f"C{k % 10}", capsize=3)
        ax.annotate(f"{r['name']}\n{r['mean']:.1%}", (r["params"], r["mean"]), textcoords="offset points",
                    xytext=(7, -4), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("parâmetros (escala log)")
    ax.set_ylabel("melhor acurácia de validação")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------- compatibilidade
def save_result(*args, **kwargs) -> None:  # pragma: no cover
    raise RuntimeError("save_result foi substituída por run_experiments (veja o notebook).")


# ============================================================================= detecção (notebook 09)
# Pascal VOC 2007: trainval (5.011 imagens) para treinar, test (4.952) para avaliar — o protocolo do SSD e do Faster
# R-CNN "07". As imagens são redimensionadas uma vez para DET_SIZE × DET_SIZE (sem manter a proporção, como no SSD) e
# guardadas em cache; o conjunto inteiro cabe na GPU (~1,5 GB por split), então o carregamento não limita o treino.
# As caixas ficam normalizadas em [0, 1] (x1, y1, x2, y2); a avaliação volta para os pixels da imagem original.
# Resultados num arquivo à parte (resultados_deteccao.json): a métrica é mAP, não acurácia.
VOC_ROOT = DATA / "voc" / "VOCdevkit" / "VOC2007"
VOC_CLASSES = ("aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
               "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor")
DET_SIZE = 320
DET_BATCH = 32
DET_EPOCHS = 2 if QUICK else 60
DET_LR = 0.04  # a lr do Faster R-CNN do torchvision (0,02 com batch 16), escalada para batch 32
RESULTS_DET = NOTEBOOKS / ("resultados_deteccao_quick.json" if QUICK else "resultados_deteccao.json")


def _voc_parse(img_id: str):
    import xml.etree.ElementTree as ET
    root = ET.parse(VOC_ROOT / "Annotations" / f"{img_id}.xml").getroot()
    w, h = int(root.find("size/width").text), int(root.find("size/height").text)
    boxes, labels, difficult = [], [], []
    for obj in root.iter("object"):
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append([(x1 - 1) / w, (y1 - 1) / h, x2 / w, y2 / h])  # pixels 1..W inclusivos → bordas em [0, 1]
        labels.append(VOC_CLASSES.index(obj.find("name").text.strip()) + 1)  # 0 fica para o fundo
        d = obj.find("difficult")
        difficult.append(d is not None and d.text.strip() == "1")
    return (w, h), boxes, labels, difficult


def _voc_image(args):
    from PIL import Image
    img_id, size = args
    img = Image.open(VOC_ROOT / "JPEGImages" / f"{img_id}.jpg").convert("RGB")
    return np.asarray(img.resize((size, size), Image.BILINEAR)).transpose(2, 0, 1).copy()


def voc_data(split: str, size: int = DET_SIZE) -> dict:
    """VOC 2007 ('trainval' ou 'test'): imagens size×size (uint8) e anotações por imagem (caixas em [0, 1]).

    Chaves: ids, images (N, 3, size, size), sizes (N, 2) = (largura, altura) originais, boxes, labels (1..20),
    difficult — as três últimas são listas com um tensor por imagem.
    """
    cache = DATA / "voc" / "cache" / f"voc07_{split}_{size}.pt"
    if cache.exists():
        data = torch.load(cache)
    else:
        from multiprocessing import Pool
        ids = (VOC_ROOT / "ImageSets" / "Main" / f"{split}.txt").read_text().split()
        ann = [_voc_parse(i) for i in ids]
        with Pool(16) as pool:
            imgs = pool.map(_voc_image, [(i, size) for i in ids], chunksize=32)
        data = {"ids": ids, "images": torch.from_numpy(np.stack(imgs)),
                "sizes": torch.tensor([a[0] for a in ann]),
                "boxes": [torch.tensor(a[1], dtype=torch.float32).reshape(-1, 4) for a in ann],
                "labels": [torch.tensor(a[2], dtype=torch.long) for a in ann],
                "difficult": [torch.tensor(a[3], dtype=torch.bool) for a in ann]}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, cache)
    if QUICK:
        n = 256
        data = {k: (v[:n] if k != "images" else v[:n].clone()) for k, v in data.items()}
    return data


class DetLoader:
    """Batches de detecção já na GPU: imagens float em [0, 1] (B, 3, S, S) e uma lista de alvos por imagem.

    Cada alvo: boxes (k, 4) em [0, 1], labels (k,), difficult (k,), index (posição no conjunto).
    No treino: ordem embaralhada, último batch incompleto descartado, objetos "difficult" fora (como no SSD e no
    Faster R-CNN) e, com flip=True, espelhamento horizontal com probabilidade 1/2 (imagem e caixas).
    """

    def __init__(self, data: dict, batch: int = DET_BATCH, train: bool = False, flip: bool = True):
        self.data, self.batch, self.train, self.flip = data, batch, train, flip
        self.images = data["images"].to(DEVICE)
        self.n = len(data["ids"])

    def __len__(self) -> int:
        return self.n // self.batch if self.train else math.ceil(self.n / self.batch)

    def __iter__(self):
        order = torch.randperm(self.n) if self.train else torch.arange(self.n)
        for k in range(len(self)):
            idx = order[k * self.batch:(k + 1) * self.batch]
            x = self.images[idx.to(DEVICE)].float().div_(255)
            targets = []
            for j, i in enumerate(idx.tolist()):
                b, lab, d = self.data["boxes"][i], self.data["labels"][i], self.data["difficult"][i]
                if self.train:
                    b, lab, d = b[~d], lab[~d], d[~d]
                    if self.flip and random.random() < 0.5:
                        x[j] = x[j].flip(-1)
                        b = torch.stack([1 - b[:, 2], b[:, 1], 1 - b[:, 0], b[:, 3]], dim=1)
                targets.append({"boxes": b.to(DEVICE), "labels": lab.to(DEVICE), "difficult": d.to(DEVICE),
                                "index": i})
            yield x, targets


def det_to_pixels(dets: list[dict], data: dict, idx: list[int]) -> list[dict]:
    """Caixas em [0, 1] → pixels da imagem original (para a avaliação)."""
    out = []
    for d, i in zip(dets, idx):
        w, h = data["sizes"][i].tolist()
        out.append({"boxes": d["boxes"].float().cpu() * torch.tensor([w, h, w, h]),
                    "scores": d["scores"].float().cpu(), "labels": d["labels"].cpu()})
    return out


def voc_annotations(data: dict) -> list[dict]:
    """Anotações de referência em pixels da imagem original (com o flag difficult), uma por imagem."""
    out = []
    for i in range(len(data["ids"])):
        w, h = data["sizes"][i].tolist()
        out.append({"boxes": data["boxes"][i] * torch.tensor([w, h, w, h]), "labels": data["labels"][i],
                    "difficult": data["difficult"][i]})
    return out


@torch.no_grad()
def det_predict(model: nn.Module, loader: DetLoader) -> list[dict]:
    """`model.detect` em todo o conjunto; caixas em pixels da imagem original."""
    model.eval()
    dets = []
    for x, targets in loader:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=AMP):
            out = model.detect(x)
        dets += det_to_pixels(out, loader.data, [t["index"] for t in targets])
    return dets


@torch.no_grad()
def det_speed(model: nn.Module, loader: DetLoader, n: int = 200) -> float:
    """Milissegundos por imagem (batch 1, GPU, com o pós-processamento: decodificação + NMS)."""
    model.eval()
    xs = loader.images[:n].float().div(255)
    for i in range(10):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=AMP):
            model.detect(xs[i:i + 1])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(len(xs)):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=AMP):
            model.detect(xs[i:i + 1])
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / len(xs)


def fit_detector(model, train_dl: DetLoader, test_dl: DetLoader, evaluate: Callable, epochs: int = DET_EPOCHS,
                 param_groups=None, eval_every: int = 10, warmup: int = 1, tag: str = "") -> dict:
    """SGD (momentum 0,9, weight decay 5·10⁻⁴), warmup linear na 1ª época e lr ÷10 em 2/3 e em 8/9 do treino
    (o agendamento em degraus do SSD). `model.loss(x, alvos)` → (perda, partes); `evaluate(model, loader)` → dict
    com "map50" e "map", chamada a cada `eval_every` épocas e no fim."""
    groups = param_groups if param_groups is not None else [{"params": [p for p in model.parameters()
                                                                         if p.requires_grad], "lr": DET_LR}]
    optimizer = torch.optim.SGD(groups, lr=DET_LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    base = [g["lr"] for g in optimizer.param_groups]
    steps, warm = epochs * len(train_dl), warmup * len(train_dl)
    m1, m2 = int(steps * 2 / 3), int(steps * 8 / 9)
    history = {"train_loss": [], "parts": [], "eval_epoch": [], "map50": [], "map": [], "lr": [], "time": []}
    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total, parts_sum, n = time.time(), 0.0, {}, 0
        for x, targets in train_dl:
            factor = (min(1.0, (step + 1) / warm) if warm else 1.0) * (1 if step < m1 else 0.1 if step < m2 else 0.01)
            for g, b in zip(optimizer.param_groups, base):
                g["lr"] = b * factor
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=AMP):
                loss, parts = model.loss(x, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            total += loss.item()
            for k, v in parts.items():
                parts_sum[k] = parts_sum.get(k, 0.0) + float(v)
            n += 1
        history["train_loss"].append(total / n)
        history["parts"].append({k: v / n for k, v in parts_sum.items()})
        history["lr"].append(optimizer.param_groups[-1]["lr"])
        history["time"].append(time.time() - t0)
        msg = f"{tag}época {epoch:3d}  perda {total / n:.3f}  (" + ", ".join(
            f"{k} {v / n:.3f}" for k, v in parts_sum.items()) + f")  lr {optimizer.param_groups[-1]['lr']:.0e}"
        if not math.isfinite(total):
            log(msg + "  !!! divergiu")
            break
        if epoch % eval_every == 0 or epoch == epochs:
            m = evaluate(model, test_dl)
            history["eval_epoch"].append(epoch)
            history["map50"].append(m["map50"])
            history["map"].append(m["map"])
            msg += f"  mAP@0,5 {m['map50']:.1%}  AP@[0,5:0,95] {m['map']:.1%}"
        log(msg + f"  ({history['time'][-1]:.0f}s)")
    return history


@dataclass
class DetExperiment:
    """Uma configuração de treino de detector. `build` devolve o modelo (na CPU), com `loss` e `detect`."""
    name: str
    build: Callable[[], nn.Module]
    note: str = ""
    epochs: int = DET_EPOCHS
    lr: float = DET_LR
    param_groups: Callable | None = None  # (model, lr) → grupos do SGD (ex.: backbone com lr/10)
    flip: bool = True
    seeds: tuple[int, ...] = (0,)
    keep: bool = False

    def config(self) -> dict:
        cfg = {"size": DET_SIZE, "batch": DET_BATCH, "epochs": self.epochs, "lr": self.lr, "momentum": MOMENTUM,
               "weight_decay": WEIGHT_DECAY, "amp": AMP, "flip": self.flip}
        if self.param_groups is not None:
            cfg["param_groups"] = _fn_name(self.param_groups)
        return cfg


def load_det_results() -> dict:
    return json.loads(RESULTS_DET.read_text()) if RESULTS_DET.exists() else {}


def run_detection_experiments(arch: str, experiments: list[DetExperiment], evaluate: Callable,
                              force: bool = False) -> None:
    """Treina, em série, cada experimento × semente que ainda não está em resultados_deteccao.json."""
    train_dl = test_dl = None
    for exp in experiments:
        key = f"{arch}/{exp.name}"
        for seed in exp.seeds:
            results = load_det_results()
            entry = results.get(key)
            done = entry and entry.get("config") == exp.config() and str(seed) in entry.get("runs", {})
            ckpt = ckpt_path(arch, exp.name, seed) if (exp.keep and seed == exp.seeds[0]) else None
            if done and not force and (ckpt is None or ckpt.exists()):
                r = entry["runs"][str(seed)]
                print(f"✔ {exp.name} (semente {seed}): já treinado — mAP@0,5 {r['map50']:.1%}")
                continue
            if test_dl is None:
                test_dl = DetLoader(voc_data("test"))
            if train_dl is None or train_dl.flip != exp.flip:
                train_dl = DetLoader(voc_data("trainval"), train=True, flip=exp.flip)
            log(f"=== {key}  (semente {seed}) — {exp.note}")
            seed_everything(seed)
            model = exp.build().to(DEVICE)
            groups = exp.param_groups(model, exp.lr) if exp.param_groups is not None else \
                [{"params": [p for p in model.parameters() if p.requires_grad], "lr": exp.lr}]
            history = fit_detector(model, train_dl, test_dl, evaluate, epochs=exp.epochs, param_groups=groups,
                                   tag=f"[{exp.name} s{seed}] ")
            diverged = len(history["map50"]) == 0 or not math.isfinite(history["train_loss"][-1])
            run = {"map50": history["map50"][-1] if history["map50"] else 0.0,
                   "map": history["map"][-1] if history["map"] else 0.0,
                   "sec_per_epoch": float(np.mean(history["time"])),
                   "ms_per_image": det_speed(model, test_dl) if not diverged else None,
                   "diverged": diverged, "history": history}
            if ckpt is not None:
                torch.save(model.state_dict(), ckpt)
            results = load_det_results()
            if key not in results or results[key].get("config") != exp.config():
                results[key] = {"arch": arch, "name": exp.name, "note": exp.note, "config": exp.config(), "runs": {}}
            results[key].update(params=count_parameters(model), note=exp.note)
            results[key]["runs"][str(seed)] = run
            tmp = RESULTS_DET.with_suffix(".tmp")
            tmp.write_text(json.dumps(results, indent=1, ensure_ascii=False))
            tmp.replace(RESULTS_DET)
            del model
            torch.cuda.empty_cache()


def det_stats(arch: str, name: str, field: str = "map50"):
    """Média, desvio (None com 1 semente) e número de sementes de um campo de um experimento de detecção."""
    runs = load_det_results()[f"{arch}/{name}"]["runs"].values()
    vals = [r[field] for r in runs if r.get(field) is not None]
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else None), len(vals)


# ============================================================================= tarefas (notebooks 10 em diante)
# Executor genérico: cada notebook escreve a própria função de treino `train(exp, seed) → (modelo, run)`, em que
# `run` é um dict com as métricas finais e o histórico; o executor só cuida de sementes, do que já foi feito, dos
# checkpoints e de gravar tudo em notebooks/resultados_<tarefa>.json (um arquivo por tarefa).

def results_path(tarefa: str) -> Path:
    return NOTEBOOKS / f"resultados_{tarefa}{'_quick' if QUICK else ''}.json"


def load_task_results(tarefa: str) -> dict:
    p = results_path(tarefa)
    return json.loads(p.read_text()) if p.exists() else {}


@dataclass
class TaskExperiment:
    """Uma configuração de treino. `train(exp, seed)` devolve (modelo ou None, run: dict com métricas e histórico).
    `opts` são os hiperparâmetros (entram na config: mudou, treina de novo); a função de treino os lê de exp.opts."""
    name: str
    train: Callable
    note: str = ""
    opts: dict = field(default_factory=dict)
    seeds: tuple[int, ...] = (0,)
    keep: bool = False

    def config(self) -> dict:
        return {"train": _fn_name(self.train), "amp": AMP, **self.opts}


def run_task_experiments(tarefa: str, arch: str, experiments: list[TaskExperiment], force: bool = False) -> None:
    """Treina, em série, cada experimento × semente que ainda não está em resultados_<tarefa>.json."""
    path = results_path(tarefa)
    for exp in experiments:
        key = f"{arch}/{exp.name}"
        for seed in exp.seeds:
            entry = load_task_results(tarefa).get(key)
            done = entry and entry.get("config") == exp.config() and str(seed) in entry.get("runs", {})
            ckpt = ckpt_path(arch, exp.name, seed) if (exp.keep and seed == exp.seeds[0]) else None
            if done and not force and (ckpt is None or ckpt.exists()):
                r = entry["runs"][str(seed)]
                resumo = ", ".join(f"{k} {v:.4g}" for k, v in r.items() if isinstance(v, (int, float))
                                   and not isinstance(v, bool))[:120]
                print(f"✔ {exp.name} (semente {seed}): já treinado — {resumo}")
                continue
            log(f"=== {key}  (semente {seed}) — {exp.note}")
            seed_everything(seed)
            model, run = exp.train(exp, seed)
            if ckpt is not None and model is not None:
                torch.save(model.state_dict(), ckpt)
            results = load_task_results(tarefa)
            if key not in results or results[key].get("config") != exp.config():
                results[key] = {"arch": arch, "name": exp.name, "note": exp.note, "config": exp.config(), "runs": {}}
            results[key]["note"] = exp.note
            if model is not None:
                results[key]["params"] = count_parameters(model)
            results[key]["runs"][str(seed)] = run
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(results, indent=1, ensure_ascii=False))
            tmp.replace(path)
            del model
            torch.cuda.empty_cache()


def task_stats(tarefa: str, arch: str, name: str, field: str):
    """Média, desvio (None com 1 semente) e número de sementes de um campo de um experimento."""
    runs = load_task_results(tarefa)[f"{arch}/{name}"]["runs"].values()
    vals = [r[field] for r in runs if r.get(field) is not None]
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else None), len(vals)


def task_run(tarefa: str, arch: str, name: str, seed: int = 0) -> dict:
    return load_task_results(tarefa)[f"{arch}/{name}"]["runs"][str(seed)]


def ckpt_of(notebook: str, arch: str, name: str, seed: int = 0) -> Path:
    """Checkpoint gravado por outro notebook (ex.: ckpt_of("10-fcn", "FCN", "FCN-8s"))."""
    folder = NOTEBOOKS / notebook / ("checkpoints_quick" if QUICK else "checkpoints")
    return folder / f"{_slug(arch)}_{_slug(name)}_s{seed}.pt"


def fmt_ms(mean: float, std: float | None, pct: bool = True) -> str:
    """'57,9% ± 0,3%' (pct) ou '0,579 ± 0,003'."""
    f = (lambda v: f"{100 * v:.1f}%") if pct else (lambda v: f"{v:.3f}")
    return f(mean) + (f" ± {f(std)}" if std is not None else "")


# ============================================================================= segmentação: Pascal VOC 2012
VOC12_ROOT = DATA / "voc" / "VOCdevkit" / "VOC2012"
SEG_CLASSES = ("background",) + VOC_CLASSES
SEG_SIZE = 320          # lado maior redimensionado para 320 px; o resto é preenchido (rótulo IGNORE)
SEG_BATCH = 16
SEG_EPOCHS = 2 if QUICK else 60
SEG_LR = 0.01
SEG_WD = 1e-4
IGNORE = 255
VOC_COLORMAP = torch.tensor([[0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128], [128, 0, 128],
                             [0, 128, 128], [128, 128, 128], [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0],
                             [64, 0, 128], [192, 0, 128], [64, 128, 128], [192, 128, 128], [0, 64, 0], [128, 64, 0],
                             [0, 192, 0], [128, 192, 0], [0, 64, 128]], dtype=torch.uint8)


def _voc12_item(args):
    img_id, size = args
    from PIL import Image
    img = Image.open(VOC12_ROOT / "JPEGImages" / f"{img_id}.jpg").convert("RGB")
    cls = Image.open(VOC12_ROOT / "SegmentationClass" / f"{img_id}.png")    # paleta: o valor é o índice da classe
    obj = Image.open(VOC12_ROOT / "SegmentationObject" / f"{img_id}.png")   # índice da instância (0: nenhuma)
    w, h = img.size
    s = size / max(w, h)
    nw, nh = round(w * s), round(h * s)
    I = np.zeros((size, size, 3), np.uint8)
    C = np.full((size, size), IGNORE, np.uint8)
    O = np.zeros((size, size), np.uint8)
    I[:nh, :nw] = np.asarray(img.resize((nw, nh), Image.BILINEAR))
    C[:nh, :nw] = np.asarray(cls.resize((nw, nh), Image.NEAREST))
    O[:nh, :nw] = np.asarray(obj.resize((nw, nh), Image.NEAREST))
    return I, C, O, (w, h), (nw, nh)


def voc_seg_data(split: str, size: int = SEG_SIZE) -> dict:
    """VOC 2012, segmentação ('train': 1.464 imagens; 'val': 1.449). Imagens (N, 3, S, S) uint8 com o lado maior em S
    (o resto preenchido com zeros), rótulos de classe (N, S, S) uint8 (0 = fundo, 1–20 = classes, 255 = borda/fora)
    e mapas de instância (N, S, S) uint8 (0 = nenhuma, 255 = borda). Cache em data/voc/cache."""
    cache = DATA / "voc" / "cache" / f"voc12_seg_{split}_{size}.pt"
    if cache.exists():
        data = torch.load(cache)
    else:
        from concurrent.futures import ThreadPoolExecutor
        ids = (VOC12_ROOT / "ImageSets" / "Segmentation" / f"{split}.txt").read_text().split()
        with ThreadPoolExecutor(16) as ex:
            items = list(ex.map(_voc12_item, [(i, size) for i in ids]))
        data = {"ids": ids,
                "images": torch.from_numpy(np.stack([it[0] for it in items])).permute(0, 3, 1, 2).contiguous(),
                "labels": torch.from_numpy(np.stack([it[1] for it in items])),
                "objects": torch.from_numpy(np.stack([it[2] for it in items])),
                "sizes": torch.tensor([it[3] for it in items]), "valid": torch.tensor([it[4] for it in items])}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, cache)
    if QUICK:
        n = 64
        data = {k: (v[:n] if k != "images" else v[:n].clone()) for k, v in data.items()}
    return data


def voc_instances(data: dict, i: int) -> dict:
    """As instâncias da imagem i: máscaras (k, S, S) bool, classes (k,) 1–20 (a classe da maioria dos pixels) e caixas
    (k, 4) em pixels da imagem redimensionada (x1, y1, x2, y2)."""
    obj, cls = data["objects"][i], data["labels"][i]
    ids = [int(v) for v in obj.unique() if v not in (0, IGNORE)]
    masks = torch.stack([obj == v for v in ids]) if ids else torch.zeros((0, *obj.shape), dtype=torch.bool)
    labels, boxes = [], []
    for m in masks:
        c = cls[m]
        c = c[c != IGNORE]
        labels.append(int(c.mode().values) if len(c) else 0)
        ys, xs = m.nonzero(as_tuple=True)
        boxes.append([xs.min().item(), ys.min().item(), xs.max().item() + 1, ys.max().item() + 1])
    keep = [k for k, l in enumerate(labels) if l > 0]
    return {"masks": masks[keep], "labels": torch.tensor([labels[k] for k in keep], dtype=torch.long),
            "boxes": torch.tensor([boxes[k] for k in keep], dtype=torch.float32).reshape(-1, 4)}


def colorize(labels: torch.Tensor) -> torch.Tensor:
    """Rótulos (…, H, W) → cores do VOC (…, H, W, 3) uint8; IGNORE fica branco."""
    lab = labels.long().cpu()
    out = VOC_COLORMAP[lab.clamp(max=20)]
    out[lab == IGNORE] = 255
    return out


def _seg_augment(x: torch.Tensor, y: torch.Tensor, scale=(0.5, 1.5)):
    """Aumento de dados na GPU, por batch: escala aleatória (o batch inteiro), recorte S × S aleatório por imagem
    (preenchendo com IGNORE se faltar) e espelhamento horizontal com probabilidade 1/2."""
    B, _, S, _ = x.shape
    T = max(32, int(round(S * random.uniform(*scale) / 32)) * 32)
    x = F.interpolate(x, size=(T, T), mode="bilinear", align_corners=False)
    y = F.interpolate(y[:, None].float(), size=(T, T), mode="nearest")[:, 0].long()
    if T < S:
        x = F.pad(x, (0, S - T, 0, S - T))
        y = F.pad(y, (0, S - T, 0, S - T), value=IGNORE)
        T = S
    xs, ys = [], []
    for b in range(B):
        i, j = random.randint(0, T - S), random.randint(0, T - S)
        xb, yb = x[b, :, i:i + S, j:j + S], y[b, i:i + S, j:j + S]
        if random.random() < 0.5:
            xb, yb = xb.flip(-1), yb.flip(-1)
        xs.append(xb)
        ys.append(yb)
    return torch.stack(xs), torch.stack(ys)


class SegLoader:
    """Batches de segmentação já na GPU: (x float (B, 3, S, S) em [0, 1], y long (B, S, S), índices).
    `fraction` < 1: um subconjunto fixo (sorteado com `seed`) das imagens de treino."""

    def __init__(self, data: dict, batch: int = SEG_BATCH, train: bool = False, augment: bool = True,
                 fraction: float = 1.0, seed: int = 0):
        self.data, self.batch, self.train, self.augment = data, batch, train, augment
        n = len(data["ids"])
        idx = torch.arange(n)
        if fraction < 1:
            g = torch.Generator().manual_seed(seed)
            idx = torch.randperm(n, generator=g)[:max(batch, int(round(n * fraction)))].sort().values
        self.idx = idx
        self.images = data["images"][idx].to(DEVICE)
        self.labels = data["labels"][idx].to(DEVICE)
        self.n = len(idx)

    def __len__(self) -> int:
        return self.n // self.batch if self.train else math.ceil(self.n / self.batch)

    def __iter__(self):
        order = torch.randperm(self.n) if self.train else torch.arange(self.n)
        for k in range(len(self)):
            b = order[k * self.batch:(k + 1) * self.batch].to(DEVICE)
            x, y = self.images[b].float().div_(255), self.labels[b].long()
            if self.train and self.augment:
                x, y = _seg_augment(x, y)
            yield x, y, self.idx[b.cpu()]


def seg_confusion(pred: torch.Tensor, target: torch.Tensor, n: int = 21) -> torch.Tensor:
    """Matriz de confusão n × n (linha = verdade, coluna = previsão), ignorando os pixels IGNORE."""
    k = target != IGNORE
    return torch.bincount(n * target[k].long() + pred[k].long(), minlength=n * n).reshape(n, n)


def seg_scores(conf: torch.Tensor) -> dict:
    """mIoU (média do IoU por classe), acurácia por pixel e IoU de cada classe, de uma matriz de confusão."""
    conf = conf.double()
    tp = conf.diag()
    iou = tp / (conf.sum(0) + conf.sum(1) - tp)
    return {"miou": float(iou.nanmean()), "pixacc": float(tp.sum() / conf.sum()), "iou": iou.tolist()}


def boundary_band(y: torch.Tensor, width: int = 5) -> torch.Tensor:
    """Pixels a até `width` px de uma troca de rótulo (incluindo a borda IGNORE do VOC): onde moram os detalhes."""
    edge = torch.zeros_like(y, dtype=torch.bool)
    edge[..., 1:, :] |= y[..., 1:, :] != y[..., :-1, :]
    edge[..., :, 1:] |= y[..., :, 1:] != y[..., :, :-1]
    return F.max_pool2d(edge[:, None].float(), 2 * width + 1, 1, width)[:, 0] > 0


@torch.no_grad()
def seg_predict(model: nn.Module, loader: SegLoader) -> torch.Tensor:
    """Classe prevista por pixel (N, S, S) uint8, na CPU, na ordem do loader."""
    model.eval()
    out = []
    for x, _, _ in loader:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=AMP):
            out.append(model(x).argmax(1).to(torch.uint8).cpu())
    return torch.cat(out)


@torch.no_grad()
def seg_evaluate(model: nn.Module, loader: SegLoader, band: int | None = 5) -> dict:
    """mIoU e acurácia por pixel no conjunto; com `band`, também o mIoU só na faixa de borda (`boundary_band`)."""
    model.eval()
    conf = torch.zeros(21, 21, dtype=torch.long, device=DEVICE)
    conf_b = torch.zeros_like(conf)
    for x, y, _ in loader:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=AMP):
            p = model(x).argmax(1)
        conf += seg_confusion(p, y)
        if band:
            m = boundary_band(y, band)
            conf_b += seg_confusion(p[m], y[m])
    out = seg_scores(conf)
    if band:
        out["miou_borda"] = seg_scores(conf_b)["miou"]
    return out


@torch.no_grad()
def seg_speed(model: nn.Module, size: int = SEG_SIZE, n: int = 100) -> float:
    """Milissegundos por imagem (batch 1, GPU)."""
    model.eval()
    x = torch.rand(1, 3, size, size, device=DEVICE)
    for _ in range(10):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=AMP):
            model(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=AMP):
            model(x)
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / n


def fit_segmenter(model: nn.Module, train_dl: SegLoader, val_dl: SegLoader, epochs: int = SEG_EPOCHS,
                  param_groups=None, lr: float = SEG_LR, weight_decay: float = SEG_WD, eval_every: int = 10,
                  warmup: int = 1, tag: str = "", opt: str = "sgd") -> dict:
    """SGD (momentum 0,9) — ou AdamW com opt="adamw" (o weight decay de cada grupo, se houver) —, warmup linear na
    1ª época e agendamento "poly" (lr · (1 − t/T)^0,9, o padrão em segmentação). Perda: `model.loss(x, y)` se existir;
    senão, entropia cruzada por pixel (ignorando IGNORE).
    Avalia (`seg_evaluate`) a cada `eval_every` épocas e no fim; devolve o histórico."""
    groups = param_groups if param_groups is not None else [{"params": [p for p in model.parameters()
                                                                         if p.requires_grad], "lr": lr}]
    if opt == "adamw":
        optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.SGD(groups, lr=lr, momentum=MOMENTUM, weight_decay=weight_decay)
    base = [g["lr"] for g in optimizer.param_groups]
    steps, warm = epochs * len(train_dl), warmup * len(train_dl)
    history = {"train_loss": [], "eval_epoch": [], "miou": [], "pixacc": [], "miou_borda": [], "lr": [], "time": []}
    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, y, _ in train_dl:
            factor = (min(1.0, (step + 1) / warm) if warm else 1.0) * (1 - step / steps) ** 0.9
            for g, b in zip(optimizer.param_groups, base):
                g["lr"] = b * factor
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=AMP):
                loss = model.loss(x, y) if hasattr(model, "loss") else \
                    F.cross_entropy(model(x).float(), y, ignore_index=IGNORE)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            total += loss.item()
            n += 1
        history["train_loss"].append(total / n)
        history["lr"].append(optimizer.param_groups[-1]["lr"])
        history["time"].append(time.time() - t0)
        msg = f"{tag}época {epoch:3d}  perda {total / n:.3f}  lr {optimizer.param_groups[-1]['lr']:.1e}"
        if not math.isfinite(total):
            log(msg + "  !!! divergiu")
            break
        if epoch % eval_every == 0 or epoch == epochs:
            m = seg_evaluate(model, val_dl)
            history["eval_epoch"].append(epoch)
            for k in ("miou", "pixacc", "miou_borda"):
                history[k].append(m[k])
            msg += f"  mIoU {m['miou']:.1%}  pixel {m['pixacc']:.1%}  borda {m['miou_borda']:.1%}"
        log(msg + f"  ({history['time'][-1]:.0f}s)")
    return history


def seg_run(model: nn.Module, history: dict) -> dict:
    """O `run` de um experimento de segmentação: métricas da última avaliação + velocidade + histórico."""
    ok = len(history["miou"]) > 0 and math.isfinite(history["train_loss"][-1])
    return {"miou": history["miou"][-1] if ok else 0.0, "pixacc": history["pixacc"][-1] if ok else 0.0,
            "miou_borda": history["miou_borda"][-1] if ok else 0.0, "diverged": not ok,
            "sec_per_epoch": float(np.mean(history["time"])), "ms_per_image": seg_speed(model) if ok else None,
            "history": history}


def notebook_cells(rel: str, ids: list[str], namespace: dict) -> None:
    """Executa, em `namespace` (passe globals()), as células de código `ids` de outro notebook — para reaproveitar
    as classes e funções escritas lá (ex.: a FCN do notebook 10) sem copiar o código."""
    nb = json.loads((NOTEBOOKS / rel).read_text())
    src = {c.get("id"): "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"}
    for i in ids:
        exec(src[i], namespace)


# ============================================================================= classificação com otimizador moderno
def fit_cls(model, train_dl, val_dl, epochs: int, opt: str = "sgd", lr: float = 0.01, weight_decay: float = 5e-4,
            warmup: int = 0, label_smoothing: float = 0.0, clip: float | None = None, mix=None, param_groups=None,
            tag: str = "") -> dict:
    """Treino de classificação com agendamento por passo: warmup linear de `warmup` épocas e depois cosseno até 0.
    opt="sgd" (momentum 0,9) ou "adamw" (betas 0,9/0,999; weight decay só nos pesos com 2+ dimensões, como no DeiT).
    Devolve o `run`: melhor e última acurácia de validação, tempo por época e histórico."""
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if param_groups is not None:
        groups = param_groups(model, lr)
    elif opt == "adamw":
        decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
        no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
        groups = [{"params": decay, "lr": lr, "weight_decay": weight_decay},
                  {"params": no_decay, "lr": lr, "weight_decay": 0.0}]
    else:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr}]
    if opt == "adamw":
        optimizer = torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.SGD(groups, lr=lr, momentum=MOMENTUM, weight_decay=weight_decay)
    base = [g["lr"] for g in optimizer.param_groups]
    steps, warm = epochs * len(train_dl), warmup * len(train_dl)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": [], "time": []}
    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        t0, tl, tc, tn = time.time(), 0.0, 0, 0
        for images, labels in train_dl:
            images, labels = images.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
            for g, b in zip(optimizer.param_groups, base):
                g["lr"] = b * f
            targets = labels
            if mix is not None:
                images, targets = mix(images, labels)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=AMP):
                out = _logits(model(images))
                loss = loss_fn(out.float(), targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            step += 1
            tl += loss.item() * len(labels)
            tc += (out.argmax(1) == labels).sum().item()
            tn += len(labels)
        vl, va = evaluate(model, val_dl, nn.CrossEntropyLoss())
        dt = time.time() - t0
        for k, v in zip(history, (tl / tn, tc / tn, vl, va, optimizer.param_groups[-1]["lr"], dt)):
            history[k].append(v)
        log(f"{tag}época {epoch:3d}  treino {tl / tn:.3f}/{tc / tn:.1%}  validação {vl:.3f}/{va:.1%}  ({dt:.0f}s)")
        if not math.isfinite(tl):
            log(f"{tag}!!! divergiu")
            break
    ok = len(history["val_acc"]) > 0
    return {"best_val_acc": max(history["val_acc"]) if ok else 0.0, "final_val_acc": history["val_acc"][-1] if ok else 0.0,
            "final_train_acc": history["train_acc"][-1] if ok else 0.0, "sec_per_epoch": float(np.mean(history["time"])),
            "history": history}
