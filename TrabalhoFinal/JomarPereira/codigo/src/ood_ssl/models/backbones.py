"""Backbones. See models/__init__.py for the contract.

Weight sources:
  resnet18_scratch : torchvision resnet18, random init (seeded by the caller).
  resnet50_sup     : torchvision resnet50, IMAGENET1K_V2 weights.
  mae_in1k/mae_cont: HF facebook/vit-mae-base encoder converted to timm vit_base_patch16_224 (no masking).
                     Both go through `_load_mae_state` -> same timm class. Features = mean of patch tokens
                     after the final norm (CLS excluded).
  dino_in1k        : timm vit_base_patch16_224.dino, CLS token after final norm.
  dinov2           : timm vit_base_patch14_dinov2.lvd142m (img_size=224), CLS token after final norm.
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

import torch
import torch.nn as nn

from .. import paths

HF_MAE = "facebook/vit-mae-base"


class Backbone(nn.Module):
    def __init__(self, body: nn.Module, feat_dim: int, family: str, pool: str = "none"):
        super().__init__()
        self.body = body
        self.feat_dim = feat_dim
        self.family = family
        self.pool = pool  # "none" (body returns (B,D)) | "mean_patch" | "cls" | "cls_mean"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pool == "none":
            return self.body(x)
        tok = self.body.forward_features(x)  # (B, 1+N, D), final norm applied
        n_pre = getattr(self.body, "num_prefix_tokens", 1)
        if self.pool == "cls":
            return tok[:, 0]
        if self.pool == "cls_mean":  # DINOv2 paper's linear-eval features: [CLS ; mean(patch)]
            return torch.cat([tok[:, 0], tok[:, n_pre:].mean(1)], dim=1)
        return tok[:, n_pre:].mean(1)


class InputRescale(nn.Module):
    """Undo ImageNet normalisation and re-normalise for a backbone trained with other input stats."""

    IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

    def __init__(self, body: nn.Module, mean, std):
        super().__init__()
        self.body = body
        self.register_buffer("m0", torch.tensor(self.IMNET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("s0", torch.tensor(self.IMNET_STD).view(1, 3, 1, 1))
        self.register_buffer("m1", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("s1", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        return self.body((x * self.s0 + self.m0 - self.m1) / self.s1)


def hf_mae_to_timm_state(sd: dict) -> dict:
    """Convert an HF ViTMAEModel (or ViTMAEForPreTraining, 'vit.' prefix) encoder state dict to timm
    vit_base_patch16_224 keys (num_classes=0, global_pool='')."""
    sd = {(k[4:] if k.startswith("vit.") else k): v for k, v in sd.items()}
    out = {
        "cls_token": sd["embeddings.cls_token"],
        "pos_embed": sd["embeddings.position_embeddings"],
        "patch_embed.proj.weight": sd["embeddings.patch_embeddings.projection.weight"],
        "patch_embed.proj.bias": sd["embeddings.patch_embeddings.projection.bias"],
        "norm.weight": sd["layernorm.weight"],
        "norm.bias": sd["layernorm.bias"],
    }
    # transformers 4.x: encoder.layer.N.attention.attention.{query,key,value} / attention.output.dense
    # transformers 5.x: layers.N.attention.{q_proj,k_proj,v_proj} / attention.o_proj
    if "layers.0.layernorm_before.weight" in sd:
        L, qkv, o = "layers.", ("q_proj", "k_proj", "v_proj"), "attention.o_proj"
        qn = "attention."
    else:
        L, qkv, o = "encoder.layer.", ("query", "key", "value"), "attention.output.dense"
        qn = "attention.attention."
    i = 0
    while f"{L}{i}.layernorm_before.weight" in sd:
        p, q = f"{L}{i}.", f"blocks.{i}."
        for t in ("weight", "bias"):
            out[q + f"attn.qkv.{t}"] = torch.cat([sd[p + f"{qn}{n}.{t}"] for n in qkv], 0)
            out[q + f"attn.proj.{t}"] = sd[p + f"{o}.{t}"]
            out[q + f"norm1.{t}"] = sd[p + f"layernorm_before.{t}"]
            out[q + f"norm2.{t}"] = sd[p + f"layernorm_after.{t}"]
            out[q + f"mlp.fc1.{t}"] = sd[p + f"intermediate.dense.{t}"] if f"{p}intermediate.dense.{t}" in sd else sd[p + f"mlp.fc1.{t}"]
            out[q + f"mlp.fc2.{t}"] = sd[p + f"output.dense.{t}"] if f"{p}output.dense.{t}" in sd else sd[p + f"mlp.fc2.{t}"]
        i += 1
    assert i == 12, i
    return {k: v.detach().clone() for k, v in out.items()}


def _timm_mae_body(eps: float = 1e-12) -> nn.Module:
    import timm
    # HF vit-mae-base uses layer_norm_eps=1e-12 (timm default 1e-6); match it for an exact conversion.
    return timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0, global_pool="",
                             norm_layer=partial(nn.LayerNorm, eps=eps))


def load_hf_mae_encoder_state() -> dict:
    from transformers import ViTMAEModel
    m = ViTMAEModel.from_pretrained(HF_MAE)
    return hf_mae_to_timm_state(m.state_dict())


def mae_ckpt_path(dataset: str) -> Path:
    return paths.CHECKPOINTS / f"mae_cont__{dataset}.pt"


def _load_mae_state(sd: dict) -> Backbone:
    body = _timm_mae_body()
    body.load_state_dict(sd, strict=True)
    return Backbone(body, 768, "vit", pool="mean_patch")


SSL4EO_RGB_MOCO_URL = ("https://hf.co/torchgeo/resnet50_sentinel2_rgb_moco/resolve/"
                       "efd9723b59a88e9dc1420dc1e96afb25b0630a3c/resnet50_sentinel2_rgb_moco-2b57ba8b.pth")


def _ssl4eo_moco() -> Backbone:
    """SSL4EO-S12 ResNet-50 MoCo-v2, Sentinel-2 RGB (weights as published in torchgeo 0.10,
    ResNet50_Weights.SENTINEL2_RGB_MOCO; timm resnet50 keys). Optional "in-domain at scale" model, EuroSAT only.
    Input scale: SSL4EO-S12 pretraining stretched each band to uint8 (mean +- 2 std) and used ToTensor, i.e.
    inputs in [0, 1]; EuroSAT RGB is also a contrast-stretched uint8 image, so we feed [0, 1] (undoing our
    ImageNet normalisation inside the module). torchgeo's transform (/10000) targets raw L1C reflectances,
    which EuroSAT RGB does not provide. Declared as a limitation."""
    import timm
    m = timm.create_model("resnet50", pretrained=False, num_classes=0)
    sd = torch.hub.load_state_dict_from_url(SSL4EO_RGB_MOCO_URL, map_location="cpu", progress=False)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not missing, missing
    assert set(unexpected) <= {"fc.weight", "fc.bias"}, unexpected
    return Backbone(InputRescale(m, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), 2048, "cnn")


def build_backbone(name: str, dataset: str | None = None, ckpt_path: str | Path | None = None) -> Backbone:
    import timm
    import torchvision
    if name == "resnet18_scratch":
        m = torchvision.models.resnet18(weights=None)
        m.fc = nn.Identity()
        return Backbone(m, 512, "cnn")
    if name == "resnet50_sup":
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Identity()
        return Backbone(m, 2048, "cnn")
    if name == "mae_in1k":
        return _load_mae_state(load_hf_mae_encoder_state())
    if name == "mae_cont":
        if ckpt_path is None:
            if dataset is None:
                raise ValueError("mae_cont needs `dataset`")
            ckpt_path = mae_ckpt_path(dataset)
        return _load_mae_state(torch.load(ckpt_path, map_location="cpu"))
    if name == "dino_in1k":
        m = timm.create_model("vit_base_patch16_224.dino", pretrained=True, num_classes=0, global_pool="")
        return Backbone(m, 768, "vit", pool="cls")
    if name == "dinov2":
        m = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0,
                              global_pool="", img_size=224)
        return Backbone(m, 768, "vit", pool="cls")
    # Robustness check (added 2026-12-12, frozen features only): CLS concatenated with mean patch token.
    if name in ("dino_in1k_cm", "dinov2_cm"):
        bb = build_backbone(name[:-3])
        return Backbone(bb.body, 1536, "vit", pool="cls_mean")
    if name == "ssl4eo_moco":
        return _ssl4eo_moco()
    raise ValueError(name)
