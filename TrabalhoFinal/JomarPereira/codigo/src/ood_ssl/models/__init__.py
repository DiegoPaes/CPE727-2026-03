"""Model contract (implemented in backbones.py, finetune.py, linear_probe.py, mae_continue.py).

backbones.build_backbone(name: str, dataset: str | None = None) -> Backbone (nn.Module)
    - name in experiments.config.MODELS; `dataset` needed only for "mae_cont"
      (loads CHECKPOINTS/mae_cont__{dataset}.pt, produced by mae_continue.py).
    - forward(x: float tensor (B,3,224,224), ImageNet-normalized) -> features (B, feat_dim)
    - attribute feat_dim: int
    - attribute family: "cnn" | "vit"   (selects SGD vs AdamW in fine-tuning)
    ViTs: DINO via timm vit_base_patch16_224.dino, DINOv2 via timm vit_base_patch14_dinov2.lvd142m (img_size=224).
    C1 REQUIREMENT: "mae_in1k" (Control A) must be EXACTLY the starting weights of "mae_cont", loaded by the
    same code path into the same encoder class. mae_continue.py starts from HF facebook/vit-mae-base and saves
    the encoder in timm vit_base_patch16_224 format; mae_in1k = the same HF weights converted the same way
    (a test must check mae_in1k == mae_cont at step 0). No random masking/shuffling at feature time.
    Features: CLS token for DINO/DINOv2, mean-pooled patch tokens for MAE (as in the MAE paper's LP),
    after the final norm.

finetune.run_finetune(cfg: RunConfig, bundle: DatasetBundle, train_idx, eval_split: Split) -> (y_prob, info)
    - backbone + new linear head; AdamW (vit) or SGD momentum 0.9 (cnn); cosine schedule, short warmup;
      lr on backbone = hp["lr"] * hp["lr_backbone_mult"]; fixed hp["steps"]; NO early stopping;
      bf16 autocast; cfg.regul -> mixup/CutMix (timm Mixup) + RandAugment;
      k == FULL -> class-weighted cross-entropy.
    - returns y_prob (N, C) on eval_split, info = {"gpu_seconds", "images_seen"}.

linear_probe.load_or_extract(model_name, dataset, bundle) -> {"train": X, "val": X, "test": X}
    - X float32 (N, feat_dim), rows aligned with bundle.<split>; cached in FEATURES/{model}__{dataset}.npz.
    - eval transform only (resize 224 bicubic + ImageNet norm), bf16 autocast, no augmentation.
linear_probe.run_linear_probe(cfg, feats, train_idx, split_name) -> (y_prob, info)
    - standardize on the labeled subset, sklearn LogisticRegression(C=cfg.hp["C"], max_iter=2000);
      k == FULL -> class_weight="balanced". y_prob on feats[split_name].
linear_probe.run_knn(cfg, feats, train_idx, split_name) -> (y_prob, info)
    - cosine kNN, n_neighbors=min(20, len(train_idx)), distance-weighted votes -> y_prob.
info dicts carry at least {"gpu_seconds": float, "images_seen": int}.

mae_continue.main(dataset, hours, ...) -> CHECKPOINTS/mae_cont__{dataset}.pt + loss curve CSV in LOGS.
    Starts from HF facebook/vit-mae-base (has the decoder), trains ONLY on bundle.train images.
"""
