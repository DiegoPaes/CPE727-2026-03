from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import v2

from .base import Split

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SIZE = 224
BICUBIC = InterpolationMode.BICUBIC


def build_transform(train: bool, randaugment: bool = False) -> v2.Compose:
    """uint8 HWC numpy -> float (3,224,224) ImageNet-normalized tensor."""
    ops = [v2.ToImage()]  # HWC uint8 ndarray -> CHW uint8 tensor
    if train:
        # resize first so RandAugment/crop operate at 224 res; crop scale (0.5,1) then flips
        ops += [v2.Resize((SIZE, SIZE), interpolation=BICUBIC, antialias=True),
                v2.RandomResizedCrop(SIZE, scale=(0.5, 1.0), interpolation=BICUBIC, antialias=True),
                v2.RandomHorizontalFlip(), v2.RandomVerticalFlip()]
        if randaugment:
            ops.append(v2.RandAugment(num_ops=2, magnitude=9))
    else:
        ops.append(v2.Resize((SIZE, SIZE), interpolation=BICUBIC, antialias=True))
    ops += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return v2.Compose(ops)


class ArrayDataset(Dataset):
    """Wraps a Split (optionally restricted to `indices`) -> (float tensor (3,224,224), int label)."""

    def __init__(self, split: Split, transform=None, indices: np.ndarray | None = None):
        self.split = split
        self.transform = transform
        self.indices = None if indices is None else np.asarray(indices)

    def __len__(self) -> int:
        return len(self.split) if self.indices is None else len(self.indices)

    def __getitem__(self, i: int):
        j = i if self.indices is None else int(self.indices[i])
        x = self.split.images[j]
        if self.transform is not None:
            x = self.transform(x)
        return x, int(self.split.labels[j])
