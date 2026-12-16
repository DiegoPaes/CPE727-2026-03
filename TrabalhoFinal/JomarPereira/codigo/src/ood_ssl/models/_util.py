from __future__ import annotations

import os
import random

import numpy as np
import torch


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device):
    """bf16 autocast on CUDA only (CPU/MPS run fp32 for the smoke tests)."""
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def num_workers() -> int:
    """Workers do DataLoader. OOD_NUM_WORKERS sobrescreve. Sem CUDA o padrão é 0: na CPU os workers
    criados por fork travaram em Docker (Linux arm64), e só o smoke test roda na CPU."""
    env = os.environ.get("OOD_NUM_WORKERS")
    if env is not None:
        return int(env)
    if not torch.cuda.is_available():
        return 0
    return min(8, os.cpu_count() or 1)

