#!/usr/bin/env bash
# One-time setup of a RunPod pod (run from the repository root).
set -euo pipefail
cd "$(dirname "$0")/.."
export OOD_ROOT=${OOD_ROOT:-$(pwd)}
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync --extra dev
uv run python -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name())"
uv run python scripts/prepare_data.py
# prefetch all pretrained weights
uv run python -c "
from ood_ssl.models.backbones import build_backbone
for m in ['resnet50_sup','mae_in1k','dino_in1k','dinov2']: build_backbone(m); print('ok', m)
from transformers import ViTMAEForPreTraining; ViTMAEForPreTraining.from_pretrained('facebook/vit-mae-base'); print('ok hf mae')
"
