# Ambiente do experimento (CPE727, trabalho final). As versões vêm do uv.lock (torch 2.11 + CUDA 12.8 no Linux).
#   docker build -t ood-ssl .
#   docker run --rm --gpus all --shm-size=8g -v "$PWD/ood_data:/data" ood-ssl scripts/pipeline.sh
# Dados, pesos pré-treinados, checkpoints e resultados ficam em /data (OOD_ROOT), um volume montado; nada disso entra na imagem.
# As rodas do PyTorch cu128 trazem as bibliotecas CUDA; o host só precisa do driver NVIDIA (>= 570) e do NVIDIA Container Toolkit.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OOD_ROOT=/data \
    OOD_BEST_HP=/data/best_hp.json \
    UV_FROZEN=1
WORKDIR /app

# 1) dependências (camada em cache enquanto pyproject.toml e uv.lock não mudarem)
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --extra dev --no-install-project

# 2) o código do experimento
COPY src ./src
COPY scripts ./scripts
COPY configs ./configs
COPY tests ./tests
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --extra dev

ENV PATH="/app/.venv/bin:$PATH"
VOLUME ["/data"]
CMD ["bash"]
