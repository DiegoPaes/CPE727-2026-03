# Imagem pública PyTorch 2.6.0/CUDA 12.4, compatível com GPU NVIDIA no host.
# A imagem e as dependências foram especificadas, mas o build completo não foi
# executado neste ambiente; veja AUDITORIA_E_LIMITACOES.md.
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface
WORKDIR /app

COPY requirements_docker.txt .
RUN python -m pip install --no-cache-dir -r requirements_docker.txt
COPY . .

# Auditoria de CSVs existentes como comando padrão (não demanda GPU).
CMD ["python", "ferramentas/verificar_resultados.py"]
