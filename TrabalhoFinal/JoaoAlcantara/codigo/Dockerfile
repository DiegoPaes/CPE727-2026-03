# Imagem base padrão com PyTorch + CUDA; pode ser alterada no build para CPU:
#   docker build --build-arg BASE_IMAGE=python:3.12-slim -t compressor-dl:cpu .
ARG BASE_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    PYTHONPATH=/app

WORKDIR /app

# Instala dependências primeiro para aproveitar cache das camadas Docker
COPY requirements.txt ./
RUN pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Cria usuário não-root (UID padrão 1000 para compatibilidade com volumes no host)
ARG APP_UID=1000
ARG APP_GID=1000
RUN if ! getent group "${APP_GID}" >/dev/null; then groupadd -g "${APP_GID}" appuser; fi \
    && if ! getent passwd "${APP_UID}" >/dev/null; then \
         useradd -m -u "${APP_UID}" -g "${APP_GID}" -s /bin/bash appuser; \
       else \
         EXISTING_USER="$(getent passwd "${APP_UID}" | cut -d: -f1)"; \
         usermod -l appuser -d /home/appuser -m "${EXISTING_USER}" 2>/dev/null || true; \
       fi \
    && mkdir -p /app/data /app/results /tmp/matplotlib \
    && chmod 1777 /tmp/matplotlib \
    && chown -R "${APP_UID}:${APP_GID}" /app

# Copia o código-fonte do projeto
COPY --chown=${APP_UID}:${APP_GID} ai/ ./ai/
COPY --chown=${APP_UID}:${APP_GID} eda/ ./eda/
COPY --chown=${APP_UID}:${APP_GID} scripts/ ./scripts/
COPY --chown=${APP_UID}:${APP_GID} run.py README.md ./

USER ${APP_UID}:${APP_GID}

# Comando padrão: executa o pipeline completo de treinamento e avaliação
CMD ["python", "run.py", "--config", "ai/config.yaml"]
