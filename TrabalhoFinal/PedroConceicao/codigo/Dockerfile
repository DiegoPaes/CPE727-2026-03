# Ambiente para reproduzir os resultados do artigo (Python 3.14, versões fixadas em requirements.txt).
# Só CPU: nenhum modelo exige GPU.
FROM python:3.14-slim

WORKDIR /app

# PyTorch só para CPU (a versão padrão do PyPI traz bibliotecas CUDA de vários GB).
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt pyproject.toml ./
COPY src ./src
# O pacote tese precisa ficar em modo editável (-e . em requirements.txt): os caminhos do projeto
# são calculados a partir da localização do código.
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Pasta onde os scripts de figuras gravam as imagens.
RUN mkdir -p apresentacoes/selecao_universo_liquidez2_beamer/img

# Resultados e figuras são gravados em /app/resultados e /app/apresentacoes.
CMD ["python", "-m", "pytest", "-q"]
