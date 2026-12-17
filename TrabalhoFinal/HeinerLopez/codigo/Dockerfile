# Ambiente equivalente ao ufrj312_gpu (Python 3.12, torch 2.6.0+cu124, timm 1.0.29).
# As bibliotecas CUDA vêm dentro das rodas (wheels) do torch; o driver é injetado pelo NVIDIA Container Toolkit (--gpus all).
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HF_HOME=/opt/cache \
    TORCH_HOME=/opt/cache \
    MPLCONFIGDIR=/tmp/mpl

# cairo: necessário para o backend do matplotlib "module://mplcairo.base" usado pelos scripts
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential pkg-config libcairo2-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# Se faltar alguma biblioteca (por exemplo statsmodels ou scikit-posthocs), o comparar_modelos.py rodaria sem erro,
# mas omitiria o McNemar e o Nemenyi; por isso a construção é interrompida aqui se algo não importar.
RUN python -c "import torch, torchvision, timm, sklearn, scipy, pandas, statsmodels, scikit_posthocs, matplotlib, mplcairo, tqdm, PIL; from scipy.stats import studentized_range; print('torch', torch.__version__, '| timm', timm.__version__, '| mpl', matplotlib.__version__)"

# Pesos pré-treinados dentro da imagem (não dependem de ~/.cache nem da internet na hora de executar)
RUN python -c "import timm; [timm.create_model(n, pretrained=True) for n in ('resnet50','vit_base_patch16_224','vit_base_patch32_224')]"

COPY modelo_cnn.py modelo_transformer.py comparar_modelos.py gradcam.py benchmark_inferencia.py run.sh ./

# Substitui os caminhos fixos de /home/hlopez por caminhos do contêiner (os originais não são modificados);
# a construção falha se restar alguma referência a hlopez.
RUN sed -i \
      -e 's#/home/hlopez/ufrj/_imagens_vit#/data/imagens#g' \
      -e 's#/home/hlopez/ufrj/_codigo_deep_learning_comparison/_graficas#/work/graficas#g' \
      -e 's#/home/hlopez/ufrj/_codigo_deep_learning_comparison/_resultados#/work/resultados#g' \
      -e 's#/home/hlopez/ufrj/_codigo_deep_learning_comparison/_modelos#/work/modelos#g' \
      modelo_cnn.py modelo_transformer.py comparar_modelos.py gradcam.py benchmark_inferencia.py \
 && ! grep -n "hlopez" *.py

VOLUME ["/data/imagens", "/work"]
ENTRYPOINT ["bash", "/app/run.sh"]
