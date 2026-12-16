#!/usr/bin/env bash
# Executa os notebooks de arquiteturas em série, no próprio arquivo (saídas gravadas no .ipynb).
# Experimentos já gravados em resultados.json não são treinados de novo: rodar outra vez só completa o que falta.
# Acompanhe o treino em logs/treino.log.
#
# Uso:  ./rodar_todos.sh                 # todos
#       ./rodar_todos.sh 02-vgg/vgg      # só alguns (caminho sem .ipynb)
#       CV_QUICK=1 ./rodar_todos.sh      # teste rápido (2 épocas, 256 imagens, resultados à parte)
set -u
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NOTEBOOKS=("$@")
[ ${#NOTEBOOKS[@]} -eq 0 ] && NOTEBOOKS=(01-alexnet/alexnet 02-vgg/vgg 03-nin/nin 04-googlenet/googlenet 06-resnet/resnet 07-data-augmentation/data_augmentation 08-transfer-learning/transfer_learning 09-deteccao/deteccao 05-comparacao/comparacao)
mkdir -p logs
for nb in "${NOTEBOOKS[@]}"; do
  echo "$(date +%H:%M:%S)  >>> $nb" | tee -a logs/execucao.log
  if jupyter nbconvert --to notebook --execute --inplace \
       --ExecutePreprocessor.timeout=-1 "$nb.ipynb" >> logs/execucao.log 2>&1; then
    echo "$(date +%H:%M:%S)  ok  $nb" | tee -a logs/execucao.log
  else
    echo "$(date +%H:%M:%S)  ERRO em $nb (veja logs/execucao.log)" | tee -a logs/execucao.log
  fi
done
