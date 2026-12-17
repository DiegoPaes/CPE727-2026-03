#!/usr/bin/env bash
# Executa os scripts em sequência. Sem argumentos: pipeline completo. Com argumentos: somente os indicados.
#   docker run ... ufrj-dl                      -> tudo
#   docker run ... ufrj-dl comparar_modelos.py  -> somente esse
set -euo pipefail

if [ "$#" -gt 0 ]; then
    SCRIPTS=("$@")
else
    # comparar_modelos.py lê os *_resultados.json dos dois treinamentos; gradcam usa os modelos finais;
    # o benchmark vai por último e sozinho, para não distorcer os tempos.
    SCRIPTS=(modelo_cnn.py modelo_transformer.py comparar_modelos.py gradcam.py benchmark_inferencia.py)
fi

if [ ! -d /data/imagens/train ] || [ ! -d /data/imagens/test ]; then
    echo "ERRO: esperava-se /data/imagens/train e /data/imagens/test (estrutura ImageFolder: BEN/ e MAL/)." >&2
    exit 1
fi

mkdir -p /work/graficas /work/resultados /work/modelos
cd /work      # benchmark_inferencia.py grava benchmark_inferencia.txt no diretório atual
nvidia-smi -L || echo "AVISO: a GPU não está visível (faltou --gpus all?)" >&2

for s in "${SCRIPTS[@]}"; do
    echo; echo "================ $s ($(date '+%F %T')) ================"
    python "/app/$s"
done
echo; echo "Pipeline concluído: $(date '+%F %T')"
