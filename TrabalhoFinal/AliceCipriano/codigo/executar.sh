#!/bin/sh
# Roda os dois notebooks (com saída gravada neles) e reúne as figuras do artigo.
set -e
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 simulation_conformal_phi.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 simulation_conformal_mnist.ipynb
python figuras_artigo.py
