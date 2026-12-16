"""Utilitário adicional: reexecuta TF-IDF+RL original e avalia o teste reservado."""
from pathlib import Path
import runpy
from sklearn.metrics import accuracy_score, f1_score

ROOT=Path(__file__).resolve().parents[1]
script=ROOT/'codigos'/'baseline_folha_completo.py'
print('Executando código original de treino/validação da regressão...')
espaco=runpy.run_path(str(script),run_name='cpe727_baseline_original')
teste=espaco['recorte'].iloc[espaco['indices_teste']]
assert len(teste)==11971
X=espaco['vetorizador'].transform(teste['texto_modelo'].tolist())
y=teste['category'].astype(str).to_numpy()
p=espaco['modelo'].predict(X)
print('ACURÁCIA TESTE:',round(accuracy_score(y,p),6))
print('F1 MACRO TESTE:',round(f1_score(y,p,average='macro'),6))
print('Nota: este utilitário retreina apenas a regressão, não os modelos neurais.')
