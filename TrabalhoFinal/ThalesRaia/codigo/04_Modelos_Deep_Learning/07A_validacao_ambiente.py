"""07A - Validacao do ambiente, sem treinamento ou alteracao do dataset."""
from pathlib import Path
import hashlib
import json
import os
import platform
import sys
import time
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from config import PASTA_PROCESSADOS
X_PATH = PASTA_PROCESSADOS / '06E3_geracao_dataset_definitivo' / 'X.npy'
BASE = ROOT / 'dados_referencia' / '06E7_consolidacao_dataset'
OUT = ROOT / '06_Resultados' / '07A_validacao_ambiente'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    report = dict(python=sys.version, executavel=sys.executable,
                  sistema=platform.platform(), numpy=np.__version__,
                  pandas=pd.__version__, torch=str(torch.__version__),
                  cpu_logicos=os.cpu_count(), threads_torch=torch.get_num_threads(),
                  cuda_disponivel=torch.cuda.is_available())
    print(json.dumps(report, indent=2, ensure_ascii=False))
    params = json.loads((BASE / 'parametros.json').read_text(encoding='utf-8'))
    tables = {}
    for name in ['manifesto_D1', 'protocolos_D1', 'eficiencia_amostral_D1']:
        p = BASE / (name + '.csv')
        check(hashlib.sha256(p.read_bytes()).hexdigest() == params['sha256_saidas'][name], 'Hash divergente: '+name)
        tables[name] = pd.read_csv(p, sep=';')
    m = tables['manifesto_D1']; p = tables['protocolos_D1']; e = tables['eficiencia_amostral_D1']
    check(len(m)==2233 and m.indice.is_unique and m.indice.between(0,2239).all(), 'Manifesto invalido')
    check(set(m.indice)==set(range(2240))-set(params['excluidas']), 'Indices divergentes')
    check(m.groupby('conjunto').size().to_dict()=={'treino':1593,'validacao':320,'teste':320}, 'Contagens invalidas')
    t=m[m.conjunto=='treino']; ids=set(t.indice)
    check(set(e.indice)<=ids and set(p.indice)<=set(m.indice), 'Indices de protocolos invalidos')
    check(p.groupby(['protocolo','bloco']).conjunto.nunique().max()==1, 'Vazamento de bloco')
    check(p.groupby(['protocolo','chave']).conjunto.nunique().max()==1, 'Vazamento de captura')
    check(X_PATH.is_file(), 'X.npy nao encontrado: '+str(X_PATH))
    X=np.load(X_PATH,mmap_mode='r',allow_pickle=False)
    check(X.shape==(2240,64,2398) and X.dtype==np.float32 and not X.flags.writeable, 'Formato X invalido')
    selected=np.random.default_rng(42).choice(t.indice.to_numpy(),32,replace=False)
    start=time.perf_counter(); batch=np.array(X[selected],dtype=np.float32,copy=True); elapsed=time.perf_counter()-start
    check(np.isfinite(batch).all(),'Valores nao finitos na amostra de treino')
    # Teste de operacoes e retropropagacao, com dados sinteticos apenas.
    torch.manual_seed(42)
    model=torch.nn.Sequential(torch.nn.Linear(16,8),torch.nn.ReLU(),torch.nn.Linear(8,5)).cpu()
    logits=model(torch.randn(8,16)); loss=torch.nn.functional.cross_entropy(logits,torch.arange(8)%5); loss.backward()
    check(all(v.grad is not None and torch.isfinite(v.grad).all().item() for v in model.parameters()),'Falha na retropropagacao')
    report.update(status='OK', hashes_D1='OK', shape=list(X.shape), dtype=str(X.dtype),
                  arquivo_X=str(X_PATH), bytes_X=X_PATH.stat().st_size, somente_leitura=True,
                  amostras_treino_lidas=32, tempo_leitura_s=elapsed,
                  minimo_dB=float(batch.min()), maximo_dB=float(batch.max()),
                  media_dB=float(batch.mean()), retropropagacao='OK', avaliacao_lida=False)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'ambiente.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False)); print('Resultados:',OUT)
    print('Nenhum arquivo de entrada alterado.')

if __name__=='__main__':
    main()
