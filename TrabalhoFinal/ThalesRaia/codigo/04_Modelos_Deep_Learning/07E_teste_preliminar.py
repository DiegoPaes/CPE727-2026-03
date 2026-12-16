"""Piloto exclusivamente no treino D1, separado por bloco e captura."""
import importlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
B=importlib.import_module('07B_dataset')
M=importlib.import_module('07C_modelos')
T=importlib.import_module('07D_treinamento')
SEED=42

def split(rows):
    assert rows.conjunto.eq('treino').all()
    rng=np.random.default_rng(SEED)
    blocks=[]
    for _,g in rows.groupby(['pasta','condicao'],sort=True):
        choices=sorted(g.bloco.unique()); assert len(choices)==4
        blocks.append(rng.choice(choices))
    valpool=rows[rows.bloco.isin(blocks)]
    trainpool=rows[~rows.bloco.isin(blocks)]
    def sample(pool, validation):
        parts=[]
        for (cls,pasta,cond),g in pool.groupby(['classe','pasta','condicao'],sort=True):
            # Radar: 20/80 across 8 strata; validation alternates 2/3.
            n=(2+int((sorted(pool.pasta.unique()).index(pasta)+int(cond=='superior'))%2)) if validation and cls=='Radar' else (10 if cls=='Radar' else (10 if validation else 40))
            parts.append(g.sample(n=n,random_state=int(rng.integers(2**31))))
        return pd.concat(parts).sort_values('indice').reset_index(drop=True)
    tr,va=sample(trainpool,False),sample(valpool,True)
    for key in ('indice','chave','bloco'): assert not set(tr[key])&set(va[key])
    assert tr.groupby('classe').size().to_dict()=={c:80 for c in B.CLASSES}
    assert va.groupby('classe').size().to_dict()=={c:20 for c in B.CLASSES}
    return tr,va

def main():
    cat=B.Catalogo(); tr,va=split(cat.selecionar('E1','treino'))
    out=B.ROOT/'06_Resultados'/'07E_teste_preliminar'
    out.mkdir(parents=True,exist_ok=False)
    pd.concat([tr.assign(piloto='treino'),va.assign(piloto='validacao')]).to_csv(out/'selecao.csv',sep=';',index=False)
    def loader(rows,shuffle,unlabeled=False):
        return DataLoader(B.Espectrogramas(rows,cat.x_path,sem_rotulos=unlabeled),batch_size=8,shuffle=shuffle,num_workers=0,generator=torch.Generator().manual_seed(SEED))
    report=dict(status='OK',seed=SEED,treino=len(tr),validacao_interna=len(va),avaliacao_definitiva_lida=False,modelos={})
    for name in ('M1','M2','M3','M4'):
        T.seed_all(SEED); model=M.criar_modelo(name); r={}; start=time.perf_counter()
        if name=='M4':
            r['pretreino']=T.pretrain(model,loader(tr,True,True),epochs=5)
        r.update(T.fit(model,loader(tr,True),loader(va,False),name,epochs=10,patience=5))
        r['validacao_melhor']=T.epoch(model,loader(va,False))
        r['tempo_total_s']=time.perf_counter()-start
        r['tempo_medio_epoca_s']=float(np.mean([h['train']['seconds']+h['validation']['seconds'] for h in r['history']]))
        T.save_run(model,r,out/name)
        report['modelos'][name]={k:v for k,v in r.items() if k!='history'}
        print(name,json.dumps(report['modelos'][name],ensure_ascii=False),flush=True)
    (out/'resumo.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2)); print('Resultados:',out)

if __name__=='__main__': main()
