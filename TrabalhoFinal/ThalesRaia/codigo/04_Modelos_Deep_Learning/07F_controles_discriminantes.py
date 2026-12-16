"""Controles do piloto 07E. Somente treino D1; X em leitura."""
import importlib, json, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
B=importlib.import_module('07B_dataset')
M=importlib.import_module('07C_modelos')
T=importlib.import_module('07D_treinamento')
P=importlib.import_module('07E_teste_preliminar')
SEED=42

class Controle(Dataset):
    def __init__(self, base, mode, treino):
        self.base=base; self.mode=mode; self.labels=None
        if mode=='C2' and treino:
            self.labels=np.random.default_rng(4202).permutation(base.labels)
    def __len__(self): return len(self.base)
    def __getitem__(self,k):
        x,y,i=self.base[k]
        if self.labels is not None: y=int(self.labels[k])
        if self.mode in ('C3','C4'):
            axis=2 if self.mode=='C3' else 1
            rng=np.random.default_rng([SEED,int(self.mode[1]),int(i)])
            x=x.index_select(axis,torch.from_numpy(rng.permutation(x.shape[axis])))
        return x,y,i

def loader(ds,train):
    return DataLoader(ds,batch_size=8,shuffle=train,num_workers=0,generator=torch.Generator().manual_seed(SEED))

def profiles(ds):
    features=[]; labels=[]
    for x,y,i in ds:
        db=x[0].numpy().astype(np.float64)*B.SCALE
        features.append(10*np.log10(np.mean(10**(db/10),axis=1)))
        labels.append(y)
    return np.asarray(features),np.asarray(labels)

def main():
    cat=B.Catalogo(); tr,va=P.split(cat.selecionar('E1','treino'))
    src=B.ROOT/'06_Resultados'/'07E_teste_preliminar'/'selecao.csv'
    old=pd.read_csv(src,sep=';'); cols=['indice','classe','chave','bloco','piloto']
    selected=pd.concat([tr.assign(piloto='treino'),va.assign(piloto='validacao')])
    assert old[cols].sort_values('indice').reset_index(drop=True).equals(selected[cols].sort_values('indice').reset_index(drop=True)), 'Selecao diferente de 07E'
    out=B.ROOT/'06_Resultados'/'07F_controles_discriminantes'; out.mkdir(parents=True,exist_ok=False)
    selected.to_csv(out/'selecao.csv',sep=';',index=False)
    a=B.Espectrogramas(tr,cat.x_path); b=B.Espectrogramas(va,cat.x_path)
    report=dict(status='OK',seed=SEED,treino=len(a),validacao=len(b),avaliacao_definitiva_lida=False,sha256_selecao_07E=hashlib.sha256(src.read_bytes()).hexdigest(),controles={})
    for mode in ('C0','C1','C2','C3','C4'):
        start=time.perf_counter(); T.seed_all(SEED)
        if mode=='C1':
            x,y=profiles(a); z,w=profiles(b)
            rf=RandomForestClassifier(n_estimators=200,random_state=SEED,n_jobs=4)
            rf.fit(x,y); pred=rf.predict(z)
            r={'validacao_melhor':T.metrics(confusion_matrix(w,pred,labels=range(5))),'features':64}
        else:
            train=Controle(a,mode,True); val=Controle(b,mode,False)
            if mode=='C2':
                pd.DataFrame({'indice':a.indices,'rotulo_real':a.labels,'rotulo_permutado':train.labels}).to_csv(out/'rotulos_C2.csv',sep=';',index=False)
                assert np.array_equal(np.bincount(a.labels),np.bincount(train.labels))
            model=M.criar_modelo('M2')
            r=T.fit(model,loader(train,True),loader(val,False),'M2',epochs=10,patience=5)
            r['validacao_melhor']=T.epoch(model,loader(val,False))
            if mode=='C2': r['fracao_rotulos_inalterados']=float(np.mean(a.labels==train.labels))
            T.save_run(model,r,out/mode)
        r['tempo_total_s']=time.perf_counter()-start
        report['controles'][mode]={k:v for k,v in r.items() if k!='history'}
        print(mode,json.dumps(report['controles'][mode]),flush=True)
        (out/'resumo_parcial.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (out/'resumo.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Resultados:',out)

if __name__=='__main__': main()
