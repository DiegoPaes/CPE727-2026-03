"""07B: carregador D1 compartilhado. Executar diretamente para teste somente treino."""
from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
from config import PASTA_PROCESSADOS
BASE = ROOT / 'dados_referencia' / '06E7_consolidacao_dataset'
X_PATH = PASTA_PROCESSADOS / '06E3_geracao_dataset_definitivo' / 'X.npy'
CLASSES = ('Radar','LTE_5M','LTE_10M','LTE_15M','LTE_20M')
LABELS = {c:i for i,c in enumerate(CLASSES)}
SCALE = 40.0
LEVELS = (8,16,40,80,160,312)

def check(ok, msg):
    if not ok: raise ValueError(msg)

class Catalogo:
    def __init__(self, base=BASE, x_path=X_PATH):
        self.x_path = Path(x_path)
        base = Path(base)
        params = json.loads((base/'parametros.json').read_text(encoding='utf-8'))
        tables = []
        for name in ('manifesto_D1','protocolos_D1','eficiencia_amostral_D1'):
            path = base/(name+'.csv')
            check(hashlib.sha256(path.read_bytes()).hexdigest()==params['sha256_saidas'][name], 'Hash divergente: '+name)
            tables.append(pd.read_csv(path,sep=';'))
        self.m,self.p,self.e = tables
        m,p,e = tables
        check(m.indice.is_unique and set(m.indice)==set(range(2240))-{600,740,1350,1540,1720,1770,2190},'Indices D1 invalidos')
        check(set(m.classe)==set(CLASSES),'Classes invalidas')
        check(m.groupby('conjunto').size().to_dict()=={'treino':1593,'validacao':320,'teste':320},'Contagens D1 invalidas')
        check(set(p.protocolo)=={'E1','E2_1','E2_2'},'Protocolos invalidos')
        for name,cond in [('E1',None),('E2_1','superior'),('E2_2','inferior')]:
            expected=m.copy()
            if cond:
                expected=expected[(expected.conjunto=='teste')|(expected.condicao==cond)].copy()
                expected.loc[(expected.conjunto=='teste')&(expected.condicao==cond),'conjunto']='teste_referencia'
            actual=p[p.protocolo==name]
            cols=['indice','classe','chave','bloco','conjunto','condicao','pasta']
            check(actual[cols].sort_values('indice').reset_index(drop=True).equals(expected[cols].sort_values('indice').reset_index(drop=True)), 'Protocolo divergente: '+name)
            for key in ('chave','bloco'):
                check(actual.groupby(key).conjunto.nunique().max()==1,'Vazamento: '+key)
        check(set(e.amostras_por_classe)==set(LEVELS),'Niveis E3 invalidos')
        prev=set(); train=m[m.conjunto=='treino']
        for n in LEVELS:
            rows=e[e.amostras_por_classe==n]; ids=set(rows.indice)
            check(prev<=ids<=set(train.indice) and len(ids)==len(rows)==5*n,'Indices E3 invalidos')
            g=train[train.indice.isin(ids)]
            check(g.groupby('classe').size().to_dict()=={c:n for c in CLASSES},'Classes E3 invalidas')
            counts=g.groupby(['classe','pasta','condicao']).size()
            check(len(counts)==16 and all(v==n//(8 if k[0]=='Radar' else 2) for k,v in counts.items()),'Estratos E3 invalidos')
            prev=ids

    def selecionar(self, protocolo='E1', conjunto='treino', n=None):
        check(protocolo in ('E1','E2_1','E2_2','E3'),'Protocolo desconhecido')
        check(conjunto in ('treino','validacao','teste','teste_referencia','pretreino'),'Conjunto desconhecido')
        if protocolo=='E3':
            check(conjunto!='teste_referencia','E3 nao tem teste de referencia')
            if conjunto=='treino':
                check(n in LEVELS,'Informe nivel E3 valido')
                ids=self.e.loc[self.e.amostras_por_classe==n,'indice']
                rows=self.m[self.m.indice.isin(ids)]
            else:
                check(n is None,'n apenas para treino E3')
                rows=self.m[self.m.conjunto==('treino' if conjunto=='pretreino' else conjunto)]
        else:
            check(n is None and conjunto!='pretreino','Parametros exclusivos de E3')
            rows=self.p[(self.p.protocolo==protocolo)&(self.p.conjunto==conjunto)]
        check(len(rows)>0,'Conjunto vazio')
        return rows.sort_values('indice').reset_index(drop=True)

    def loader(self, protocolo='E1', conjunto='treino', n=None, batch_size=8, seed=42):
        rows=self.selecionar(protocolo,conjunto,n)
        ds=Espectrogramas(rows,self.x_path,sem_rotulos=(conjunto=='pretreino'))
        return DataLoader(ds,batch_size=batch_size,shuffle=conjunto in ('treino','pretreino'),num_workers=0,drop_last=False,generator=torch.Generator().manual_seed(seed))

class Espectrogramas(Dataset):
    def __init__(self, rows, x_path, sem_rotulos=False):
        self.indices=rows.indice.to_numpy(dtype=np.int64)
        self.labels=None if sem_rotulos else rows.classe.map(LABELS).to_numpy(dtype=np.int64)
        self.X=np.load(x_path,mmap_mode='r',allow_pickle=False)
        check(self.X.shape==(2240,64,2398) and self.X.dtype==np.float32 and not self.X.flags.writeable,'Formato X invalido')
    def __len__(self): return len(self.indices)
    def __getitem__(self,k):
        i=int(self.indices[k]); a=np.array(self.X[i],dtype=np.float32,copy=True)
        check(np.isfinite(a).all(),f'Amostra nao finita: {i}')
        a/=SCALE
        x=torch.from_numpy(a).unsqueeze(0)
        return x, (-1 if self.labels is None else int(self.labels[k])), i

def main():
    cat=Catalogo(); counts={}
    for p in ('E1','E2_1','E2_2','E3'):
        splits=('treino','validacao','teste')+ (('teste_referencia',) if p.startswith('E2') else ())
        counts[p]={s:len(cat.selecionar(p,s,8 if p=='E3' and s=='treino' else None)) for s in splits}
    counts['E3']['pretreino']=len(cat.selecionar('E3','pretreino'))
    counts['E3']['niveis']={n:len(cat.selecionar('E3','treino',n)) for n in LEVELS}
    start=time.perf_counter(); seen=[]
    for x,y,i in cat.loader(batch_size=8):
        check(x.shape[1:]==(1,64,2398) and x.dtype==torch.float32,'Tensor invalido')
        check(y.dtype==torch.int64 and ((y>=0)&(y<5)).all().item(),'Rotulos invalidos')
        seen.extend(i.tolist())
        if len(seen)==32: break
    check(len(set(seen))==32 and set(seen)<=set(cat.selecionar().indice),'Lote invalido')
    report=dict(status='OK',classes=LABELS,escala_dB=SCALE,contagens=counts,shape_lote=list(x.shape),amostras_lidas=len(seen),tempo_s=time.perf_counter()-start,avaliacao_lida=False)
    out=ROOT/'06_Resultados'/'07B_dataset'; out.mkdir(parents=True,exist_ok=True)
    (out/'validacao.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2)); print('Resultados:',out)

if __name__=='__main__': main()
