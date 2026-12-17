"""06D: controles negativos na representacao A3. Executar em 03_Preparacao_Dataset."""
from pathlib import Path
import sys
import json
from importlib import import_module
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import firwin, fftconvolve
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'02_Investigacao_Rotulos'))
from config import PASTA, FS, PASTAS, SEMENTE
pilot=import_module('04G1_validacao_multibanda')
rep=import_module('04G2_padronizacao_representacao')
a=import_module('06A_preparacao_lote_piloto')
c=import_module('06C2_reducao_assimetrica')
OUT=ROOT/'06_Resultados'/'06D_validacao_final_controles_negativos'
N=100; EPOCHS=12; BATCH=8; THREADS=2
EXPS={'D1':('C1','mediana'),'D2':('C1','piso'),'D3':('C2','mediana'),'D4':('C2','piso')}

def controls(n,cut,power,rng):
    h=firwin(257,cut*1e6,fs=FS,window=('kaiser',8.6))
    c1=fftconvolve(rep.noise(rng,n,power),h,mode='same')[128:-128].astype(np.complex64)
    g=np.sqrt(np.maximum(0,1-np.abs(np.fft.fft(h,len(c1)))**2))
    c2=c1+np.fft.ifft(np.fft.fft(rep.noise(rng,len(c1),power))*g).astype(np.complex64)
    return c1,c2

def generate():
    rng=np.random.default_rng(SEMENTE); rows=[]
    # Mesma selecao de 04G3, para comparabilidade. Nunca usar como teste definitivo.
    maps={k:np.lib.format.open_memmap(OUT/f'{k}.npy',mode='w+',dtype='float32',shape=(5*N,64,2398)) for k in EXPS}
    for folder in PASTAS:
        df=pilot.candidatos(folder).sample(n=N,random_state=SEMENTE)
        for i,(_,r) in enumerate(df.iterrows()):
            x=np.fromfile((PASTA/str(r.arquivo).replace('\\','/')).with_suffix('.sigmf-data'),dtype='<c8')
            if len(x)!=1228800 or not np.isfinite(x).all(): raise ValueError(r.arquivo)
            power=rep.floor_estimate(x,r)
            if not np.isfinite(power) or power<=0: raise ValueError('Piso invalido')
            ref=10*np.log10(power/FS)
            cl,cr=(3.5,3.5) if folder=='5M' else (r.bl/2+0.15,1.5)
            targets=[('LTE_'+folder,cl)]+([('Radar',cr)] if i<N//4 else [])
            for label,cut in targets:
                idx=len(rows)
                for j,y in enumerate(controls(len(x),cut,power,rng)):
                    _,_,s=a.spectrum(y)
                    if s.shape!=(1024,2398) or not np.isfinite(s).all(): raise ValueError('PSD invalida')
                    # Mesma ordem de 06C2: referencia antes do pooling linear.
                    for k,base in [(1+2*j,float(np.median(s))),(2+2*j,ref)]:
                        z,_,_=c.pool(10**((s.astype('float64')-base)/10),64,2398)
                        maps[f'D{k}'][idx]=c.db(z)
                rows.append(dict(arquivo=a.key(r.arquivo),pasta=folder,classe=label,indice=idx))
            print(f'Geracao {folder}: {i+1}/{N}',flush=True)
    for m in maps.values(): m.flush()
    d=pd.DataFrame(rows)
    assert len(d)==5*N and d.arquivo.nunique()==4*N and (d.classe.value_counts()==N).all()
    d.to_csv(OUT/'manifesto.csv',sep=';',index=False)
    return d

class CNN(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,8,5,stride=(2,4),padding=2),nn.ReLU(),nn.AvgPool2d(2),nn.Conv2d(8,16,3,padding=1),nn.ReLU(),nn.AvgPool2d(2),nn.Conv2d(16,24,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((8,4)),nn.Flatten(),nn.Linear(24*8*4,n))
    def forward(self,x): return self.net(x)

def cnn_predict(X,tr,te,y,n,seed):
    torch.manual_seed(seed)
    model=CNN(n); opt=torch.optim.Adam(model.parameters(),lr=0.001)
    # Escala fixa comum; nao normalizar cada entrada novamente.
    def tensor(ids): return torch.from_numpy(np.array(X[ids],dtype='float32')[:,None]/40)
    loader=DataLoader(TensorDataset(tensor(tr),torch.tensor(y[tr],dtype=torch.long)),batch_size=BATCH,shuffle=True,generator=torch.Generator().manual_seed(seed))
    weights=len(tr)/(n*np.bincount(y[tr],minlength=n))
    loss=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32))
    for epoch in range(EPOCHS):
        model.train()
        for xx,yy in loader:
            opt.zero_grad(); l=loss(model(xx),yy); l.backward(); opt.step()
    model.eval(); pred=[]
    with torch.no_grad():
        for xx in DataLoader(tensor(te),batch_size=BATCH): pred.extend(model(xx).argmax(1).numpy())
    return np.asarray(pred)

def main():
    torch.set_num_threads(THREADS)
    if OUT.exists(): raise FileExistsError(f'Renomeie a pasta anterior: {OUT}')
    OUT.mkdir(parents=True)
    (OUT/'parametros.json').write_text(json.dumps(dict(seed=SEMENTE,n=N,epochs=EPOCHS,batch=BATCH,shape=[64,2398],experimentos=EXPS),indent=2))
    d=generate(); results=[]; predictions=[]
    for exp in EXPS:
        X=np.load(OUT/f'{exp}.npy',mmap_mode='r')
        # RF usa perfil espectral de potencia linear, derivado da mesma matriz A3.
        F=np.stack([c.db(np.mean(10**(z.astype('float64')/10),axis=1)) for z in X])
        for task in ['classe','pasta']:
            # Pasta: somente LTE (100 capturas por pasta, sem duplicar radar).
            ids=np.arange(len(d)) if task=='classe' else np.flatnonzero(d.classe.ne('Radar'))
            labels,y=np.unique(d[task].to_numpy(),return_inverse=True)
            groups=d.arquivo.to_numpy(); cv=StratifiedGroupKFold(5,shuffle=True,random_state=SEMENTE)
            for fold,(itr,ite) in enumerate(cv.split(ids,y[ids],groups[ids]),1):
                tr,te=ids[itr],ids[ite]; assert not set(groups[tr])&set(groups[te])
                assert len(np.unique(y[tr]))==len(labels) and len(np.unique(y[te]))==len(labels)
                rf=RandomForestClassifier(n_estimators=200,random_state=SEMENTE+fold,n_jobs=2,class_weight='balanced')
                rf.fit(F[tr],y[tr])
                for model,pred in [('RF',rf.predict(F[te])),('CNN',None)]:
                    if pred is None: pred=cnn_predict(X,tr,te,y,len(labels),SEMENTE+fold)
                    row=dict(experimento=exp,tarefa=task,modelo=model,fold=fold,acuracia_balanceada=balanced_accuracy_score(y[te],pred),f1_macro=f1_score(y[te],pred,average='macro',labels=np.arange(len(labels)),zero_division=0))
                    results.append(row); print(row,flush=True)
                    predictions.extend(dict(experimento=exp,tarefa=task,modelo=model,fold=fold,arquivo=groups[k],real=labels[y[k]],previsto=labels[p]) for k,p in zip(te,pred))
                    pd.DataFrame(results).to_csv(OUT/'metricas.csv',sep=';',index=False)
                    pd.DataFrame(predictions).to_csv(OUT/'predicoes.csv',sep=';',index=False)
    res=pd.DataFrame(results); pred=pd.DataFrame(predictions)
    summary=res.groupby(['experimento','tarefa','modelo'])[['acuracia_balanceada','f1_macro']].agg(['mean','std'])
    summary.to_csv(OUT/'resumo.csv',sep=';'); print(summary.to_string())
    for (exp,task,model),g in pred.groupby(['experimento','tarefa','modelo']):
        labels=sorted(g.real.unique()); cm=confusion_matrix(g.real,g.previsto,labels=labels)
        fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(cm,cmap='Blues'); fig.colorbar(im,ax=ax)
        ax.set(xticks=range(len(labels)),yticks=range(len(labels)),xticklabels=labels,yticklabels=labels,xlabel='Previsto',ylabel='Real',title=f'{exp} {task} {model}')
        for i in range(len(labels)):
            for j in range(len(labels)): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
        fig.tight_layout(); fig.savefig(OUT/f'matriz_{exp}_{task}_{model}.png',dpi=150); plt.close(fig)
    print('Resultados:',OUT,'\nNenhum arquivo original alterado.')
if __name__=='__main__': main()
