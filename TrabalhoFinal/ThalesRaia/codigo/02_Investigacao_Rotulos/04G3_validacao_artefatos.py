"""04G.3 - controles negativos C1/C2; somente leitura do GENESYS."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.signal import firwin, fftconvolve, welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import PASTA, FS, FC, PASTAS, SEMENTE
from importlib import import_module
pilot = import_module('04G1_validacao_multibanda')
representation = import_module('04G2_padronizacao_representacao')
OUT = ROOT / '06_Resultados' / '04G3_validacao_artefatos'
CLASSES = ['Radar'] + ['LTE_'+p for p in PASTAS]

def features(x):
    f,p = welch(x,fs=FS,nperseg=4096,return_onesided=False,detrend=False)
    p = np.fft.fftshift(p)
    # Mesma grade para todas as classes, sem usar o corte como atributo.
    return 10*np.log10(np.maximum(p.reshape(128,32).mean(axis=1),1e-30))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEMENTE)
    rows=[]
    for pasta in PASTAS:
        df=pilot.candidatos(pasta).sample(n=100,random_state=SEMENTE)
        for i,(_,r) in enumerate(df.iterrows()):
            x=np.fromfile((PASTA/str(r.arquivo).replace('\\','/')).with_suffix('.sigmf-data'),dtype='<c8')
            if len(x)!=1228800 or not np.isfinite(x).all(): raise ValueError(r.arquivo)
            power=representation.floor_estimate(x,r)
            # 25 radares por pasta e 100 LTE por pasta: 100 por classe.
            cl,cr=(3.5,3.5) if pasta=='5M' else (r.bl/2+0.15,1.5)
            targets=[('LTE_'+pasta,cl)]
            if i<25: targets.append(('Radar',cr))
            for label,cut in targets:
                h=firwin(257,cut*1e6,fs=FS,window=('kaiser',8.6))
                c1=fftconvolve(representation.noise(rng,len(x),power),h,mode='same')[128:-128].astype(np.complex64)
                g=np.sqrt(np.maximum(0,1-np.abs(np.fft.fft(h,len(c1)))**2))
                c2=c1+np.fft.ifft(np.fft.fft(representation.noise(rng,len(c1),power))*g).astype(np.complex64)
                for name,y in [('C1',c1),('C2',c2)]:
                    rows.append(dict(arquivo=r.arquivo,pasta=pasta,classe=label,controle=name,**{f'psd_{j:03}':v for j,v in enumerate(features(y))}))
            print(f'{pasta}: {i+1}/100',flush=True)
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'caracteristicas.csv',sep=';',index=False)
    results=[]; predictions=[]
    for name in ['C1','C2']:
        d=df[df.controle==name].reset_index(drop=True)
        X=d.filter(regex='^psd_').to_numpy(); y=d.classe.to_numpy(); groups=d.arquivo.to_numpy()
        cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEMENTE)
        for fold,(tr,te) in enumerate(cv.split(X,y,groups),1):
            assert not set(groups[tr]) & set(groups[te])
            model=RandomForestClassifier(n_estimators=200,random_state=SEMENTE+fold,n_jobs=2,class_weight='balanced')
            model.fit(X[tr],y[tr]); pred=model.predict(X[te])
            results.append(dict(controle=name,fold=fold,acuracia_balanceada=balanced_accuracy_score(y[te],pred),f1_macro=f1_score(y[te],pred,average='macro',labels=CLASSES,zero_division=0)))
            predictions.extend(dict(controle=name,fold=fold,arquivo=groups[k],real=y[k],previsto=p) for k,p in zip(te,pred))
    res=pd.DataFrame(results); res.to_csv(OUT/'metricas.csv',sep=';',index=False)
    pred=pd.DataFrame(predictions); pred.to_csv(OUT/'predicoes.csv',sep=';',index=False)
    summary=res.groupby('controle')[['acuracia_balanceada','f1_macro']].agg(['mean','std'])
    print(summary); summary.to_csv(OUT/'resumo.csv',sep=';')
    for name in ['C1','C2']:
        d=pred[pred.controle==name]; cm=confusion_matrix(d.real,d.previsto,labels=CLASSES)
        fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(cm,cmap='Blues'); fig.colorbar(im,ax=ax)
        ax.set(xticks=range(5),yticks=range(5),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Previsto',ylabel='Real',title=f'Controle {name}')
        for i in range(5):
            for j in range(5): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
        fig.tight_layout(); fig.savefig(OUT/f'matriz_{name}.png',dpi=150); plt.close(fig)
    print('Referencia aleatoria balanceada: 20%. Resultados:',OUT)
    print('Nenhum arquivo original alterado; nenhum dataset de sinais reais criado.')
if __name__=='__main__': main()
