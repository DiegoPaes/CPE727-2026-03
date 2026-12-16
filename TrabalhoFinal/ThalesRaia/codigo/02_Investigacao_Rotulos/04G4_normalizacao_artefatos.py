"""04G.4 - Diagnostico de artefatos residuais, sem leitura de IQ."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, f1_score, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import SEMENTE, PASTAS
SRC = ROOT / '06_Resultados' / '04G3_validacao_artefatos'
OUT = ROOT / '06_Resultados' / '04G4_normalizacao_artefatos'
CLASSES = ['Radar'] + ['LTE_'+p for p in PASTAS]


def representations(X):
    med = np.median(X, axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return {'E1': X, 'E2': med, 'E3': X-med,
            'E4': (X-X.mean(axis=1, keepdims=True))/np.maximum(sd, 1e-12)}


def main():
    df = pd.read_csv(SRC/'caracteristicas.csv', sep=';')
    old = pd.read_csv(SRC/'predicoes.csv', sep=';')
    cols = [f'psd_{j:03}' for j in range(128)]
    assert not df.duplicated(['controle','arquivo','classe']).any()
    assert np.isfinite(df[cols].to_numpy()).all()
    OUT.mkdir(parents=True, exist_ok=True)
    results, predictions = [], []
    for control in ['C1','C2']:
        d = df[df.controle==control].reset_index(drop=True)
        y = d.classe.to_numpy(); groups = d.arquivo.to_numpy()
        X = d[cols].to_numpy()
        # Recupera exatamente as particoes originais, sem novo sorteio.
        o = old[old.controle==control]
        assert not o.duplicated(['arquivo','real']).any()
        foldmap = o.groupby('arquivo').fold.agg(['first','nunique'])
        assert (foldmap['nunique']==1).all()
        folds = d.arquivo.map(foldmap['first']).to_numpy()
        assert np.isfinite(folds).all() and set(folds)==set(range(1,6))
        for exp, Z in representations(X).items():
            for fold in range(1,6):
                tr,te = np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
                assert not set(groups[tr]) & set(groups[te])
                model = RandomForestClassifier(n_estimators=200, random_state=SEMENTE+fold,n_jobs=2,class_weight='balanced')
                model.fit(Z[tr],y[tr]); pred=model.predict(Z[te])
                results.append(dict(experimento=exp,controle=control,fold=fold,acuracia_balanceada=balanced_accuracy_score(y[te],pred),f1_macro=f1_score(y[te],pred,labels=CLASSES,average='macro',zero_division=0)))
                predictions.extend(dict(experimento=exp,controle=control,fold=fold,arquivo=groups[k],pasta=d.pasta.iloc[k],real=y[k],previsto=p) for k,p in zip(te,pred))
            print(control,exp,'concluido',flush=True)
    res=pd.DataFrame(results); pred=pd.DataFrame(predictions)
    res.to_csv(OUT/'metricas_E1_E4.csv',sep=';',index=False)
    pred.to_csv(OUT/'predicoes_E1_E4.csv',sep=';',index=False)
    summary=res.groupby(['controle','experimento'])[['acuracia_balanceada','f1_macro']].agg(['mean','std'])
    summary.to_csv(OUT/'resumo_E1_E4.csv',sep=';'); print('\nE1-E4:\n',summary*100)
    check=pred[pred.experimento=='E1'].merge(old,on=['controle','fold','arquivo','real'],suffixes=('_novo','_original'),validate='one_to_one')
    assert len(check)==len(old)
    print('Concordancia E1 com previsoes originais:',(check.previsto_novo==check.previsto_original).mean())
    # E5: controles Radar, cruzamento da pasta com as previsoes.
    for (control,exp),sub in pred[pred.real=='Radar'].groupby(['controle','experimento']):
        tab=pd.crosstab(sub.pasta,sub.previsto).reindex(index=PASTAS,columns=CLASSES,fill_value=0)
        tab.to_csv(OUT/f'E5_{control}_{exp}.csv',sep=';')
        if control=='C2': print('\nE5 C2',exp,'\n',tab)
    # E6: somente controles LTE, um por captura, 100 por pasta.
    # Evita que a mistura de filtros Radar/LTE seja um atalho adicional.
    rr=[]
    for control in ['C1','C2']:
        d=df[(df.controle==control)&(df.classe!='Radar')].reset_index(drop=True)
        y=d.pasta.to_numpy(); groups=d.arquivo.to_numpy()
        assert len(set(groups))==len(groups)
        X=d[cols].to_numpy()
        splits=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEMENTE).split(X,y,groups))
        for exp,Z in representations(X).items():
            for fold,(tr,te) in enumerate(splits,1):
                assert not set(groups[tr]) & set(groups[te])
                model=RandomForestClassifier(n_estimators=200,random_state=SEMENTE+fold,n_jobs=2,class_weight='balanced')
                model.fit(Z[tr],y[tr]); p=model.predict(Z[te])
                rr.append(dict(controle=control,experimento=exp,fold=fold,acuracia_balanceada=balanced_accuracy_score(y[te],p),f1_macro=f1_score(y[te],p,labels=PASTAS,average='macro',zero_division=0)))
    r6=pd.DataFrame(rr); r6.to_csv(OUT/'E6_metricas.csv',sep=';',index=False)
    s6=r6.groupby(['controle','experimento'])[['acuracia_balanceada','f1_macro']].agg(['mean','std'])
    s6.to_csv(OUT/'E6_resumo.csv',sep=';'); print('\nE6 (referencia 25%):\n',s6*100)
    for data,name,chance in [(res,'E1_E4',20),(r6,'E6',25)]:
        fig,ax=plt.subplots(figsize=(8,5)); xx=np.arange(4)
        for i,control in enumerate(['C1','C2']):
            s=data[data.controle==control].groupby('experimento').acuracia_balanceada.agg(['mean','std']).reindex(['E1','E2','E3','E4'])*100
            ax.bar(xx+(i-.5)*.36,s['mean'],.36,yerr=s['std'],capsize=4,label=control)
        ax.axhline(chance,ls='--',color='gray',label='Acaso'); ax.set(xticks=xx,xticklabels=['E1','E2','E3','E4'],ylabel='Acuracia balanceada (%)',ylim=(0,105),title=name); ax.legend(); fig.tight_layout(); fig.savefig(OUT/f'comparacao_{name}.png',dpi=180); plt.close(fig)
    for exp in ['E1','E2','E3','E4']:
        fig,axes=plt.subplots(1,2,figsize=(12,5))
        for control,ax in zip(['C1','C2'],axes):
            s=pred[(pred.controle==control)&(pred.experimento==exp)]
            ConfusionMatrixDisplay.from_predictions(s.real,s.previsto,labels=CLASSES,ax=ax,colorbar=False,cmap='Blues',xticks_rotation=45); ax.set_title(control)
        fig.tight_layout(); fig.savefig(OUT/f'matrizes_{exp}.png',dpi=150); plt.close(fig)
    print('\nResultados:',OUT,'\nNenhum arquivo original alterado.')

if __name__=='__main__': main()
