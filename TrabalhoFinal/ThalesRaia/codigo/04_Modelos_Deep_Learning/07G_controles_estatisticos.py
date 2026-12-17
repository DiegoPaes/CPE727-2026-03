"""Diagnostico estatistico: somente as 500 amostras do piloto 07E."""
import importlib, hashlib, json, time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
B=importlib.import_module('07B_dataset')
P=importlib.import_module('07E_teste_preliminar')
T=importlib.import_module('07D_treinamento')
SEED=42
THRESHOLDS=np.array([0,5,10,15,20,25,30,35,40])
EDGES=np.r_[-np.inf,np.arange(-20,65,5),np.inf]
PERCENTILES=[1,5,10,25,50,75,90,95,99]

def features(db):
    a=np.asarray(db,dtype=np.float64).ravel()
    if not np.isfinite(a).all(): raise ValueError('Dados nao finitos')
    g1=np.array([np.mean(10**(a/10))])
    g2=np.r_[a.mean(),a.std(),np.percentile(a,PERCENTILES)]
    g3=np.array([(a>t).mean() for t in THRESHOLDS])
    g4=np.histogram(a,bins=EDGES)[0]/a.size
    return [g1,g2,g3,g4,np.concatenate([g1,g2,g3,g4])]

def extract(ds,split):
    rows=[]; vectors={f'G{k}':[] for k in range(1,7)}
    for x,y,i in ds:
        db=x[0].numpy().astype(np.float64)*B.SCALE
        raw=features(db); centered=features(db-np.median(db))[-1]
        for key,v in zip(vectors,raw+[centered]): vectors[key].append(v)
        rows.append(dict(indice=int(i),rotulo=int(y),piloto=split,mediana_dB=float(np.median(db))))
    return pd.DataFrame(rows),{k:np.stack(v) for k,v in vectors.items()}

def main():
    start=time.perf_counter(); cat=B.Catalogo(); tr,va=P.split(cat.selecionar('E1','treino'))
    root=B.ROOT/'06_Resultados'; src=root/'07E_teste_preliminar'/'selecao.csv'
    old=pd.read_csv(src,sep=';'); cols=['indice','classe','chave','bloco','piloto']
    selected=pd.concat([tr.assign(piloto='treino'),va.assign(piloto='validacao')])
    def canonical(d): return d[cols].sort_values('indice').reset_index(drop=True)
    if not canonical(old).equals(canonical(selected)): raise ValueError('Selecao diferente de 07E')
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    prev=json.loads((root/'07F_controles_discriminantes'/'resumo.json').read_text(encoding='utf-8'))
    if digest!=prev['sha256_selecao_07E']: raise ValueError('Hash diferente de 07F')
    out=root/'07G_controles_estatisticos'; out.mkdir(parents=True,exist_ok=False)
    selected.to_csv(out/'selecao.csv',sep=';',index=False)
    a,x=extract(B.Espectrogramas(tr,cat.x_path),'treino'); b,z=extract(B.Espectrogramas(va,cat.x_path),'validacao')
    report=dict(status='OK',seed=SEED,treino=len(a),validacao=len(b),avaliacao_definitiva_lida=False,sha256_selecao_07E=digest,limiares_dB=THRESHOLDS.tolist(),bordas_histograma_dB=['-inf']+EDGES[1:-1].tolist()+['inf'],percentis=PERCENTILES,centralizacao_G6='mediana individual em dB',arvores=200,controles={})
    pred=b.copy(); table=pd.concat([a,b],ignore_index=True)
    for key in x:
        tick=time.perf_counter(); rf=RandomForestClassifier(n_estimators=200,random_state=SEED,n_jobs=4)
        rf.fit(x[key],a.rotulo); p=rf.predict(z[key]); pred[key]=p
        r=T.metrics(confusion_matrix(b.rotulo,p,labels=range(5)))
        r.update(features=x[key].shape[1],tempo_rf_s=time.perf_counter()-tick)
        report['controles'][key]=r
        for j,v in enumerate(np.vstack([x[key],z[key]]).T): table[f'{key}_{j:02d}']=v
        print(key,json.dumps(r),flush=True)
    table.to_csv(out/'caracteristicas.csv',sep=';',index=False)
    pred.to_csv(out/'predicoes.csv',sep=';',index=False)
    report['tempo_total_s']=time.perf_counter()-start
    (out/'resumo.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Resultados:',out)

if __name__=='__main__': main()
