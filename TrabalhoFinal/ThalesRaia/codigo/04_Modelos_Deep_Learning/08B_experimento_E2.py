"""E2 D1. Execute no Spyder. FASE='treino' primeiro; teste somente apos congelamento."""
import importlib, hashlib, json, time, copy, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
import joblib

FASE = os.environ.get('GENESYS_FASE', 'treino')
SEEDS = (42,43,44,45,46)
MODELOS = ('M0B','M1','M2','M4') if os.environ.get('GENESYS_MODELOS','artigo') == 'artigo' else ('M0A','M0B','M1','M2','M3','M4')
B=importlib.import_module('07B_dataset')
M=importlib.import_module('07C_modelos')
T=importlib.import_module('07D_treinamento')
BASE_OUT=B.ROOT/'06_Resultados'/'08B_experimento_E2'
PROTOCOLOS=('E2_1','E2_2')
CONFIG=dict(seeds=list(SEEDS),modelos=list(MODELOS),epochs=30,patience=5,batch=8,lr=.001,ae_epochs=15,trees=200,threads=4)

def write(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8'); os.replace(tmp,path)

def digest(path):
    data=path.read_bytes()
    if path.resolve()==Path(__file__).resolve():
        data=b"\n".join(line for line in data.splitlines() if not line.startswith(b"FASE = "))
    return hashlib.sha256(data).hexdigest()

def loader(ds,seed,shuffle=False):
    return DataLoader(ds,batch_size=8,shuffle=shuffle,num_workers=0,generator=torch.Generator().manual_seed(seed))

def extract(ds):
    start=time.perf_counter(); a=[]; b=[]; y=[]; ids=[]
    for x,label,i in ds:
        db=x[0].numpy().astype(np.float64)*B.SCALE
        a.append(10*np.log10(np.mean(10**(db/10),axis=1)))
        b.append(np.r_[db.mean(),db.std(),np.percentile(db,[1,5,10,25,50,75,90,95,99])])
        y.append(label); ids.append(i)
    return {'M0A':np.stack(a),'M0B':np.stack(b)},np.array(y),np.array(ids),time.perf_counter()-start

def evaluate(model,name,ds,seed,features=None):
    start=time.perf_counter()
    if name.startswith('M0'):
        x,y,ids,_=features; pred=model.predict(x[name]); loss=None
    else:
        model.eval(); yy=[]; pp=[]; ii=[]; total=0
        with torch.no_grad():
            for x,y,i in loader(ds,seed):
                z=model(x); total+=torch.nn.functional.cross_entropy(z,y,reduction='sum').item()
                yy.extend(y.tolist()); pp.extend(z.argmax(1).tolist()); ii.extend(i.tolist())
        y,pred,ids=np.array(yy),np.array(pp),np.array(ii); loss=total/len(y)
    r=T.metrics(confusion_matrix(y,pred,labels=range(5)))
    r.update(loss=loss,n=len(y),inferencia_s=time.perf_counter()-start)
    return r,pd.DataFrame(dict(indice=ids,rotulo=y,predicao=pred))

def train_one(name,seed,tr,va,ft,fv,d):
    T.seed_all(seed); start=time.perf_counter(); r=dict(modelo=name,seed=seed)
    if name.startswith('M0'):
        model=RandomForestClassifier(n_estimators=200,random_state=seed,n_jobs=4)
        model.fit(ft[0][name],ft[1]); r.update(features=ft[0][name].shape[1],parametros=None)
        joblib.dump(model,d/'modelo.joblib')
    else:
        model=M.criar_modelo(name); r['parametros']=M.parametros(model)
        if name=='M4':
            ae=M.criar_autoencoder(model); opt=torch.optim.Adam(ae.parameters(),lr=.001); r['pretreino']=[]
            dl=loader(tr,seed,True)
            for e in range(1,16):
                v=T.epoch(ae,dl,opt,True); r['pretreino'].append(dict(epoch=e,**v)); print(name,seed,'AE',e,'loss',v['loss'],flush=True)
            del ae,opt,dl
        dl=loader(tr,seed,True); vl=loader(va,seed); opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=M.weight_decay(name))
        best=None; stale=0; r['history']=[]
        for e in range(1,31):
            a=T.epoch(model,dl,opt); b=T.epoch(model,vl); score=(b['balanced_accuracy'],-b['loss'])
            r['history'].append(dict(epoch=e,train=a,validation=b))
            if best is None or score>best:
                best=score; stale=0; r['best_epoch']=e; torch.save(model.state_dict(),d/'pesos.pt')
            else: stale+=1
            print(name,seed,'epoca',e,'treino',round(a['balanced_accuracy'],4),'val',round(b['balanced_accuracy'],4),'loss',round(b['loss'],6),flush=True)
            write(d/'progresso.json',r)
            if stale>=5: break
        model.load_state_dict(torch.load(d/'pesos.pt',map_location='cpu',weights_only=True))
    r['tempo_treino_s']=time.perf_counter()-start
    r['validacao'],p=evaluate(model,name,va,seed,fv); p.to_csv(d/'predicoes_validacao.csv',sep=';',index=False)
    r['sha256_modelo']=digest(d/('modelo.joblib' if name.startswith('M0') else 'pesos.pt'))
    write(d/'historico.json',r)
    return r

def run(protocolo):
    OUT=BASE_OUT/protocolo
    print("\nProtocolo:",protocolo,flush=True)
    if FASE not in ('treino','teste'): raise ValueError('FASE invalida')
    cat=B.Catalogo(); OUT.mkdir(parents=True,exist_ok=True)
    rows={s:cat.selecionar(protocolo,s) for s in ('treino','validacao','teste','teste_referencia')}
    assert [len(rows[s]) for s in rows]==[798 if protocolo=='E2_1' else 795,160,160,160]
    cond='superior' if protocolo=='E2_1' else 'inferior'
    for conjunto, tabela in rows.items():
        esperado=({'superior','inferior'}-{cond}) if conjunto=='teste' else {cond}
        assert set(tabela.condicao)==esperado
        if conjunto!='treino': assert sorted(tabela.classe.value_counts().tolist())==[32]*5
    for k in ('indice','chave','bloco'):
        sets=[set(rows[s][k]) for s in rows]
        assert all(not(a&b) for i,a in enumerate(sets) for b in sets[i+1:])
    config=dict(CONFIG,protocolo=protocolo,manifestos={s:hashlib.sha256(rows[s].to_csv(index=False).encode()).hexdigest() for s in rows},codigo={p.name:digest(p) for p in [Path(__file__),Path(B.__file__),Path(M.__file__),Path(T.__file__)]})
    cp=OUT/'configuracao.json'
    if cp.exists():
        if json.loads(cp.read_text())!=config: raise RuntimeError('Configuracao alterada; nao misturar execucoes')
    elif FASE=='treino': write(cp,config)
    else: raise RuntimeError('Treino inexistente')
    jobs=[(n,s,OUT/f'{n}_seed{s}') for s in SEEDS for n in MODELOS]
    if FASE=='treino':
        tr=B.Espectrogramas(rows['treino'],cat.x_path); va=B.Espectrogramas(rows['validacao'],cat.x_path)
        ft=extract(tr); fv=extract(va); reports=[]
        for n,s,d in jobs:
            d.mkdir(exist_ok=True); h=d/'historico.json'
            if h.exists():
                r=json.loads(h.read_text()); assert r['sha256_modelo']==digest(d/('modelo.joblib' if n.startswith('M0') else 'pesos.pt'))
                print('Ja concluido',n,s,flush=True)
            else: r=train_one(n,s,tr,va,ft,fv,d)
            reports.append({k:v for k,v in r.items() if k not in ('history','pretreino')})
            write(OUT/'resumo_treino.json',dict(protocolo=protocolo,status='OK' if len(reports)==len(jobs) else 'parcial',teste_lido=False,extracao_treino_s=ft[3],extracao_validacao_s=fv[3],execucoes=reports))
        print('Treino completo. NAO executar teste antes da revisao.',flush=True)
    else:
        reports=[]
        for n,s,d in jobs:
            r=json.loads((d/'historico.json').read_text()); assert r['sha256_modelo']==digest(d/('modelo.joblib' if n.startswith('M0') else 'pesos.pt'))
        for conjunto in ('teste','teste_referencia'):
            reports=[]
            te=B.Espectrogramas(rows[conjunto],cat.x_path); f=extract(te)
            for n,s,d in jobs:
                T.seed_all(s)
                if n.startswith('M0'): model=joblib.load(d/'modelo.joblib')
                else:
                    model=M.criar_modelo(n); model.load_state_dict(torch.load(d/'pesos.pt',map_location='cpu',weights_only=True))
                r,p=evaluate(model,n,te,s,f); p.to_csv(d/f'predicoes_{conjunto}.csv',sep=';',index=False); reports.append(dict(modelo=n,seed=s,**r))
            write(OUT/f'resumo_{conjunto}.json',dict(status='OK',protocolo=protocolo,conjunto=conjunto,extracao_teste_s=f[3],execucoes=reports))
            pd.DataFrame(reports).groupby('modelo')[['accuracy','balanced_accuracy','macro_f1','inferencia_s']].agg(['mean','std']).to_csv(OUT/f'comparacao_{conjunto}.csv',sep=';')
    print('Resultados:',OUT)

def main():
    for protocolo in PROTOCOLOS:
        run(protocolo)

if __name__=='__main__': main()
