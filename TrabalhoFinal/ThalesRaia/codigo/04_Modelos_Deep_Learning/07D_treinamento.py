"""Infraestrutura CPU. Executar diretamente: teste sintetico, sem acessar X.npy."""
import importlib, json, random, time, copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
M = importlib.import_module('07C_modelos')

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)

def metrics(cm):
    cm=np.asarray(cm,dtype=float); tp=cm.diagonal(); support=cm.sum(1); pred=cm.sum(0)
    recall=np.divide(tp,support,out=np.zeros(5),where=support>0)
    f1=np.divide(2*tp,support+pred,out=np.zeros(5),where=support+pred>0)
    return dict(accuracy=float(tp.sum()/cm.sum()),balanced_accuracy=float(recall.mean()),macro_f1=float(f1.mean()),confusion=cm.astype(int).tolist())

def epoch(model, loader, optimizer=None, reconstruction=False):
    train=optimizer is not None; model.train(train)
    total=0; count=0; cm=np.zeros((5,5),dtype=np.int64)
    start=time.perf_counter()
    with torch.set_grad_enabled(train):
        for x,y,idx in loader:
            if train: optimizer.zero_grad(set_to_none=True)
            out=model(x)
            loss=nn.functional.mse_loss(out,x) if reconstruction else nn.functional.cross_entropy(out,y)
            if not torch.isfinite(loss): raise RuntimeError('Perda nao finita')
            if train: loss.backward(); optimizer.step()
            total+=loss.item()*len(x); count+=len(x)
            if not reconstruction:
                cm+=torch.bincount(5*y+out.detach().argmax(1),minlength=25).reshape(5,5).numpy()
    if not count: raise ValueError('Loader vazio')
    result=dict(loss=total/count,seconds=time.perf_counter()-start,n=count)
    if not reconstruction: result.update(metrics(cm))
    return result

def fit(model, train, val, name, epochs=30, patience=5, lr=0.001):
    """Selecao por acuracia balanceada; desempate por menor loss de validacao."""
    opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=M.weight_decay(name))
    best=None; history=[]; stale=0
    for e in range(1,epochs+1):
        tr=epoch(model,train,opt); va=epoch(model,val)
        score=(va['balanced_accuracy'],-va['loss'])
        history.append(dict(epoch=e,train=tr,validation=va))
        if best is None or score>best[0]:
            best=(score,e,copy.deepcopy(model.state_dict())); stale=0
        else: stale+=1
        if stale>=patience: break
    model.load_state_dict(best[2]); model.eval()
    return dict(best_epoch=best[1],history=history)

def pretrain(model, loader, epochs=15, lr=0.001):
    """Orcamento fixo, somente treino sem rotulos; encoder compartilhado."""
    ae=M.criar_autoencoder(model)
    opt=torch.optim.Adam(ae.parameters(),lr=lr)
    return [dict(epoch=e,**epoch(ae,loader,opt,True)) for e in range(1,epochs+1)]

def save_run(model, report, directory):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=False)
    torch.save(model.state_dict(),directory/'pesos.pt')
    (directory/'historico.json').write_text(json.dumps(report,indent=2),encoding='utf-8')

def main():
    seed_all(42)
    x=torch.randn(10,1,64,2398)*.15; y=torch.arange(10)%5
    ds=TensorDataset(x,y,torch.arange(10))
    def loader(): return DataLoader(ds,batch_size=5,shuffle=True,generator=torch.Generator().manual_seed(42))
    # Dados sinteticos distintos para validacao, sem acesso a dados reais.
    val=DataLoader(TensorDataset(torch.randn_like(x)*.15,y,torch.arange(10,20)),batch_size=5)
    report=dict(status='OK',dados='sinteticos',modelos={})
    for name in ('M1','M2','M3','M4'):
        seed_all(42); model=M.criar_modelo(name); r={}
        if name=='M4': r['pretreino']=pretrain(model,loader(),epochs=1)
        r.update(fit(model,loader(),val,name,epochs=2,patience=1))
        report['modelos'][name]=r
        print(name,'OK; melhor epoca:',r['best_epoch'])
    out=Path(__file__).resolve().parents[1]/'06_Resultados'/'07D_treinamento'
    out.mkdir(parents=True,exist_ok=True)
    (out/'validacao.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Status: OK; somente dados sinteticos. Resultados:',out)

if __name__=='__main__': main()
