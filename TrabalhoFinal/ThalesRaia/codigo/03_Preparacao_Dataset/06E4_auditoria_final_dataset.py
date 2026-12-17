"""06E.4: auditoria somente leitura do dataset; diagnosticos apenas de treino."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(ok,msg):
    if not ok: raise ValueError(msg)
def main(root=ROOT):
    base=root/'06_Resultados'; p2=base/'06E2_particionamento_dataset'; p3=base/'06E3_geracao_dataset_definitivo'; out=base/'06E4_auditoria_final_dataset'
    params=json.loads((p3/'parametros.json').read_text()); xp=root / params['arquivo_X']
    m=pd.read_csv(p2/'manifesto_dataset.csv',sep=';'); d=pd.read_csv(p3/'manifesto_gerado.csv',sep=';'); p=pd.read_csv(p2/'manifesto_protocolos.csv',sep=';'); ea=pd.read_csv(p2/'eficiencia_amostral.csv',sep=';')
    check(sha(p2/'manifesto_dataset.csv')==params['manifesto_sha256'],'Hash manifesto divergente')
    check(d[m.columns].equals(m),'Manifestos divergentes')
    check(len(d)==2240 and d.id.is_unique and np.array_equal(d.indice,np.arange(2240)),'Indices invalidos')
    check(d.chave.nunique()==1792 and d.bloco.nunique()==48,'Capturas/blocos invalidos')
    check(d.groupby('chave').conjunto.nunique().max()==1 and d.groupby('bloco').conjunto.nunique().max()==1,'Vazamento')
    check(d.loc[d.conjunto!='treino','avaliacao_elegivel'].all() and not d.loc[d.conjunto!='treino','usada'].any(),'Avaliacao inelegivel')
    classes={'Radar','LTE_5M','LTE_10M','LTE_15M','LTE_20M'}
    check(set(d.classe)==classes,'Classes invalidas')
    for split,n in [('treino',320),('validacao',64),('teste',64)]:
        g=d[d.conjunto==split]; check(set(g.classe)==classes and g.groupby('classe').size().eq(n).all(),'Balanceamento invalido')
    for name,source in [('E1',None),('E2_1','superior'),('E2_2','inferior')]:
        expected=m.copy()
        if source:
            expected=expected[(expected.conjunto=='teste') | (expected.condicao==source)].copy()
            expected.loc[(expected.conjunto=='teste') & (expected.condicao==source),'conjunto']='teste_referencia'
        actual=p[p.protocolo==name]
        check(actual[m.columns].sort_values('indice').reset_index(drop=True).equals(expected.sort_values('indice').reset_index(drop=True)),f'Protocolo divergente {name}')
    check(set(p.protocolo)=={'E1','E2_1','E2_2'},'Protocolos extras')
    check(not ea.duplicated().any() and set(ea.amostras_por_classe)=={8,16,40,80,160,320},'Subconjuntos invalidos')
    prev=set()
    for n,g in ea.groupby('amostras_por_classe'):
        ids=set(g.indice); h=d[d.indice.isin(ids)]; check(prev<=ids and len(h)==len(g) and h.conjunto.eq('treino').all() and set(h.classe)==classes and h.groupby('classe').size().eq(n).all(),'E3 invalido'); prev=ids
    X=np.load(xp,mmap_mode='r',allow_pickle=False)
    check(X.shape==(2240,64,2398) and list(X.shape)==params['shape'] and X.dtype==np.float32 and params['dtype']=='float32','Formato invalido')
    hashes=set(); rows=[]
    for r in d.itertuples(index=False):
        z=X[r.indice]; check(np.isfinite(z).all(),f'NaN/Inf {r.indice}')
        digest=hashlib.sha256(z.tobytes()).hexdigest(); check(digest==r.sha256,f'Hash divergente {r.indice}'); check(digest not in hashes,f'Duplicata {r.indice}'); hashes.add(digest)
        stats=[float(z.min()),float(z.max()),float(z.mean())]; check(np.allclose(stats,[r.min_dB,r.max_dB,r.media_dB],rtol=1e-6,atol=1e-5),f'Estatisticas divergentes {r.indice}')
        if r.conjunto=='treino':
            rows.append(dict(indice=r.indice,classe=r.classe,pasta=r.pasta,condicao=r.condicao,min_dB=stats[0],max_dB=stats[1],media_dB=stats[2],std_dB=float(z.std()),p01_dB=float(np.percentile(z,1)),p99_dB=float(np.percentile(z,99))))
        if (r.indice+1)%100==0: print(f'Auditadas {r.indice+1}/2240',flush=True)
    out.mkdir(parents=True,exist_ok=False)
    t=pd.DataFrame(rows); t.to_csv(out/'estatisticas_treino.csv',sep=';',index=False)
    t.groupby('classe')[['media_dB','std_dB','p01_dB','p99_dB']].agg(['mean','std','min','max']).to_csv(out/'resumo_treino.csv',sep=';')
    rng=np.random.default_rng(42); selected=[]
    for (label,folder,cond),g in d[d.conjunto=='treino'].groupby(['classe','pasta','condicao']):
        r=g.iloc[rng.integers(len(g))]; selected.append(r)
    pd.DataFrame(selected)[['indice','id','classe','pasta','condicao']].to_csv(out/'exemplos_treino.csv',sep=';',index=False)
    for label in sorted(classes):
        group=[r for r in selected if r.classe==label]; fig,axs=plt.subplots(len(group),1,figsize=(10,2.5*len(group)),squeeze=False,constrained_layout=True)
        for ax,r in zip(axs[:,0],group):
            im=ax.imshow(X[int(r.indice)],origin='lower',aspect='auto',extent=[0,40,-15.36,15.36],vmin=-10,vmax=35,interpolation='nearest'); ax.set(title=f'{label} | {r.pasta} | {r.condicao} | indice {r.indice}',xlabel='Tempo aproximado (ms)',ylabel='MHz relativos')
        fig.colorbar(im,ax=axs[:,0],label='dB relativos ao piso'); fig.savefig(out/f'{label}.png',dpi=120); plt.close(fig)
    report=dict(status='OK',amostras=len(d),hashes_unicos=len(hashes),capturas=d.chave.nunique(),blocos=d.bloco.nunique(),shape=list(X.shape),dtype=str(X.dtype),arquivo_X=str(xp),bytes=xp.stat().st_size,protocolos='OK',eficiencia_amostral='OK',diagnosticos='somente treino')
    (out/'auditoria.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); print('Resultados:',out,'\nDataset aberto somente para leitura.')
if __name__=='__main__': main()
