"""06E.5: diagnostico somente treino; nao modifica I/Q nem X.npy."""
from pathlib import Path
import sys, json, hashlib
from importlib import import_module
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'02_Investigacao_Rotulos')]
from config import PASTA, FS, FC
rep=import_module('04G2_padronizacao_representacao')
a=import_module('06A_preparacao_lote_piloto')
c=import_module('06C2_reducao_assimetrica')
BASE=ROOT/'06_Resultados'
IN=BASE/'06E3_geracao_dataset_definitivo'
OUT=BASE/'06E5_investigacao_anomalias'

def select(m,s):
    d=m[m.conjunto.eq('treino')].merge(s[['indice','media_dB','p99_dB']],on='indice',suffixes=('','_audit'),validate='one_to_one')
    assert len(d)==1600 and np.allclose(d.media_dB,d.media_dB_audit)
    d=d[d.classe.str.startswith('LTE_')].copy()
    target=d[d.indice.eq(1246)].iloc[0]
    assert target.classe=='LTE_20M'
    reasons={1246:['alvo']}
    def add(rows,reason):
        for idx in rows.indice: reasons.setdefault(int(idx),[]).append(reason)
    neighbors=d[(d.bloco==target.bloco)&(d.indice!=1246)].copy()
    neighbors['dist']=(pd.to_datetime(neighbors.horario)-pd.Timestamp(target.horario)).abs()
    add(neighbors.nsmallest(4,'dist'),'vizinho_temporal')
    for _,g in d.groupby(['classe','condicao']):
        add(g.nsmallest(2,'media_dB'),'media_baixa')
        add(g.nlargest(1,'media_dB'),'media_alta')
        add(g.loc[[(g.media_dB-g.media_dB.median()).abs().idxmin()]],'mediana')
    out=d[d.indice.isin(reasons)].copy()
    out['motivo']=out.indice.map(lambda i:';'.join(reasons[i]))
    return out.sort_values('indice')

def main():
    params=json.loads((IN/'parametros.json').read_text())
    assert FS==params['fs'] and FC==params['fc']
    for mod in [rep,a,c]:
        if hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()!=params['modules'][mod.__name__]:
            raise ValueError('Modulo alterado: '+mod.__name__)
    m=pd.read_csv(IN/'manifesto_gerado.csv',sep=';')
    s=pd.read_csv(BASE/'06E4_auditoria_final_dataset'/'estatisticas_treino.csv',sep=';')
    X=np.load(ROOT / params['arquivo_X'],mmap_mode='r',allow_pickle=False)
    assert list(X.shape)==params['shape'] and X.dtype==np.float32
    sel=select(m,s)
    OUT.mkdir(parents=True,exist_ok=False)
    sel.to_csv(OUT/'selecao.csv',sep=';',index=False,encoding='utf-8-sig')
    rows=[]
    for n,(_,r) in enumerate(sel.iterrows(),1):
        idx=int(r.indice); stored=X[idx]
        assert hashlib.sha256(stored.tobytes()).hexdigest()==r.sha256
        path=(PASTA/str(r.arquivo).replace('\\','/')).with_suffix('.sigmf-data')
        x=np.fromfile(path,dtype='<c8'); assert len(x)==1228800 and np.isfinite(x).all()
        power=rep.floor_estimate(x,r); assert np.isfinite(power) and power>0
        ref=float(10*np.log10(power/FS)); assert np.isclose(ref,r.piso_estimado_dB_Hz,atol=1e-5,rtol=0)
        aa,bb,c1,c2=rep.variants(x,r.centro_MHz,r.corte_MHz,power,np.random.default_rng(int(r.seed_amostra))); del c1,c2
        fo,to,so=a.spectrum(x); f,t,sa=a.spectrum(aa); _,_,sb=a.spectrum(bb)
        z,_,_=c.pool(10**((sb.astype('float64')-ref)/10),64,2398); z=c.db(z).astype('float32')
        delta=float(np.max(np.abs(z-stored)))
        rows.append(dict(indice=idx,classe=r.classe,condicao=r.condicao,bloco=r.bloco,motivo=r.motivo,media_dB=float(stored.mean()),p99_dB=float(np.percentile(stored,99)),max_dB=float(stored.max()),fracao_acima_35=float(np.mean(stored>35)),erro_max_reproducao_dB=delta,hash_reproduzido=hashlib.sha256(z.tobytes()).hexdigest()==r.sha256))
        hi=max(35,float(np.max(stored)),float(np.percentile(sb-ref,99.9)))
        fig,axs=plt.subplots(5,1,figsize=(13,12),constrained_layout=True)
        panels=[(so-ref,to,fo/1e6+(FC/1e6-r.centro_MHz),'Original (frequencia relativa ao LTE)',hi),(sa-ref,t,f/1e6,'A - extraido',hi),(sb-ref,t,f/1e6,'B - recomposto',hi),(stored,t,np.linspace(-FS/2e6,FS/2e6,64,endpoint=False)+FS/128e6,'A3 armazenado - escala ampliada',hi),(stored,t,np.linspace(-FS/2e6,FS/2e6,64,endpoint=False)+FS/128e6,'A3 armazenado - escala anterior',35)]
        for ax,(v,tt,ff,title,top) in zip(axs,panels):
            dt=(tt[1]-tt[0])*1e3; df=ff[1]-ff[0]
            im=ax.imshow(v,origin='lower',aspect='auto',interpolation='nearest',extent=[tt[0]*1e3-dt/2,tt[-1]*1e3+dt/2,ff[0]-df/2,ff[-1]+df/2],vmin=-10,vmax=top,cmap='viridis')
            ax.set(title=title,ylabel='MHz',xlabel='ms'); fig.colorbar(im,ax=ax,label='dB relativos ao piso')
        fig.suptitle(f'{idx} | {r.classe} | {r.condicao} | {r.motivo}')
        fig.savefig(OUT/f'{idx}_{r.classe}.png',dpi=110); plt.close(fig)
        print(f'{n}/{len(sel)} indice {idx}: erro maximo {delta:.6g} dB',flush=True)
    result=pd.DataFrame(rows); result.to_csv(OUT/'diagnostico.csv',sep=';',index=False,encoding='utf-8-sig')
    print(result.to_string(index=False)); print('Resultados:',OUT,'\nSomente treino; X e I/Q somente leitura.')
if __name__=='__main__': main()
