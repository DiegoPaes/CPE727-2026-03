"""Triagem exploratoria LTE, somente treino; nenhum rotulo alterado."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]

def indicadores(z):
    if not np.isfinite(z).all(): raise ValueError('NaN/Inf')
    # Perfil temporal de potencia relativa, em escala linear antes da media.
    p=10*np.log10(np.mean(10**(z.astype(np.float64)/10),axis=0))
    q=np.percentile(p,[10,90]); a=p-p.mean()
    # 10 ms / (512/30.72 MHz) = 600 passos.
    u,v=a[:-600],a[600:]; den=np.linalg.norm(u)*np.linalg.norm(v)
    corr=float(np.dot(u,v)/den) if den>0 else np.nan
    return dict(media_dB=float(z.mean()),p99_dB=float(np.percentile(z,99)),contraste_dB=float(q[1]-q[0]),corr_10ms=corr,fracao_acima_6=float((z>6).mean()))

def main(root=ROOT):
    base=root/'06_Resultados'; p3=base/'06E3_geracao_dataset_definitivo'; out=base/'06E6_triagem_rotulos'
    params=json.loads((p3/'parametros.json').read_text()); xp=root / params['arquivo_X']
    m=pd.read_csv(p3/'manifesto_gerado.csv',sep=';'); X=np.load(xp,mmap_mode='r',allow_pickle=False)
    assert X.shape==(2240,64,2398) and X.dtype==np.float32
    assert len(m)==2240 and m.indice.is_unique and set(m.indice)==set(range(2240))
    t=m[(m.conjunto=='treino') & m.classe.str.startswith('LTE_')].copy()
    assert len(t)==1280 and t.groupby(['classe','condicao']).size().eq(160).all()
    rows=[]
    for i,r in enumerate(t.itertuples(index=False),1):
        z=X[int(r.indice)]
        if hashlib.sha256(z.tobytes()).hexdigest()!=r.sha256: raise ValueError(f'Hash divergente {r.indice}')
        rows.append(dict(indice=r.indice,id=r.id,classe=r.classe,condicao=r.condicao,bloco=r.bloco,arquivo=r.arquivo,**indicadores(z)))
        if i%100==0: print(f'{i}/1280',flush=True)
    d=pd.DataFrame(rows)
    d['p99_baixo']=d.p99_dB<6
    # Limiares exploratorios, nao validados; triagem complementar.
    d['contraste_baixo']=d.contraste_dB<3
    d['periodicidade_baixa']=d.corr_10ms.fillna(-1)<0.3
    d['revisar']=d.p99_baixo | (d.contraste_baixo & d.periodicidade_baixa)
    d['decisao']='nao_revisado'
    s=d.groupby(['classe','condicao']).agg(total=('indice','size'),p99_baixo=('p99_baixo','sum'),revisar=('revisar','sum')).reset_index()
    s['percentual_revisar']=100*s.revisar/s.total
    out.mkdir(parents=True,exist_ok=False)
    d.to_csv(out/'triagem.csv',sep=';',index=False); s.to_csv(out/'resumo.csv',sep=';',index=False)
    q=d[d.revisar].copy(); q.to_csv(out/'revisao_manual.csv',sep=';',index=False)
    # Paginas de ate 8 exemplos; escala baixa para revelar estruturas fracas.
    for start in range(0,len(q),8):
        g=q.iloc[start:start+8]; fig,axs=plt.subplots(len(g),2,figsize=(12,2.3*len(g)),squeeze=False,constrained_layout=True)
        for axes,r in zip(axs,g.itertuples(index=False)):
            for ax,lim in zip(axes,[10,45]):
                im=ax.imshow(X[int(r.indice)],origin='lower',aspect='auto',extent=[0,40,-15.36,15.36],vmin=-10,vmax=lim,interpolation='nearest'); ax.set_title(f'{r.indice} | {r.classe} | {r.condicao} | P99={r.p99_dB:.2f}'); ax.set(xlabel='ms',ylabel='MHz relativos'); fig.colorbar(im,ax=ax,label='dB')
        fig.savefig(out/f'revisao_{start//8+1:03d}.png',dpi=110); plt.close(fig)
    print(s.to_string(index=False)); print(f'Sinalizadas: {len(q)}/1280; P99 baixo: {d.p99_baixo.sum()}'); print('Resultados:',out,'\nNenhuma exclusao; X somente leitura.')
if __name__=='__main__': main()
