"""06C.2: comparacao assimetrica descritiva de pooling, sem treinamento ou alteracao das entradas."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
IN=ROOT/'06_Resultados'/'06A_preparacao_lote_piloto'
OUT=ROOT/'06_Resultados'/'06C2_reducao_assimetrica'
SIZES=[(256,2398),(128,2398),(64,2398),(128,1200),(64,1200),(32,2398)]

def pool(x,nf,nt,maximum=False):
    # Particoes contiguas, sem padding, sem descarte; tamanhos diferem no maximo em 1.
    f=np.arange(nf+1)*x.shape[0]//nf
    t=np.arange(nt+1)*x.shape[1]//nt
    op=np.maximum if maximum else np.add
    y=op.reduceat(op.reduceat(x,f[:-1],axis=0),t[:-1],axis=1)
    if not maximum: y=y/np.diff(f)[:,None]/np.diff(t)[None,:]
    return y,f,t

def db(x): return 10*np.log10(np.maximum(x,1e-30))
def corr(a,b):
    return np.corrcoef(a,b)[0,1] if np.std(a)>0 and np.std(b)>0 else np.nan

def metrics(x,y,f,t):
    # Reconstrucao constante por bloco somente para diagnostico.
    z=np.repeat(np.repeat(y,np.diff(f),axis=0),np.diff(t),axis=1)
    return dict(corr_espectral=corr(db(x.mean(1)),db(z.mean(1))),
                corr_temporal=corr(db(x.mean(0)),db(z.mean(0))),
                erro_medio_dB=np.mean(abs(db(x)-db(z))),
                delta_potencia_dB=db(z.mean())-db(x.mean()),
                delta_p99_dB=np.percentile(db(z),99)-np.percentile(db(x),99),
                delta_pico_dB=db(z.max())-db(x.max()))

def main():
    df=pd.read_csv(IN/'manifesto_piloto.csv',sep=';')
    if len(df)!=100 or df.id.duplicated().any() or df.arquivo.nunique()!=80 or len(df.classe.unique())!=5 or not (df.classe.value_counts()==20).all(): raise ValueError('Manifesto inesperado')
    if OUT.exists(): raise FileExistsError(f'Renomeie a pasta anterior: {OUT}')
    OUT.mkdir(parents=True)
    rows=[]; shown=set()
    for i,r in enumerate(df.itertuples(index=False),1):
        with np.load(IN/str(r.arquivo_piloto).replace('\\','/'),allow_pickle=False) as z:
            b=z['psd_B_dB'].astype('float64'); ref=float(z['piso_estimado_dB_Hz']); med=float(z['mediana_B_dB'])
        if b.shape!=(1024,2398) or not np.isfinite(b).all(): raise ValueError(f'PSD inesperada: {r.id} {b.shape}')
        x=10**((b-ref)/10)
        plot=r.classe not in shown
        if plot:
            fig,axs=plt.subplots(6,2,figsize=(12,15),constrained_layout=True)
            lo,hi=np.percentile(b-ref,[5,99.9])
        for j,(nf,nt) in enumerate(SIZES):
            for k,method in enumerate(['media','maximo']):
                y,f,t=pool(x,nf,nt,method=='maximo')
                rows.append(dict(id=r.id,classe=r.classe,pasta=r.pasta,arquivo=r.arquivo,resolucao=f'A{j+1}',metodo=method,nf=nf,nt=nt,**metrics(x,y,f,t)))
                if plot:
                    ax=axs[j,k]; im=ax.pcolormesh(t*40/x.shape[1],f*30.72/x.shape[0]-15.36,db(y),shading='flat',vmin=lo,vmax=hi); ax.set_title(f'{nf} x {nt} - {method}'); ax.set_xlabel('Tempo aproximado (ms)'); ax.set_ylabel('MHz relativos')
        if plot:
            fig.colorbar(im,ax=axs,label='dB relativos ao piso estimado'); fig.savefig(OUT/f'{r.classe}.png',dpi=130); plt.close(fig); shown.add(r.classe)
        print(f'{i}/100: {r.id}',flush=True)
    result=pd.DataFrame(rows); result.to_csv(OUT/'metricas_por_amostra.csv',sep=';',index=False,encoding='utf-8-sig')
    cols=['corr_espectral','corr_temporal','erro_medio_dB','delta_potencia_dB','delta_p99_dB','delta_pico_dB']
    summary=result.groupby(['classe','resolucao','metodo'])[cols].agg(['mean','std','min','max'])
    summary.to_csv(OUT/'resumo_por_classe.csv',sep=';',encoding='utf-8-sig')
    print(result.groupby(['classe','resolucao','metodo'])[cols].mean().to_string())
    # Comparacao direta com R2, se os resultados anteriores estiverem disponiveis.
    previous=ROOT/'06_Resultados'/'06C_reducao_dimensional'/'metricas_por_amostra.csv'
    if previous.is_file():
        old=pd.read_csv(previous,sep=';')
        subset=old[old.resolucao.eq('R2')]
        if len(subset)==200 and set(subset.id)==set(result.id):
            comparison=pd.concat([subset,result[result.resolucao.isin(['A3','A4'])]],ignore_index=True)
            comparison.groupby(['classe','resolucao','metodo'])[cols].agg(['mean','std','min','max']).to_csv(OUT/'comparacao_R2_A3_A4.csv',sep=';',encoding='utf-8-sig')
        else: print('Comparacao R2 omitida: IDs ou quantidade divergentes.')
    else: print('Comparacao R2 omitida: CSV anterior indisponivel.')
    print('Resultados:',OUT,'\nNenhum arquivo de entrada alterado.')
if __name__=='__main__': main()
