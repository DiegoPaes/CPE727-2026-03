"""06B: diagnostico descritivo A/B, somente leitura do lote 06A."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import firwin
ROOT=Path(__file__).resolve().parents[1]
IN=ROOT/'06_Resultados'/'06A_preparacao_lote_piloto'
OUT=ROOT/'06_Resultados'/'06B_validacao_preservacao_sinais'

def db(x): return 10*np.log10(np.maximum(x,1e-30))
def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else np.nan

def bw(p,f):
    total=p.sum()
    if total<=0: return np.nan
    c=np.cumsum(p)/total
    return float((np.interp(.995,c,f)-np.interp(.005,c,f))/1e6)

def evaluate(r,path):
    with np.load(path,allow_pickle=False) as z:
        f=z['f_Hz']; a=z['psd_A_dB']; b=z['psd_B_dB']; ref=float(z['piso_estimado_dB_Hz']); med=float(z['mediana_B_dB'])
    if a.shape!=b.shape or a.shape[0]!=len(f) or not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError(f'PSD invalida: {path}')
    fs=(f[1]-f[0])*len(f); cut=r.corte_MHz*1e6
    inner=abs(f)<cut-0.5e6; outer=(abs(f)>cut+0.5e6)&(abs(f)<fs/2-0.5e6)
    if not inner.any() or not outer.any(): raise ValueError('Mascara vazia')
    pa=10**(a.astype('float64')/10); pb=10**(b.astype('float64')/10)
    ma=pa.mean(axis=1); mb=pb.mean(axis=1); floor=10**(ref/10)
    h=firwin(257,cut,fs=fs,window=('kaiser',8.6))
    h2=abs(np.fft.fftshift(np.fft.fft(h,len(f))))**2
    # Aproximacao: resposta do FIR no centro de cada bin; ruido estacionario branco.
    # Mesma mascara para A/B; nao equivale a banda do emissor original.
    ea=np.maximum(ma-floor*h2,0); eb=np.maximum(mb-floor,0)
    mask=abs(f)<=cut+0.5e6
    wa=bw(ea[mask],f[mask]); wb=bw(eb[mask],f[mask])
    ta=db(pa[inner].mean(axis=0)); tb=db(pb[inner].mean(axis=0))
    delta=b[inner]-a[inner]
    return dict(id=r.id,classe=r.classe,pasta=r.pasta,arquivo=r.arquivo,
        corr_espectral=corr(db(ma[inner]),db(mb[inner])),corr_temporal=corr(ta,tb),
        erro_interno_abs_medio_dB=float(np.mean(abs(delta))),
        erro_interno_p95_dB=float(np.percentile(abs(delta),95)),
        banda99_A_MHz=wa,banda99_B_MHz=wb,delta_banda_MHz=wb-wa,
        contraste_A_dB=float(np.percentile(a[inner],99)-ref),
        contraste_B_dB=float(np.percentile(b[inner],99)-ref),
        delta_contraste_dB=float(np.percentile(b[inner],99)-np.percentile(a[inner],99)),
        degrau_A_dB=float(np.median(db(ma[inner]))-np.median(db(ma[outer]))),
        degrau_B_dB=float(np.median(db(mb[inner]))-np.median(db(mb[outer]))),
        erro_piso_B_dB=float(np.median(db(mb[outer]))-ref),
        dispersao_externa_B_dB=float(np.std(db(mb[outer]))),
        mediana_menos_piso_dB=med-ref)

def main():
    df=pd.read_csv(IN/'manifesto_piloto.csv',sep=';')
    if len(df)!=100 or df.id.duplicated().any() or df.arquivo.nunique()!=80 or len(df.classe.unique())!=5 or not (df.classe.value_counts()==20).all(): raise ValueError('Manifesto inesperado')
    if OUT.exists(): raise FileExistsError(f'Renomeie a pasta anterior antes de repetir: {OUT}')
    rows=[]
    for i,r in enumerate(df.itertuples(index=False),1):
        rows.append(evaluate(r,IN/str(r.arquivo_piloto).replace('\\','/')))
        print(f'{i}/100: {r.id}',flush=True)
    result=pd.DataFrame(rows); OUT.mkdir(parents=True)
    result.to_csv(OUT/'metricas_por_amostra.csv',sep=';',index=False,encoding='utf-8-sig')
    summary=result.groupby('classe').agg({c:['count','mean','std','min','max'] for c in result.select_dtypes('number').columns})
    summary.to_csv(OUT/'resumo_por_classe.csv',sep=';',encoding='utf-8-sig')
    for col in ['corr_espectral','corr_temporal','erro_interno_abs_medio_dB','delta_banda_MHz','delta_contraste_dB','erro_piso_B_dB','mediana_menos_piso_dB']:
        print('\n',col,'\n',result.groupby('classe')[col].agg(['count','mean','std','min','max']).to_string())
    for cols,name in [(['corr_espectral','corr_temporal'],'correlacoes'),(['delta_banda_MHz','delta_contraste_dB'],'variacoes'),(['degrau_A_dB','degrau_B_dB'],'degraus'),(['erro_piso_B_dB','mediana_menos_piso_dB'],'referencias')]:
        fig,axs=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
        for ax,col in zip(axs,cols):
            groups=list(result.groupby('classe')); ax.boxplot([g[col].dropna().values for _,g in groups],tick_labels=[k for k,_ in groups]); ax.set_title(col); ax.tick_params(axis='x',rotation=25); ax.grid(axis='y',alpha=.25)
        fig.savefig(OUT/f'{name}.png',dpi=150); plt.close(fig)
    print('\nResultados:',OUT,'\nNenhum arquivo de entrada alterado.')
if __name__=='__main__': main()
