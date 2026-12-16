"""06A: lote piloto GENESYS. Somente leitura das capturas originais."""
from pathlib import Path
import sys
from importlib import import_module
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import spectrogram

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / '02_Investigacao_Rotulos'))
from config import PASTA, FS, FC, PASTAS, SEMENTE
pilot = import_module('04G1_validacao_multibanda')
rep = import_module('04G2_padronizacao_representacao')
OUT = ROOT / '06_Resultados' / '06A_preparacao_lote_piloto'

def key(s):
    return str(s).replace('\\', '/').casefold()

def spectrum(x):
    f,t,p = spectrogram(x, fs=FS, window='hann', nperseg=1024,
                        noverlap=512, return_onesided=False, mode='psd', detrend=False)
    return np.fft.fftshift(f), t, (10*np.log10(np.fft.fftshift(p,axes=0)+1e-30)).astype('float32')

def main():
    # Reconstroi exatamente a selecao de 04G1 e 04G3 e confere CSVs quando presentes.
    excluded=set()
    for folder,name in [('04G1_validacao_multibanda','validacao_multibanda.csv'),
                        ('04G3_validacao_artefatos','caracteristicas.csv')]:
        path=ROOT/'06_Resultados'/folder/name
        if not path.is_file():
            raise FileNotFoundError(f'Necessario para excluir capturas anteriores: {path}')
        excluded.update(pd.read_csv(path,sep=';').arquivo.map(key))
    rng=np.random.default_rng(SEMENTE)
    selection=[]
    for pasta in PASTAS:
        df=pilot.candidatos(pasta)
        df=df[~df.arquivo.map(key).isin(excluded)]
        if len(df)<20: raise ValueError(f'{pasta}: candidatos insuficientes')
        df=df.sample(n=20,random_state=SEMENTE)
        for i,(_,r) in enumerate(df.iterrows()):
            selection.append((r,i<5,i))
    if len({key(r.arquivo) for r,_,_ in selection})!=80:
        raise ValueError('Capturas duplicadas')
    if OUT.exists(): raise FileExistsError(f'Pasta ja existe: {OUT}. Renomeie-a antes de repetir.')
    OUT.mkdir(parents=True)
    (OUT/'amostras').mkdir(); (OUT/'figuras').mkdir()
    pd.DataFrame([dict(**r.to_dict(), incluir_radar=radar, indice=i) for r,radar,i in selection]).to_csv(OUT/'capturas_piloto.csv',sep=';',index=False,encoding='utf-8-sig')
    rows=[]
    for r,radar,i in selection:
        pasta=r.pasta
        path=(PASTA/str(r.arquivo).replace('\\','/')).with_suffix('.sigmf-data')
        x=np.fromfile(path,dtype='<c8')
        if len(x)!=1228800 or not np.isfinite(x).all(): raise ValueError(f'Captura invalida: {path}')
        power=rep.floor_estimate(x,r)
        if not np.isfinite(power) or power<=0: raise ValueError('Piso invalido')
        ref=float(10*np.log10(power/FS))
        cl,cr=(3.5,3.5) if pasta=='5M' else (r.bl/2+0.15,1.5)
        targets=[('LTE_'+pasta,r.fl,cl)]
        if radar: targets.append(('Radar',r.fr,cr))
        for label,center,cut in targets:
            # Reutiliza a implementacao original de 04G2 (inclusive controles, descartados aqui).
            a,b,c1,c2=rep.variants(x,center,cut,power,rng)
            del c1,c2
            f,t,sa=spectrum(a); _,_,sb=spectrum(b)
            med=float(np.median(sb))
            sid=f'{pasta}_{i+1:02d}_{label}'
            dest=OUT/'amostras'/f'{sid}.npz'
            # Guarda A/B em IQ e PSD; normalizacoes sao derivaveis dos escalares.
            np.savez(dest, iq_A=a,iq_B=b,psd_A_dB=sa,psd_B_dB=sb,
                     f_Hz=f,t_s=t,mediana_B_dB=med,piso_estimado_dB_Hz=ref)
            ma=rep.metrics(a,cut); mb=rep.metrics(b,cut)
            rows.append(dict(**r.to_dict(),id=sid,classe=label,centro_MHz=center,corte_MHz=cut,
                             arquivo_piloto=str(dest.relative_to(OUT)),mediana_B_dB=med,
                             piso_estimado_dB_Hz=ref,diferenca_mediana_piso_dB=med-ref,
                             **{'A_'+k:v for k,v in ma.items()},**{'B_'+k:v for k,v in mb.items()}))
            # Dois exemplos por pasta de cada classe disponivel; mesma escala relativa nos paineis.
            if i<2:
                fig,axs=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
                for ax,z,title in zip(axs,[sa-ref,sb-ref,sb-med],['A - piso estimado','B - piso estimado','B - mediana']):
                    im=ax.imshow(z,origin='lower',aspect='auto',extent=[t[0]*1e3,t[-1]*1e3,f[0]/1e6,f[-1]/1e6],vmin=-25,vmax=45,cmap='viridis',interpolation='nearest')
                    ax.set(title=title,xlabel='Tempo (ms)',ylabel='Frequencia relativa (MHz)')
                fig.colorbar(im,ax=axs,label='PSD relativa (dB)'); fig.suptitle(sid)
                fig.savefig(OUT/'figuras'/f'{sid}.png',dpi=130); plt.close(fig)
            del a,b,sa,sb
        print(f'{pasta}: {i+1}/20',flush=True)
    result=pd.DataFrame(rows)
    counts=result.classe.value_counts()
    assert len(result)==100 and len(counts)==5 and (counts==20).all()
    result.to_csv(OUT/'manifesto_piloto.csv',sep=';',index=False,encoding='utf-8-sig')
    summary=result.groupby('classe').diferenca_mediana_piso_dB.agg(['count','mean','std','min','max'])
    summary.to_csv(OUT/'resumo_normalizacao.csv',sep=';',encoding='utf-8-sig')
    print('\nAmostras por classe:\n',counts.to_string())
    print('\nMediana do espectrograma menos piso estimado (dB):\n',summary.to_string())
    print('\nResultados:',OUT,'\nNenhum arquivo original alterado. Lote piloto, nao destinado ao teste definitivo.')

if __name__=='__main__': main()
