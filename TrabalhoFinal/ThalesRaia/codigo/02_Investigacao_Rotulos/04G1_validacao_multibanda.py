"""GENESYS 04G.1: piloto multibanda, nao gera amostras de treinamento."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import firwin, fftconvolve, spectrogram, freqz

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import PASTA, FS, FC, PASTAS, SEMENTE

OUT = ROOT / '06_Resultados' / '04G1_validacao_multibanda'
N = 257
M = (N - 1) // 2


def candidatos(pasta):
    rows = []
    for p in sorted((PASTA / pasta).rglob('*.sigmf-meta')):
        a = json.loads(p.read_text(encoding='utf-8-sig'))['annotations'][0]
        tx = a['system_components:transmitter']
        l, r = tx['Tx_0'], tx['Tx_1']
        fl, fr = [float(t['signal:emitter']['frequency']) / 1e6 for t in (l, r)]
        bl, br = [float(t['signal:detail']['bandwidth']) / 1e6 for t in (l, r)]
        d = abs(fl-fr)
        if d > (bl+br)/2 and p.with_suffix('.sigmf-data').is_file():
            rows.append(dict(pasta=pasta, arquivo=str(p.relative_to(PASTA)), fl=fl, fr=fr, bl=bl, br=br, sinr=a['system_components:receiver']['SINR']))
    return pd.DataFrame(rows)


def extrair(x, f, corte):
    h = firwin(N, corte*1e6, window=('kaiser',8.6), fs=FS)
    n = np.arange(len(x), dtype=np.float64)
    y = x * np.exp(-2j*np.pi*(f*1e6-FC)*n/FS)
    return fftconvolve(y,h,mode='same')[M:-M].astype(np.complex64), h


def potencia(x):
    return 10*np.log10(np.mean(np.abs(x)**2)+1e-30)


def spec(ax,x,titulo):
    f,t,s = spectrogram(x,fs=FS,window='hann',nperseg=1024,noverlap=512,return_onesided=False,mode='psd')
    z=10*np.log10(np.fft.fftshift(s,axes=0)+1e-30)
    im=ax.imshow(z,origin='lower',aspect='auto',extent=[t[0]*1e3,t[-1]*1e3,-FS/2e6,FS/2e6],vmin=-175,vmax=-110,cmap='viridis',interpolation='nearest')
    ax.set(title=titulo,xlabel='Tempo (ms)',ylabel='Frequencia relativa (MHz)')
    return im


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]
    for pasta in PASTAS:
        df=candidatos(pasta)
        print(f'\n{pasta}: {len(df)} candidatos')
        if len(df)<3: raise ValueError(f'Candidatos insuficientes: {pasta}')
        for i,(_,r) in enumerate(df.sample(n=3,random_state=SEMENTE).iterrows(),1):
            d=abs(r.fl-r.fr)
            # Limites geometricos nominais, sem margem de transicao.
            minimo=max(r.bl,r.br)/2
            maximo=d-minimo
            # Piloto: mesmo filtro em 5M; nos demais, cortes distintos.
            cl,cr=(3.5,3.5) if pasta=='5M' else (r.bl/2+0.15,1.5)
            x=np.fromfile((PASTA/str(r.arquivo).replace('\\','/')).with_suffix('.sigmf-data'),dtype='<c8')
            if len(x)!=1228800 or not np.isfinite(x).all():
                raise ValueError(f'Captura invalida: {r.arquivo}')
            l,hl=extrair(x,r.fl,cl); radar,hr=extrair(x,r.fr,cr)
            x=x[M:-M]
            rec=r.to_dict()
            rec.update(separacao_MHz=d,guarda_MHz=d-(r.bl+r.br)/2,
                       corte_comum_min_MHz=minimo,corte_comum_max_MHz=maximo,
                       filtro_comum_nominal_viavel=bool(minimo<maximo),
                       corte_lte_MHz=cl,corte_radar_MHz=cr,
                       potencia_original_dB=potencia(x),potencia_lte_dB=potencia(l),potencia_radar_dB=potencia(radar))
            # Atenuacao teorica no centro do outro sinal (nao mede pureza).
            for nome,h in [('lte',hl),('radar',hr)]:
                _,H=freqz(h,worN=np.array([d*1e6]),fs=FS)
                rec[f'resposta_outro_centro_{nome}_dB']=20*np.log10(abs(H[0])+1e-15)
            rows.append(rec)
            print(f'{i}: {Path(r.arquivo).name} | guarda={rec["guarda_MHz"]:.2f} MHz | filtro comum nominal: {rec["filtro_comum_nominal_viavel"]} | cortes LTE/radar={cl}/{cr} MHz')
            fig,axs=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
            spec(axs[0],x,'Original'); spec(axs[1],radar,'Radar - piloto'); im=spec(axs[2],l,'LTE - piloto')
            fig.colorbar(im,ax=axs,label='PSD (dB/Hz, referencia digital)')
            fig.suptitle(f'GENESYS {pasta} - captura {i} - cortes radar/LTE {cr}/{cl} MHz')
            fig.savefig(OUT/f'{pasta}_captura_{i}.png',dpi=150)
            plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/'validacao_multibanda.csv',sep=';',index=False,encoding='utf-8-sig')
    print('\nResultados:',OUT)
    print('Piloto concluido. Nenhuma amostra de treinamento foi criada.')

if __name__=='__main__':
    main()
