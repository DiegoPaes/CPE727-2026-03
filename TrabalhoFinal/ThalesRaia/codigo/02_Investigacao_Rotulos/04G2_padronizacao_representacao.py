"""GENESYS 04G.2: piloto de recomposicao de ruido; nao cria dataset final."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import firwin, fftconvolve, welch, spectrogram

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import PASTA, FS, FC, SEMENTE
IN = ROOT / '06_Resultados' / '04G1_validacao_multibanda' / 'validacao_multibanda.csv'
OUT = ROOT / '06_Resultados' / '04G2_padronizacao_representacao'
N = 257
M = 128

def noise(rng, n, power):
    return ((rng.standard_normal(n)+1j*rng.standard_normal(n))*np.sqrt(power/2)).astype(np.complex64)

def floor_estimate(x, r):
    f,p = welch(x, fs=FS, nperseg=4096, return_onesided=False, detrend=False)
    mhz = (f+FC)/1e6
    mask = (abs(mhz-r.fl)>r.bl/2+0.5)&(abs(mhz-r.fr)>r.br/2+1)&(abs(f)<FS/2-0.5e6)&(abs(f)>0.1e6)
    if mask.sum()<20: raise ValueError('Regiao de ruido insuficiente')
    return float(np.median(p[mask])*FS)

def variants(x, center, cutoff, power, rng):
    h = firwin(N, cutoff*1e6, fs=FS, window=('kaiser',8.6))
    shifted = x*np.exp(-2j*np.pi*(center*1e6-FC)*np.arange(len(x))/FS)
    a = fftconvolve(shifted,h,mode='same')[M:-M].astype(np.complex64)
    # Complemento em potencia: |G|^2 = max(0,1-|H|^2).
    # FFT circular do ruido sintetico; nao aplicada ao sinal real.
    g = np.sqrt(np.maximum(0,1-np.abs(np.fft.fft(h,len(a)))**2))
    def complement():
        return np.fft.ifft(np.fft.fft(noise(rng,len(a),power))*g).astype(np.complex64)
    c1 = fftconvolve(noise(rng,len(x),power),h,mode='same')[M:-M].astype(np.complex64)
    return [a,a+complement(),c1,c1+complement()]

def metrics(x, cutoff):
    f,p = welch(x,fs=FS,nperseg=4096,return_onesided=False,detrend=False)
    outer = (abs(f)>cutoff*1e6+0.5e6)&(abs(f)<FS/2-0.5e6)
    inner = abs(f)<max(0.1,cutoff-0.5)*1e6
    db = lambda z: float(10*np.log10(max(float(z),1e-30)))
    return dict(potencia_dB=db(np.mean(abs(x)**2)), piso_externo_dB_Hz=db(np.median(p[outer])), mediana_interna_dB_Hz=db(np.median(p[inner])))

def plot(ax,x,title):
    f,t,p=spectrogram(x,fs=FS,nperseg=1024,noverlap=512,window='hann',return_onesided=False,mode='psd',detrend=False)
    z=10*np.log10(np.fft.fftshift(p,axes=0)+1e-30)
    im=ax.imshow(z,origin='lower',aspect='auto',extent=[t[0]*1e3,t[-1]*1e3,-FS/2e6,FS/2e6],vmin=-175,vmax=-110,cmap='viridis',interpolation='nearest')
    ax.set(title=title,xlabel='Tempo (ms)',ylabel='Frequencia relativa (MHz)')
    return im

def main():
    df=pd.read_csv(IN,sep=';')
    if len(df)!=12 or df.groupby('pasta').size().to_dict()!={'5M':3,'10M':3,'15M':3,'20M':3} or df.arquivo.duplicated().any():
        raise ValueError('Esperadas 12 capturas distintas, tres por pasta')
    OUT.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEMENTE)
    rows=[]
    for pasta,group in df.groupby('pasta',sort=False):
        for i,(_,r) in enumerate(group.iterrows(),1):
            path=(PASTA/str(r.arquivo).replace('\\','/')).with_suffix('.sigmf-data')
            x=np.fromfile(path,dtype='<c8')
            if len(x)!=1228800 or not np.isfinite(x).all(): raise ValueError(f'Captura invalida: {path}')
            power=floor_estimate(x,r)
            fig,axs=plt.subplots(2,4,figsize=(19,8),constrained_layout=True)
            for j,(label,center,cutoff) in enumerate([('Radar',r.fr,r.corte_radar_MHz),('LTE_'+pasta,r.fl,r.corte_lte_MHz)]):
                for k,(name,y) in enumerate(zip(['A','B','C1','C2'],variants(x,center,cutoff,power,rng))):
                    rec=dict(pasta=pasta,arquivo=r.arquivo,classe=label,representacao=name,corte_MHz=cutoff,piso_estimado_dB_Hz=10*np.log10(power/FS),**metrics(y,cutoff))
                    rows.append(rec)
                    im=plot(axs[j,k],y,f'{label} - {name}')
                    print(f'{pasta} {i} {label} {name}: piso externo={rec["piso_externo_dB_Hz"]:.2f} dB/Hz')
            fig.colorbar(im,ax=axs,label='PSD (dB/Hz, referencia digital)')
            fig.suptitle(f'GENESYS 04G.2 - {pasta} - captura {i}')
            fig.savefig(OUT/f'{pasta}_captura_{i}.png',dpi=150)
            plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/'padronizacao_representacao.csv',sep=';',index=False,encoding='utf-8-sig')
    print(f'\n{len(rows)} representacoes avaliadas. Resultados: {OUT}')
    print('Piloto concluido. Nenhuma amostra de treinamento criada.')

if __name__=='__main__':
    main()
