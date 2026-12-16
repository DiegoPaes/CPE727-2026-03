from config import *
import json
import numpy as np
import pandas as pd
from scipy.signal import welch, spectrogram

def arquivos():
    for pasta in PASTAS:
        for p in sorted((PASTA/pasta).rglob('*.sigmf-meta')):
            yield pasta,p

def ler(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def iq(p):
    return np.fromfile(p,dtype='<c8')

def registros():
    for pasta,p in arquivos():
        d=ler(p); g=d['global']; a=d['annotations'][0]; c=d['captures'][0]
        tx=a['system_components:transmitter']; l=tx['Tx_0']; r=tx['Tx_1']
        yield dict(pasta=pasta, arquivo=p.name, caminho=str(p.relative_to(PASTA)),
          freq_lte_MHz=float(l['signal:emitter']['frequency'])/1e6,
          freq_radar_MHz=float(r['signal:emitter']['frequency'])/1e6,
          banda_lte_MHz=float(l['signal:detail']['bandwidth'])/1e6,
          banda_radar_MHz=float(r['signal:detail']['bandwidth'])/1e6,
          sinr_db=float(a['system_components:receiver']['SINR']),
          ganho_lte=float(l['signal:emitter']['gain_tx']), ganho_radar=float(r['signal:emitter']['gain_tx']),
          atenuacao=a['system_components:channel']['attenuation'],
          taxa_amostragem_hz=g['core:sample_rate'], numero_amostras=a['core:sample_count'],
          datetime=c['core:datetime'], rotulo=a['core:label'])

def salvar(df,nome):
    SAIDA.mkdir(parents=True,exist_ok=True)
    df.to_csv(SAIDA/nome,sep=';',index=False,encoding='utf-8-sig')

def psd(x,fs=FS):
    f,p=welch(x,fs=fs,nperseg=4096,noverlap=2048,return_onesided=False)
    return np.fft.fftshift(f)/1e6,10*np.log10(np.fft.fftshift(p)+1e-30)

def spec(ax,x,fs=FS,fc=0,**kwargs):
    f,t,p=spectrogram(x,fs=fs,window='hann',nperseg=1024,noverlap=768,return_onesided=False,mode='psd')
    im=ax.pcolormesh(t*1e3,(np.fft.fftshift(f)+fc)/1e6,10*np.log10(np.fft.fftshift(p,axes=0)+1e-30),shading='auto',**kwargs)
    ax.set(xlabel='Tempo (ms)',ylabel='Frequencia (MHz)')
    return im

def candidatos():
    return pd.read_csv(SAIDA/'genesys_sobreposicao_espectral.csv',sep=';').query('cenario == "Sem sobreposicao"')

def caminho_data(row):
    return (PASTA/str(row['caminho']).replace('\\','/')).with_suffix('.sigmf-data')
