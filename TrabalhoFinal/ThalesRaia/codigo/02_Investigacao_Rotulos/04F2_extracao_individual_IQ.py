# Versao consolidada do projeto GENESYS
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from genesys_utils import *
import matplotlib.pyplot as plt

from scipy.signal import firwin,fftconvolve,freqz
p=PASTA/'5M'/'rx_data_record_2022_10_05-22_31_43_968.sigmf-data'
x=iq(p); n=np.arange(len(x),dtype=np.float64); h=firwin(257,3.5e6,window=('kaiser',8.6),fs=FS); m=128
sinais=[('Original',x[m:-m])]
for nome,f in [('Radar',3595e6),('LTE',3605e6)]:
    y=fftconvolve(x*np.exp(-2j*np.pi*(f-FC)*n/FS),h,mode='same').astype(np.complex64)[m:-m]; sinais.append((nome,y))
fig,axs=plt.subplots(3,1,figsize=(12,10),sharex=True,sharey=True,layout='constrained')
for ax,(nome,y) in zip(axs,sinais):
    print(nome,len(y),'Potencia media:',10*np.log10(np.mean(abs(y)**2)+1e-30),'Amplitude maxima:',abs(y).max()); f,p=psd(y); ax.plot(f,p,lw=.8); ax.set(title=nome,ylabel='PSD (dB/Hz)'); ax.grid(alpha=.3)
axs[-1].set_xlabel('Frequencia relativa (MHz)')
fig,axs=plt.subplots(1,3,figsize=(17,5),sharey=True,layout='constrained')
for ax,(nome,y) in zip(axs,sinais):
    im=spec(ax,y,cmap='viridis',vmin=-175,vmax=-125); ax.set_title(nome)
fig.colorbar(im,ax=axs,label='PSD (dB/Hz)')
f,H=freqz(h,worN=8192,whole=True,fs=FS); plt.figure(figsize=(11,4)); plt.plot(np.fft.fftshift(np.fft.fftfreq(8192,1/FS))/1e6,20*np.log10(abs(np.fft.fftshift(H))+1e-12)); plt.ylim(-140,5); plt.xlabel('Frequencia (MHz)'); plt.ylabel('Magnitude (dB)'); plt.title('Resposta FIR'); plt.grid(); plt.show()
