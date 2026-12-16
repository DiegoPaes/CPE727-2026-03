# Versao consolidada do projeto GENESYS
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from genesys_utils import *
import matplotlib.pyplot as plt

df=candidatos(); row=df[(df.pasta=='5M') & (df.arquivo=='rx_data_record_2022_10_05-22_31_43_968.sigmf-meta')].iloc[0]
x=iq(caminho_data(row)); f,p=psd(x); f+=FC/1e6
l=row.freq_lte_MHz; r=row.freq_radar_MHz; bl=row.banda_lte_MHz; br=row.banda_radar_MHz
fig,ax=plt.subplots(figsize=(13,6)); ax.plot(f,p,color='black',lw=.8)
for nome,lo,hi,c in [('LTE',l-bl/2,l+bl/2,'blue'),('Radar',r-br/2,r+br/2,'red'),('Guarda',r+br/2,l-bl/2,'green')]:
    v=p[(f>=lo)&(f<hi)]; print(nome,lo,hi,'PSD media:',10*np.log10(np.mean(10**(v/10))),'PSD maxima:',v.max()); ax.axvspan(lo,hi,color=c,alpha=.15,label=nome)
print(row.arquivo,len(x),len(x)/FS*1000); ax.set(xlabel='Frequencia (MHz)',ylabel='PSD (dB/Hz)'); ax.legend(); plt.show()
