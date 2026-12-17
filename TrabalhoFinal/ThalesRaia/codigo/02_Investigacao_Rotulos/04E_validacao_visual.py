# Versao consolidada do projeto GENESYS
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from genesys_utils import *
import matplotlib.pyplot as plt

df=candidatos()
for pasta in PASTAS:
    fig,axs=plt.subplots(1,3,figsize=(16,5),sharey=True,layout='constrained')
    for i,(ax,(_,row)) in enumerate(zip(axs,df[df.pasta==pasta].sample(3,random_state=SEMENTE).iterrows()),1):
        im=spec(ax,iq(caminho_data(row)),FS,FC,cmap='viridis'); fig.colorbar(im,ax=ax,label='PSD (dB/Hz)')
        for k,c in [('lte','white'),('radar','red')]:
            f=row[f'freq_{k}_MHz']; bw=row[f'banda_{k}_MHz']; ax.axhline(f-bw/2,color=c,ls='--'); ax.axhline(f+bw/2,color=c,ls='--',label=k)
        ax.legend(); ax.set_title(f'{pasta} - Captura {i}'); print(row.arquivo)
    fig.suptitle(f'GENESYS - {pasta} - Sem sobreposicao nominal')
plt.show()
