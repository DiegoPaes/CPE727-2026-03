# Versao consolidada do projeto GENESYS
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from genesys_utils import *
import matplotlib.pyplot as plt

p=next(arquivos())[1] # substitua pelo arquivo desejado
m=ler(p); x=iq(p.with_suffix('.sigmf-data')); fs=m['global']['core:sample_rate']
print(json.dumps(m,indent=2)); print('Amostras:',len(x),'Duracao nominal:',len(x)/fs)
fig,ax=plt.subplots(2,2,figsize=(12,8)); t=np.arange(min(10000,len(x)))/fs*1e6
ax[0,0].plot(t,x[:len(t)].real,label='I'); ax[0,0].plot(t,x[:len(t)].imag,label='Q'); ax[0,0].legend()
ax[0,1].scatter(x[::100].real,x[::100].imag,s=1); ax[0,1].set_title('Plano complexo')
f,p=psd(x,fs); ax[1,0].plot(f,p); ax[1,0].set_title('PSD nominal')
fig.colorbar(spec(ax[1,1],x,fs),ax=ax[1,1]); plt.tight_layout(); plt.show()
