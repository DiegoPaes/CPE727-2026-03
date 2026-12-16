# Versao consolidada do projeto GENESYS
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from genesys_utils import *
import matplotlib.pyplot as plt

for fs in [184.32e6,FS]:
    fig,axs=plt.subplots(1,4,figsize=(16,5),layout='constrained')
    for pasta,ax in zip(PASTAS,axs):
        p=sorted((PASTA/pasta).rglob('*.sigmf-data'))[0]; im=spec(ax,iq(p),fs); ax.set_title(pasta); fig.colorbar(im,ax=ax)
    fig.suptitle(f'Taxa de amostragem adotada: {fs/1e6} MHz')
plt.show()
