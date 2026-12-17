# Versao consolidada do projeto GENESYS
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from genesys_utils import *
import matplotlib.pyplot as plt

df=pd.DataFrame(registros()); l=df.freq_lte_MHz; r=df.freq_radar_MHz; bl=df.banda_lte_MHz; br=df.banda_radar_MHz
s=np.maximum(0,np.minimum(l+bl/2,r+br/2)-np.maximum(l-bl/2,r-br/2))
df['sobreposicao_MHz']=s; df['sobreposicao_radar_pct']=100*s/br
df['cenario']=np.select([s==0,np.isclose(s,br)],['Sem sobreposicao','Radar totalmente sobreposto'],default='Sobreposicao parcial')
print(df.cenario.value_counts()); print(pd.crosstab(df.pasta,df.cenario)); print(df.groupby(['pasta','freq_lte_MHz','banda_lte_MHz','freq_radar_MHz','sobreposicao_MHz','sobreposicao_radar_pct','cenario']).size()); salvar(df,'genesys_sobreposicao_espectral.csv')
