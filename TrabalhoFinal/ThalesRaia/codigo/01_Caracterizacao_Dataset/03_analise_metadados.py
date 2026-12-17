# Versao consolidada do projeto GENESYS
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from genesys_utils import *
import matplotlib.pyplot as plt

df=pd.DataFrame(registros()); salvar(df,'genesys_analise_cruzada.csv'); salvar(df,'genesys_registros_completo.csv')
rows=[]
for pasta,p in arquivos():
    for tx,v in ler(p)['annotations'][0]['system_components:transmitter'].items():
        rows.append(dict(pasta=pasta,arquivo=p.name,tx=tx,**{'emitter_'+k:z for k,z in v['signal:emitter'].items()},**{'detail_'+k:z for k,z in v['signal:detail'].items()}))
salvar(pd.DataFrame(rows),'genesys_transmissores_completo.csv'); print(df.groupby('pasta').sinr_db.agg(['count','mean','std'])); print(df.groupby(['pasta','freq_lte_MHz','freq_radar_MHz']).size())
