# Versao consolidada do projeto GENESYS
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from genesys_utils import *
import matplotlib.pyplot as plt

rows=[]
for pasta in PASTAS:
    m={p.with_suffix('') for p in (PASTA/pasta).rglob('*.sigmf-meta')}; d={p.with_suffix('') for p in (PASTA/pasta).rglob('*.sigmf-data')}
    rows.append(dict(pasta=pasta,meta=len(m),data=len(d),pares=len(m&d),sem_data=len(m-d),sem_meta=len(d-m),bytes=sum(p.with_suffix('.sigmf-data').stat().st_size for p in d)))
df=pd.DataFrame(rows); print(df.to_string(index=False)); salvar(df,'genesys_inventario.csv')
