# Versao consolidada do projeto GENESYS
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from genesys_utils import *
import matplotlib.pyplot as plt

from collections import Counter
print(Counter(p.suffix for p in PASTA.rglob('*') if p.is_file()))
def campos(d,p=''):
    if isinstance(d,dict):
        for k,v in d.items(): yield from campos(v,p+'.'+k if p else k)
    elif isinstance(d,list):
        for v in d: yield from campos(v,p+'[]')
    else: yield p,str(d)
for pasta in PASTAS:
    cont={}; erros=[]; n=0
    for p in sorted((PASTA/pasta).rglob('*.sigmf-meta')):
        try:
            d=ler(p); n+=1
            for k,v in campos(d): cont.setdefault(k,Counter())[v]+=1
            for k in ['captures','annotations']: cont.setdefault('numero_'+k,Counter())[len(d[k])]+=1
        except Exception as e: erros.append((str(p),str(e)))
    print(pasta,n,'arquivos;',len(cont),'campos;',len(erros),'erros')
    for k,v in sorted(cont.items()): print(k,len(v),v.most_common(15))
    print(erros)
