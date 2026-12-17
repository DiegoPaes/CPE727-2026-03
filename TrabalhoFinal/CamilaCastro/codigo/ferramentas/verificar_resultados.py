"""Audita previsões e F1 dos seis experimentos sem treinar nenhum modelo."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

RAIZ = Path(__file__).resolve().parents[1]
PASTA = RAIZ / 'analise_qualitativa'
MODELOS = {
    'Regressão logística': 'regressao',
    'BiLSTM (seed 44)': 'bilstm',
    'BERTimbau Base': 'bertimbau',
    'NorBERTo longo': 'norberto_longo',
    'NorBERTo 128': 'norberto_128',
    'BERTimbau hierárquico': 'bertimbau_hierarquico',
}
CATEGORIAS=['poder','mercado','esporte','mundo']

frames = {}
base = None
print('VALIDAÇÃO DOS SEIS EXPERIMENTOS — CONJUNTO DE TESTE')
for nome, slug in MODELOS.items():
    arquivo = PASTA / f'{slug}_previsoes_teste.csv'
    df=pd.read_csv(arquivo, dtype={'id_artigo':'string'})
    assert len(df)==11971, f'{nome}: esperadas 11.971 notícias'
    assert df.id_artigo.is_unique, f'{nome}: identificadores duplicados'
    assert set(df['real']).issubset(CATEGORIAS)
    assert set(df['prevista']).issubset(CATEGORIAS)
    assert set(df['bloco'])==set(range(1,6))
    df=df.set_index('id_artigo')
    if base is None:
        base=df[['real','bloco']].copy()
    else:
        assert set(df.index)==set(base.index), f'{nome}: documentos diferentes'
        df=df.loc[base.index]
        assert (df.real==base.real).all(), f'{nome}: rótulos diferentes'
        assert (df.bloco==base.bloco).all(), f'{nome}: blocos diferentes'
    frames[slug]=df
    blocos=[]
    referencia=pd.read_csv(PASTA/f'{slug}_cinco_blocos.csv').set_index('bloco')
    for b in range(1,6):
        s=df[df.bloco==b]
        a=100*accuracy_score(s.real,s.prevista)
        f=100*f1_score(s.real,s.prevista, labels=CATEGORIAS, average='macro', zero_division=0)
        assert len(s)==int(referencia.loc[b,'noticias']), (nome,b,'tamanho')
        assert abs(f-float(referencia.loc[b,'f1_macro_pct']))<.001, (nome,b,'f1 difere')
        assert abs(a-float(referencia.loc[b,'acuracia_pct']))<.001, (nome,b,'acurácia difere')
        blocos.append(f)
    f_global=100*f1_score(df.real,df.prevista,labels=CATEGORIAS,average='macro',zero_division=0)
    print(f'{nome:25s} F1 geral {f_global:6.2f}% | 5 blocos: {np.mean(blocos):6.2f} ± {np.std(blocos,ddof=1):.2f} p.p.')

rl=frames['regressao']; nb=frames['norberto_longo']
acerto_rl=rl['real']==rl['prevista']
acerto_nb=nb['real']==nb['prevista']
ambos=int((acerto_rl&acerto_nb).sum())
so_rl=int((acerto_rl&~acerto_nb).sum())
so_nb=int((~acerto_rl&acerto_nb).sum())
nenhum=int((~acerto_rl&~acerto_nb).sum())
assert (ambos,so_rl,so_nb,nenhum)==(11366,192,196,217)
print('\nPAREAMENTO RL × NORBERTO — mesmos artigos')
print('Acertos comuns:',ambos,'| só RL:',so_rl,'| só NorBERTo:',so_nb,'| ambos erraram:',nenhum)
for model,d in [('RL',rl),('NorBERTo',nb)]:
    pm=int(((d.real=='poder') & (d.prevista=='mercado')).sum())
    mp=int(((d.real=='mercado') & (d.prevista=='poder')).sum())
    print(f'{model}: Poder→Mercado={pm}, Mercado→Poder={mp}')
count=int(((rl.real=='mercado') & (rl.prevista=='mercado') & (nb.prevista=='poder')).sum())
assert count==113
print('Mercado acertado pela RL e classificado como Poder pelo NorBERTo:',count)
print('\nTODAS AS VERIFICAÇÕES PASSARAM.')
