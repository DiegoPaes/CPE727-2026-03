"""06E.7 - Curadoria logica; somente CSV, sem abrir X.npy ou I/Q."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
SEED=42
EXCL={600:'LTE_15M',740:'LTE_15M',1350:'LTE_20M',1540:'LTE_20M',1720:'LTE_5M',1770:'LTE_5M',2190:'LTE_5M'}
CLASSES={'Radar','LTE_5M','LTE_10M','LTE_15M','LTE_20M'}
def check(ok,msg):
    if not ok: raise ValueError(msg)
def read(p): return pd.read_csv(p,sep=';')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def protocols(m):
    parts=[]
    for name,cond in [('E1',None),('E2_1','superior'),('E2_2','inferior')]:
        p=m.copy()
        if cond:
            p=p[(p.conjunto=='teste') | (p.condicao==cond)].copy()
            p.loc[(p.conjunto=='teste') & (p.condicao==cond),'conjunto']='teste_referencia'
        p['protocolo']=name; parts.append(p)
    p=pd.concat(parts,ignore_index=True)
    for key in ['chave','bloco']:
        check(p.groupby(['protocolo',key]).conjunto.nunique().max()==1,'Vazamento: '+key)
    return p

def subsets(m,levels,seed=SEED):
    rng=np.random.default_rng(seed); rows=[]
    t=m[m.conjunto=='treino']
    groups=t.groupby(['classe','pasta','condicao'])
    check(groups.ngroups==16,'Estratos inesperados')
    for (label,folder,cond),g in groups:
        ids=rng.permutation(np.sort(g.indice.to_numpy())); div=8 if label=='Radar' else 2
        for n in levels:
            check(n%div==0 and len(ids)>=n//div,'Estrato insuficiente')
            rows.extend(dict(amostras_por_classe=n,indice=int(i)) for i in ids[:n//div])
    e=pd.DataFrame(rows); prev=set()
    for n,g in e.groupby('amostras_por_classe'):
        ids=set(g.indice); h=t[t.indice.isin(ids)]
        check(prev<=ids and len(ids)==len(g)==5*n,'Subconjuntos invalidos')
        check(set(h.classe)==CLASSES and h.groupby('classe').size().eq(n).all(),'Desbalanceamento E3')
        prev=ids
    return e

def main(root=ROOT):
    base=root/'06_Resultados'; p2=base/'06E2_particionamento_dataset'; p3=base/'06E3_geracao_dataset_definitivo'; p6=base/'06E6_triagem_rotulos'; out=base/'06E7_consolidacao_dataset'
    paths=[p2/'manifesto_dataset.csv',p3/'manifesto_gerado.csv',p6/'revisao_manual.csv']
    original,m,q=map(read,paths)
    check(m[original.columns].equals(original),'Manifestos E2/E3 divergentes')
    check(len(m)==2240 and m.id.is_unique and np.array_equal(m.indice,np.arange(2240)),'Indices invalidos')
    check(m.chave.nunique()==1792 and m.bloco.nunique()==48,'Capturas/blocos invalidos')
    check(set(m.classe)==CLASSES,'Classes invalidas')
    for split,n in [('treino',320),('validacao',64),('teste',64)]:
        g=m[m.conjunto==split]; check(set(g.classe)==CLASSES and g.groupby('classe').size().eq(n).all(),'Contagem original invalida')
    check(len(q)==8 and set(q.indice)==set(EXCL)|{1160},'Revisao diferente da aprovada')
    cols=['indice','id','classe','condicao','bloco','arquivo']
    check(q[cols].sort_values('indice').reset_index(drop=True).equals(m.loc[m.indice.isin(q.indice),cols].sort_values('indice').reset_index(drop=True)),'Identidade da revisao divergente')
    for i,label in {**EXCL,1160:'LTE_20M'}.items():
        r=m.loc[m.indice==i].iloc[0]; check(r.classe==label and r.conjunto=='treino','Decisao fora do treino ou classe divergente')
    q=q.copy(); q['decisao']=np.where(q.indice.isin(EXCL),'excluir_logicamente','manter'); q['justificativa']=np.where(q.indice.isin(EXCL),'Evidencia visual insuficiente de LTE na banda esperada','Transmissao breve observavel, compativel com LTE 20M')
    d=m[~m.indice.isin(EXCL)].copy(); check(len(d)==2233,'Total curado invalido')
    check(d[d.conjunto!='treino'].equals(m[m.conjunto!='treino']),'Avaliacao alterada')
    p0,p1=protocols(m),protocols(d)
    check(p0[p0.conjunto!='treino'].reset_index(drop=True).equals(p1[p1.conjunto!='treino'].reset_index(drop=True)),'Avaliacao de protocolos alterada')
    # E3 D0 e D1 sao aninhados internamente; comparacao de sensibilidade usa orcamentos comuns.
    e0=subsets(m,[8,16,40,80,160,320]); e1=subsets(d,[8,16,40,80,160,312])
    out.mkdir(parents=True,exist_ok=False)
    tables={'decisoes_curadoria':q,'manifesto_D0':m,'manifesto_D1':d,'protocolos_D0':p0,'protocolos_D1':p1,'eficiencia_amostral_D0':e0,'eficiencia_amostral_D1':e1}
    for name,t in [('D0',m),('D1',d)]:
        tables['resumo_'+name]=t.groupby(['conjunto','classe','condicao']).size().reset_index(name='amostras')
    for name,p in [('D0',p0),('D1',p1)]:
        tables['resumo_protocolos_'+name]=p.groupby(['protocolo','conjunto','classe','condicao']).size().reset_index(name='amostras')
    for name,t in tables.items(): t.to_csv(out/(name+'.csv'),sep=';',index=False,encoding='utf-8-sig')
    report=dict(status='OK',seed=SEED,excluidas=sorted(EXCL),mantida=1160,D0=len(m),D1=len(d),treino_D1=1593,avaliacao_inalterada=True,indices_preservados=True,sha256_fontes={str(p.relative_to(root)):sha(p) for p in paths},sha256_saidas={name:sha(out/(name+'.csv')) for name in tables},X_acessado=False)
    (out/'parametros.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(d.groupby(['conjunto','classe']).size().unstack().to_string()); print(p1.groupby(['protocolo','conjunto']).size().to_string()); print(e1.groupby('amostras_por_classe').size().to_string()); print(json.dumps(report,indent=2)); print('Resultados:',out,'\nX.npy e I/Q nao acessados nem alterados.')
if __name__=='__main__': main()
