"""06E.2: particionamento por blocos temporais; nao le nem altera I/Q."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
GAP = 2.0
SOURCE = ROOT/'06_Resultados'/'06E1_inventario_definitivo'/'inventario_definitivo.csv'
OUT = ROOT/'06_Resultados'/'06E2_particionamento_dataset'
# Acrescentar chaves de capturas examinadas manualmente, se necessario.
EXTRAS = []

def main(source=SOURCE, out=OUT):
    d = pd.read_csv(source, sep=';')
    assert len(d)==1920 and d.chave.is_unique and d.integridade.eq('ok').all()
    assert d.avaliacao_elegivel.isin([True,False]).all()
    d['avaliacao_elegivel'] &= ~d.chave.isin(EXTRAS)
    assert set(EXTRAS)<=set(d.chave), 'EXTRAS contem chave desconhecida'
    d['horario']=pd.to_datetime(d.arquivo.str.extract(r'(\d{4}_\d{2}_\d{2}-\d{2}_\d{2}_\d{2}_\d{3})')[0],format='%Y_%m_%d-%H_%M_%S_%f')
    d=d.sort_values(['pasta','sinr','horario']).reset_index(drop=True)
    d['condicao']=d.groupby('pasta').sinr.transform(lambda s: np.where(s==s.min(),'inferior','superior'))
    d['bloco_num']=d.groupby(['pasta','sinr']).horario.transform(lambda s:s.diff().dt.total_seconds().gt(GAP).cumsum()+1)
    d['bloco']=d.pasta+'_'+d.condicao+'_'+d.bloco_num.astype(str)
    assert d.bloco.nunique()==48 and d.groupby('bloco').size().eq(40).all()
    rng=np.random.default_rng(SEED)
    d['conjunto']='excluida'; d['destino_bloco']='treino'; d['radar']=False
    # Escolha por disponibilidade, sem consultar sinais ou desempenho.
    for (_,cond),g in d.groupby(['pasta','condicao']):
        counts=g.groupby('bloco_num').avaliacao_elegivel.sum()
        # Dois blocos com maior disponibilidade; desempate cronologico.
        best=sorted(counts.index,key=lambda b:(-counts[b],b))[:2]
        assert counts.loc[best].min()>=32, 'Menos de 32 ineditas em bloco de avaliacao'
        for b,split in zip(best,['teste','validacao']):
            ids=g.index[g.bloco_num.eq(b)]
            d.loc[ids,'destino_bloco']=split
            eligible=d.loc[ids].query('avaliacao_elegivel').index.to_numpy()
            chosen=rng.choice(eligible,32,replace=False)
            d.loc[chosen,'conjunto']=split
        ids=g.index[~g.bloco_num.isin(best)]
        d.loc[ids,'conjunto']='treino'
        for split,n in [('treino',40),('validacao',8),('teste',8)]:
            ids=g.index[d.loc[g.index,'conjunto'].eq(split)]
            # Radar distribuido igualmente pelos quatro blocos de treino.
            if split=='treino':
                for _,h in d.loc[ids].groupby('bloco'):
                    d.loc[rng.choice(h.index,10,replace=False),'radar']=True
            else: d.loc[rng.choice(ids,n,replace=False),'radar']=True
    used=d.query("conjunto != 'excluida'").copy()
    assert used.groupby('bloco').conjunto.nunique().max()==1
    assert used.query("conjunto != 'treino'").avaliacao_elegivel.all()
    rows=[]
    for _,r in used.iterrows():
        for label in ['LTE_'+r.pasta]+(['Radar'] if r.radar else []):
            row=r.to_dict(); row['classe']=label; row['id']=r.chave+'::'+label; rows.append(row)
    m=pd.DataFrame(rows); m['indice']=np.arange(len(m))
    assert m.id.is_unique and len(m)==2240
    assert m.groupby('chave').conjunto.nunique().max()==1
    for split,n in [('treino',320),('validacao',64),('teste',64)]:
        assert m.query('conjunto == @split').groupby('classe').size().eq(n).all()
    protocols=[]
    for name,source_cond,target_cond in [('E1',None,None),('E2_1','superior','inferior'),('E2_2','inferior','superior')]:
        p=m.copy()
        if source_cond:
            p=p[((p.conjunto!='teste') & (p.condicao==source_cond)) | ((p.conjunto=='teste') & (p.condicao==target_cond)) | ((p.conjunto=='teste') & (p.condicao==source_cond))].copy()
            p.loc[(p.conjunto=='teste') & (p.condicao==source_cond),'conjunto']='teste_referencia'
        p['protocolo']=name; protocols.append(p)
    p=pd.concat(protocols,ignore_index=True)
    assert p.groupby(['protocolo','bloco']).conjunto.nunique().max()==1
    assert p.groupby(['protocolo','chave']).conjunto.nunique().max()==1
    # Subconjuntos aninhados de rotulos, estratificados por classe/condicao e origem radar.
    tr=m.query("conjunto == 'treino'").copy(); ea=[]
    for _,g in tr.groupby(['classe','pasta','condicao']):
        ids=rng.permutation(g.indice.to_numpy());
        for n in [8,16,40,80,160,320]:
            divisor=8 if g.classe.iloc[0]=='Radar' else 2
            ea.extend({'amostras_por_classe':n,'indice':int(i)} for i in ids[:n//divisor])
    ea=pd.DataFrame(ea); check=ea.merge(m[['indice','classe']],on='indice')
    assert (check.groupby(['amostras_por_classe','classe']).size().reset_index(name='n').eval('n == amostras_por_classe')).all()
    out.mkdir(parents=True,exist_ok=False)
    for name,table in [('capturas_particionadas',d),('manifesto_dataset',m),('manifesto_protocolos',p),('eficiencia_amostral',ea),('resumo_blocos',d.groupby(['pasta','condicao','bloco','destino_bloco','conjunto']).size().reset_index(name='capturas')),('resumo_protocolos',p.groupby(['protocolo','conjunto','classe','condicao']).size().reset_index(name='amostras'))]:
        table.to_csv(out/(name+'.csv'),sep=';',index=False,encoding='utf-8-sig')
    (out/'parametros.json').write_text(json.dumps({'seed':SEED,'gap_s':GAP,'extras':EXTRAS,'sha256_inventario':hashlib.sha256(source.read_bytes()).hexdigest()},indent=2))
    print(m.groupby(['conjunto','classe']).size().unstack().to_string())
    print(p.groupby(['protocolo','conjunto']).size().to_string())
    print('Resultados:',out,'\nNenhum I/Q alterado.')

if __name__=='__main__': main()
