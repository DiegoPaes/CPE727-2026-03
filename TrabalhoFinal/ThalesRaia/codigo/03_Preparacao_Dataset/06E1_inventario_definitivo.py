"""06E.1 — inventario somente leitura. Executar em 03_Preparacao_Dataset."""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import PASTA, PASTAS
RES = ROOT / '06_Resultados'
OUT = RES / '06E1_inventario_definitivo'
SOURCES = {
    '04G1': ('04G1_validacao_multibanda/validacao_multibanda.csv', 12),
    '04G2': ('04G2_padronizacao_representacao/padronizacao_representacao.csv', 12),
    '04G3': ('04G3_validacao_artefatos/caracteristicas.csv', 400),
    '06A': ('06A_preparacao_lote_piloto/capturas_piloto.csv', 80),
    '06D': ('06D_validacao_final_controles_negativos/manifesto.csv', 400),
}
# Outras capturas inspecionadas manualmente, se conhecidas: caminhos relativos.
EXTRAS = []
def key(s):
    return str(s).strip().replace('\\', '/').casefold()

def main():
    if OUT.exists(): raise FileExistsError(f'Renomeie a pasta anterior: {OUT}')
    if not PASTA.is_dir(): raise FileNotFoundError(PASTA)
    used = {}
    for stage, (name, expected) in SOURCES.items():
        p = RES / name
        d = pd.read_csv(p, sep=';', encoding='utf-8-sig')
        if d.arquivo.isna().any(): raise ValueError(f'Arquivo ausente no manifesto {p}')
        used[stage] = set(d.arquivo.map(key))
        if len(used[stage]) != expected:
            raise ValueError(f'{stage}: {len(used[stage])} capturas; esperado {expected}')
    used['manual'] = set(map(key, EXTRAS))
    print('04G3 e 06D: selecao identica?', used['04G3'] == used['06D'])
    rows, errors = [], []
    for folder in PASTAS:
        for p in sorted((PASTA / folder).rglob('*.sigmf-meta')):
            rel = str(p.relative_to(PASTA)); k = key(rel)
            try:
                meta = json.loads(p.read_text(encoding='utf-8-sig'))
                a = meta['annotations'][0]; tx = a['system_components:transmitter']
                l,r = tx['Tx_0'],tx['Tx_1']
                fl,fr = [float(t['signal:emitter']['frequency'])/1e6 for t in (l,r)]
                bl,br = [float(t['signal:detail']['bandwidth'])/1e6 for t in (l,r)]
                sinr = float(a['system_components:receiver']['SINR'])
                if not np.isfinite([fl,fr,bl,br,sinr]).all() or min(bl,br)<=0: raise ValueError('Metadados invalidos')
                guard = abs(fl-fr)-(bl+br)/2
                if guard <= 0: continue
            except Exception as e:
                errors.append(dict(arquivo=rel, erro=str(e))); continue
            stages = [s for s,v in used.items() if k in v]
            status = 'ok'; data = p.with_suffix('.sigmf-data')
            try:
                if meta['global']['core:datatype'] != 'cf32_le': raise ValueError('Datatype inesperado')
                if data.stat().st_size != 9830400: raise ValueError('Tamanho inesperado')
                x = np.fromfile(data, dtype='<c8')
                if len(x)!=1228800 or not np.isfinite(x).all() or not np.any(x): raise ValueError('IQ invalido')
            except Exception as e: status = str(e)
            rows.append(dict(pasta=folder,arquivo=rel,chave=k,fl=fl,fr=fr,bl=bl,br=br,sinr=sinr,guarda_MHz=guard,etapas_anteriores='|'.join(stages),usada=bool(stages),integridade=status,treino_elegivel=status=='ok',avaliacao_elegivel=status=='ok' and not stages))
        print(folder, 'inventariado', flush=True)
    d = pd.DataFrame(rows)
    if d.empty or d.chave.duplicated().any(): raise ValueError('Inventario vazio ou chaves duplicadas')
    missing = sorted(set().union(*used.values()) - set(d.chave))
    summary = d.groupby('pasta').agg(candidatas=('chave','size'),usadas=('usada','sum'),validas=('treino_elegivel','sum'),ineditas_validas=('avaliacao_elegivel','sum')).reindex(PASTAS,fill_value=0)
    summary['usadas_validas'] = summary.validas-summary.ineditas_validas
    conditions = d.groupby(['pasta','fl','fr','sinr']).agg(candidatas=('chave','size'),validas=('treino_elegivel','sum'),ineditas_validas=('avaliacao_elegivel','sum')).reset_index()
    OUT.mkdir(parents=True)
    def save(df,name): df.to_csv(OUT/name,sep=';',index=False,encoding='utf-8-sig')
    save(d,'inventario_definitivo.csv'); save(summary.reset_index(),'resumo_por_pasta.csv'); save(conditions,'resumo_por_condicao.csv')
    save(pd.DataFrame(errors,columns=['arquivo','erro']),'erros_metadados.csv')
    save(pd.DataFrame({'chave':missing}),'referencias_nao_localizadas.csv')
    save(pd.DataFrame([dict(etapa=s,capturas=len(v)) for s,v in used.items()]),'resumo_proveniencia.csv')
    print(summary.to_string())
    print('Limite balanceado por classe (multiplo de 4):',4*(int(summary.validas.min())//4))
    print('Limite balanceado inedito por classe (multiplo de 4):',4*(int(summary.ineditas_validas.min())//4))
    if errors or missing or not (summary.candidatas==480).all(): print('ATENCAO: divergencias; revisar antes da etapa 06E.2.')
    print('Resultados:',OUT,'\nNenhum arquivo original alterado. Nenhuma divisao realizada.')
if __name__=='__main__': main()
