"""06E.3 - Gera A3 real, com retomada. Executar em 03_Preparacao_Dataset."""
from pathlib import Path
import sys, hashlib, json, time, os, shutil
from importlib import import_module
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'02_Investigacao_Rotulos'))
from config import PASTA, FS, FC, SEMENTE, PASTA_PROCESSADOS
rep=import_module('04G2_padronizacao_representacao')
a=import_module('06A_preparacao_lote_piloto')
c=import_module('06C2_reducao_assimetrica')
IN=ROOT/'06_Resultados'/'06E2_particionamento_dataset'/'manifesto_dataset.csv'
OUT=ROOT/'06_Resultados'/'06E3_geracao_dataset_definitivo'
DATA_OUT=PASTA_PROCESSADOS/'06E3_geracao_dataset_definitivo'
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic_csv(d,p):
    tmp=p.with_suffix('.tmp'); d.to_csv(tmp,sep=';',index=False,encoding='utf-8-sig'); os.replace(tmp,p)
def main():
    d=pd.read_csv(IN,sep=';').sort_values('indice').reset_index(drop=True)
    shape=(2240,64,2398)
    if len(d)!=2240 or d.id.duplicated().any() or not np.array_equal(d.indice,np.arange(2240)): raise ValueError('Manifesto invalido')
    if d.chave.nunique()!=1792 or d.bloco.nunique()!=48 or d.groupby('chave').conjunto.nunique().max()!=1 or d.groupby('bloco').conjunto.nunique().max()!=1: raise ValueError('Particionamento invalido')
    if d.loc[d.conjunto.ne('treino'),'usada'].any(): raise ValueError('Captura anterior em avaliacao')
    if not (d.groupby(['classe','conjunto']).size().unstack()[['treino','validacao','teste']].to_numpy()==[320,64,64]).all(): raise ValueError('Balanceamento invalido')
    params=dict(manifesto_sha256=digest(IN),shape=list(shape),dtype='float32',fs=FS,fc=FC,seed=SEMENTE,script=digest(__file__),modules={m.__name__:digest(m.__file__) for m in [rep,a,c]},numpy=np.__version__)
    if not PASTA.is_dir(): raise FileNotFoundError(f'HD externo ou dados originais indisponiveis: {PASTA}')
    if not Path(PASTA_PROCESSADOS.anchor).is_dir(): raise FileNotFoundError(f'Unidade de destino indisponivel: {PASTA_PROCESSADOS}')
    DATA_OUT.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    params['arquivo_X']=os.path.relpath(DATA_OUT/'X.npy', ROOT)
    pp=OUT/'parametros.json'; xp=DATA_OUT/'X.npy'; cp=OUT/'progresso.csv'
    cols=['indice','id','piso_estimado_dB_Hz','centro_MHz','corte_MHz','seed_amostra','min_dB','max_dB','media_dB','sha256']
    if pp.exists():
        if json.loads(pp.read_text())!=params: raise ValueError('Parametros alterados: use nova pasta de saida')
        X=np.load(xp,mmap_mode='r+'); progress=pd.read_csv(cp,sep=';')
        if X.shape!=shape or X.dtype!=np.float32 or progress.indice.duplicated().any(): raise ValueError('Retomada invalida')
        for r in progress.itertuples():
            if not 0<=r.indice<len(d) or d.iloc[r.indice].id!=r.id or hashlib.sha256(X[r.indice].tobytes()).hexdigest()!=r.sha256: raise ValueError('Checkpoint corrompido')
    else:
        if xp.exists() or cp.exists(): raise ValueError('Inicializacao incompleta: renomeie pasta de saida')
        if shutil.disk_usage(DATA_OUT).free < 2_000_000_000: raise OSError('Espaco livre insuficiente no HD externo: reserve pelo menos 2 GB')
        X=np.lib.format.open_memmap(xp,mode='w+',dtype='float32',shape=shape)
        progress=pd.DataFrame(columns=cols); atomic_csv(progress,cp); pp.write_text(json.dumps(params,indent=2))
    done=set(progress.indice); rows=progress.to_dict('records'); start=time.monotonic(); initial=len(done)
    print(f'Retomada: {initial}/{len(d)}',flush=True)
    for key,g in d.groupby('chave',sort=False):
        pending=g[~g.indice.isin(done)]
        if pending.empty: continue
        r=g.iloc[0]; path=(PASTA/str(r.arquivo).replace('\\','/')).with_suffix('.sigmf-data')
        x=np.fromfile(path,dtype='<c8')
        if len(x)!=1228800 or not np.isfinite(x).all(): raise ValueError(f'I/Q invalido: {path}')
        power=rep.floor_estimate(x,r)
        if not np.isfinite(power) or power<=0: raise ValueError(f'Piso invalido: {key}')
        ref=float(10*np.log10(power/FS))
        for s in pending.itertuples(index=False):
            idx=int(s.indice); radar=s.classe=='Radar'
            if not radar and s.classe!='LTE_'+s.pasta: raise ValueError('Classe invalida')
            center=s.fr if radar else s.fl
            cut=3.5 if s.pasta=='5M' else (1.5 if radar else s.bl/2+0.15)
            seed=int.from_bytes(hashlib.sha256(f'{SEMENTE}:{s.id}'.encode()).digest()[:4],'little')
            rng=np.random.default_rng(seed)
            aa,bb,c1,c2=rep.variants(x,center,cut,power,rng); del aa,c1,c2
            _,_,psd=a.spectrum(bb); del bb
            if psd.shape!=(1024,2398) or not np.isfinite(psd).all(): raise ValueError(f'PSD invalida: {s.id}')
            z,_,_=c.pool(10**((psd.astype('float64')-ref)/10),64,2398)
            z=c.db(z).astype('float32')
            if z.shape!=(64,2398) or not np.isfinite(z).all(): raise ValueError(f'A3 invalida: {s.id}')
            X[idx]=z; X.flush()
            rows.append(dict(indice=idx,id=s.id,piso_estimado_dB_Hz=ref,centro_MHz=center,corte_MHz=cut,seed_amostra=seed,min_dB=float(z.min()),max_dB=float(z.max()),media_dB=float(z.mean()),sha256=hashlib.sha256(z.tobytes()).hexdigest()))
            atomic_csv(pd.DataFrame(rows,columns=cols),cp); done.add(idx)
            if len(done)%10==0 or len(done)==len(d):
                elapsed=time.monotonic()-start; rate=(len(done)-initial)/max(elapsed,1e-9)
                print(f'{len(done)}/{len(d)} | {s.pasta} {s.classe} | restante estimado: {(len(d)-len(done))/rate/60:.1f} min',flush=True)
    p=pd.DataFrame(rows,columns=cols)
    if len(p)!=len(d) or set(p.indice)!=set(d.indice): raise ValueError('Geracao incompleta')
    final=d.merge(p,on=['indice','id'],validate='one_to_one').sort_values('indice')
    atomic_csv(final,OUT/'manifesto_gerado.csv')
    atomic_csv(final.groupby(['conjunto','classe']).agg(amostras=('id','size'),min_dB=('min_dB','min'),max_dB=('max_dB','max'),media_dB=('media_dB','mean')).reset_index(),OUT/'resumo_geracao.csv')
    print(final.groupby(['conjunto','classe']).size().unstack().to_string())
    print('Dataset:',X.shape,X.dtype,'\nArquivo X:',xp,'\nResultados:',OUT,'\nNenhum I/Q original alterado.')
if __name__=='__main__': main()
