"""Entrada portátil para a reprodução dos experimentos finais do artigo."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REF = ROOT / "dados_referencia"
RUN = ROOT / "06_Resultados"
BASE = REF / "06E7_consolidacao_dataset"
EXPS = {"E1": "08A_experimento_E1.py", "E2": "08B_experimento_E2.py", "E3": "08C_experimento_E3.py"}
from config import PASTA, PASTA_PROCESSADOS
X = PASTA_PROCESSADOS / "06E3_geracao_dataset_definitivo" / "X.npy"

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def verify(only=False, hashes=False):
    import pandas as pd
    import numpy as np
    p = json.loads((BASE / "parametros.json").read_text())
    for name, sha in p["sha256_saidas"].items():
        check(hashlib.sha256((BASE / (name+".csv")).read_bytes()).hexdigest() == sha, "Hash divergente: "+name)
    for name, sha in p["sha256_fontes"].items():
        rel = name.replace("\\", "/").split("/", 1)[1]
        check(hashlib.sha256((REF / rel).read_bytes()).hexdigest() == sha, "Hash fonte divergente: "+rel)
    m = pd.read_csv(BASE/"manifesto_D1.csv", sep=";")
    prot = pd.read_csv(BASE/"protocolos_D1.csv", sep=";")
    e = pd.read_csv(BASE/"eficiencia_amostral_D1.csv", sep=";")
    check(len(m)==2233 and m.indice.is_unique and set(m.indice)==set(range(2240))-set(p["excluidas"]), "D1 inválido")
    check(m.groupby("conjunto").size().to_dict()=={"treino":1593,"validacao":320,"teste":320}, "Partições inválidas")
    for key in ("chave","bloco"):
        check(prot.groupby(["protocolo",key]).conjunto.nunique().max()==1, "Sobreposição: "+key)
    prev=set()
    for n in (8,16,40,80,160,312):
        ids=set(e.loc[e.amostras_por_classe==n,"indice"])
        check(prev<=ids<=set(m.loc[m.conjunto=="treino","indice"]) and len(ids)==5*n, "Subconjunto E3 inválido")
        check((m[m.indice.isin(ids)].groupby("classe").size()==n).all(), "Classes E3")
        prev=ids
    print(f"OK: {len(p['sha256_saidas'])} manifestos e {len(p['sha256_fontes'])} fontes originais; D1 = 1593/320/320; blocos/capturas disjuntos.")
    if only: return
    check(X.is_file(), f"X.npy ausente: {X}. Consulte o README e execute preparar.")
    x=np.load(X, mmap_mode="r", allow_pickle=False)
    check(x.shape==(2240,64,2398) and x.dtype==np.float32, "X.npy incompatível")
    print("OK: X.npy",x.shape,x.dtype)
    if hashes:
        orig=pd.read_csv(BASE/"manifesto_D0.csv",sep=";")
        # Para regeneração em outra plataforma, confira também o manifesto gerado localmente.
        generated=RUN/"06E3_geracao_dataset_definitivo"/"manifesto_gerado.csv"
        local=pd.read_csv(generated,sep=";") if generated.exists() else orig
        local=local.sort_values("indice")
        check(local[["indice","id"]].reset_index(drop=True).equals(orig[["indice","id"]].sort_values("indice").reset_index(drop=True)), "Geração local com ordem divergente")
        import_count=0
        for r in local.itertuples():
            h=hashlib.sha256(x[r.indice].tobytes()).hexdigest()
            check(h==r.sha256, f"Dados corrompidos: índice {r.indice}")
            import_count+=int(h==orig.loc[orig.indice==r.indice,"sha256"].iloc[0])
        print(f"OK: hashes do X coerentes com o manifesto utilizado. {import_count}/2240 idênticos ao original.")
        if import_count<2240:
            print("ATENÇÃO: diferenças numéricas em relação aos dados de referência. Registre-as antes de comparar resultados.")

def run(subdir, script, extra=None):
    env=os.environ.copy(); env.update(extra or {})
    subprocess.run([sys.executable,str(ROOT/subdir/script)],cwd=ROOT,env=env,check=True)

def prepare():
    verify(only=True)
    import pandas as pd
    src=REF/"06E2_particionamento_dataset"
    dest=RUN/"06E2_particionamento_dataset"; dest.mkdir(parents=True,exist_ok=True)
    for p in src.glob("*.csv"):
        target=dest/p.name
        if target.exists() and target.read_bytes()!=p.read_bytes():
            raise ValueError("Arquivo diferente já existente: "+str(target))
        shutil.copyfile(p,target)
    m=pd.read_csv(src/"manifesto_dataset.csv",sep=";")
    required={str(a).replace("\\","/") for a in m.arquivo}
    missing=[a for a in sorted(required) if not (PASTA/a).with_suffix(".sigmf-data").is_file()]
    check(not missing,f"Faltam {len(missing)} capturas I/Q em {PASTA}. Exemplos: {missing[:3]}")
    run("03_Preparacao_Dataset","06E3_geracao_dataset_definitivo.py")
    verify(hashes=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest="cmd",required=True)
    v=sub.add_parser("verificar"); v.add_argument("--somente-manifestos",action="store_true"); v.add_argument("--hashes",action="store_true")
    sub.add_parser("preparar",help="Gerar X.npy a partir das capturas I/Q e manifesto original.")
    sub.add_parser("smoke",help="Verificar manifestos e testar arquiteturas com tensores sintéticos.")
    for cmd in ("treinar","avaliar"):
        q=sub.add_parser(cmd); q.add_argument("experimento",choices=[*EXPS,"todos"]); q.add_argument("--modelos",choices=["artigo","todos"],default="artigo")
    f=sub.add_parser("figuras"); f.add_argument("--fonte",choices=["referencia","execucao"],default="referencia")
    args=parser.parse_args()
    if args.cmd=="verificar": verify(args.somente_manifestos,args.hashes)
    elif args.cmd=="preparar": prepare()
    elif args.cmd=="smoke":
        verify(only=True); run("04_Modelos_Deep_Learning","07C_modelos.py"); run("04_Modelos_Deep_Learning","07D_treinamento.py")
    elif args.cmd=="figuras":
        subprocess.run([sys.executable,str(ROOT/"gerar_figuras.py"),"--fonte",args.fonte],cwd=ROOT,check=True)
    else:
        verify(hashes=True)
        names=EXPS if args.experimento=="todos" else [args.experimento]
        for name in names:
            run("04_Modelos_Deep_Learning",EXPS[name],{"GENESYS_FASE":"treino" if args.cmd=="treinar" else "teste","GENESYS_MODELOS":args.modelos})
if __name__=="__main__": main()
