"""Regenera figuras/tabelas experimentais a partir dos relatórios por semente.
Referência = resultados arquivados; execução = novos resultados de treino/teste.
Não requer X.npy nem checkpoints.
"""
from pathlib import Path
import argparse
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
NAMES={"M0B":"RF-Estatístico","M1":"MLP","M2":"CNN","M4":"AE-CNN"}
CLASSES=["Radar","LTE 5 MHz","LTE 10 MHz","LTE 15 MHz","LTE 20 MHz"]
SEEDS=set(range(42,47))
METRICS=["accuracy","balanced_accuracy","macro_f1","inferencia_s"]
COLORS=["#4c78a8","#f58518","#54a24b","#b279a2"]
plt.rcParams.update({"font.size":10,"figure.dpi":120,"savefig.dpi":240,"axes.spines.top":False,"axes.spines.right":False})

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def table(path,level=False):
    o=load(path)
    if o["status"]!="OK":
        raise ValueError(f"Relatório incompleto: {path}")
    d=pd.DataFrame(o["execucoes"])
    d=d[d.modelo.isin(NAMES)].copy()
    cols=["n_por_classe","modelo"] if level else ["modelo"]
    if set(d.modelo)!=set(NAMES) or any(len(g)!=5 or set(g.seed)!=SEEDS for _,g in d.groupby(cols)):
        raise ValueError(f"Sementes/modelos incompletos: {path}")
    if level and set(d.n_por_classe)!={8,16,40,80,160,312}:
        raise ValueError("Níveis E3 incompletos")
    return d

def summarize(df,cols,metrics=METRICS):
    z=df.groupby(cols)[metrics].agg(["mean","std"])
    z.columns=["_".join(c) for c in z.columns]
    z=z.reset_index()
    z["modelo"]=z.modelo.map(NAMES)
    return z

def save(fig,path):
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"),bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"),bbox_inches="tight")
    plt.close(fig)

def bar(df,ax,title):
    vals=df.groupby("modelo").balanced_accuracy.agg(["mean","std"]).reindex(NAMES)*100
    ax.bar(list(NAMES.values()),vals["mean"],yerr=vals["std"],color=COLORS,capsize=3)
    ax.set_ylim(0,108); ax.set_ylabel("Acurácia balanceada (%)"); ax.set_title(title)
    ax.tick_params(axis="x",labelrotation=12)
    for i,v in enumerate(vals["mean"]): ax.text(i,v+1,f"{v:.2f}",ha="center",fontsize=8)

def matrices(df,path,title):
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for (key,name),ax in zip(NAMES.items(),axes.flat):
        counts=np.sum(np.array(df[df.modelo==key].confusion.tolist()),axis=0)
        vals=100*counts/counts.sum(axis=1,keepdims=True)
        im=ax.imshow(vals,cmap="Blues",vmin=0,vmax=100)
        for i in range(5):
            for j in range(5): ax.text(j,i,f"{vals[i,j]:.1f}",ha="center",va="center",color="white" if vals[i,j]>60 else "black",fontsize=9)
        ax.set(title=name,xticks=range(5),yticks=range(5),xticklabels=CLASSES,yticklabels=CLASSES,xlabel="Predita",ylabel="Real")
        ax.tick_params(axis="x",labelrotation=40)
    fig.suptitle(title+" — linhas normalizadas (%), cinco sementes")
    save(fig,path)

def loss(e1,out):
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for (key,title,pre),ax in zip([("M1","MLP",False),("M2","CNN",False),("M4","AE-CNN",False),("M4","Autoencoder — pré-treino",True)],axes.flat):
        histories=[load(e1/f"{key}_seed{s}"/"historico.json") for s in sorted(SEEDS)]
        modes=("reconstrução",) if pre else ("Treino","Validação")
        for mode,color in zip(modes,["#2468a2","#d97706"]):
            points=[]
            for h in histories:
                entries=h["pretreino" if pre else "history"]
                for row in entries:
                    val=row["loss"] if pre else row["train" if mode=="Treino" else "validation"]["loss"]
                    points.append((row["epoch"],val))
            g=pd.DataFrame(points,columns=["epoca","perda"]).groupby("epoca").perda.agg(["mean","std","count"])
            x=g.index.to_numpy(); mu=g["mean"].to_numpy(); sd=g["std"].fillna(0).to_numpy()
            ax.plot(x,np.maximum(mu,1e-12),label=mode,color=color,lw=1.8)
            ax.fill_between(x,np.maximum(mu-sd,1e-12),np.maximum(mu+sd,1e-12),where=g["count"].to_numpy()>1,color=color,alpha=.17)
            g.to_csv(out/f"loss_{key}_{'ae' if pre else mode.lower().replace('ç','c').replace('ã','a')}.csv",sep=";")
        ax.set(title=title,xlabel="Época",ylabel="Loss",yscale="log"); ax.grid(alpha=.2); ax.legend()
    fig.suptitle("E1 — média ± DP das sementes ainda ativas em cada época")
    save(fig,out/"E1_loss_consolidada")

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--fonte",choices=["referencia","execucao"],default="referencia"); a=p.parse_args()
    base=ROOT/("resultados_referencia" if a.fonte=="referencia" else "06_Resultados")
    out=ROOT/"06_Resultados"/("figuras_"+a.fonte); out.mkdir(parents=True,exist_ok=True)
    e1=base/"08A_experimento_E1"; e2=base/"08B_experimento_E2"; e3=base/"08C_experimento_E3"
    d1=table(e1/"resumo_teste.json")
    d3=table(e3/"resumo_teste.json",True)
    summarize(d1,["modelo"]).to_csv(out/"E1_figuras_merito.csv",index=False,sep=";")
    summarize(d3,["n_por_classe","modelo"]).to_csv(out/"E3_figuras_merito.csv",index=False,sep=";")
    fig,ax=plt.subplots(figsize=(7,4)); bar(d1,ax,"E1 — condições conhecidas"); save(fig,out/"E1_desempenho")
    fig,axes=plt.subplots(1,2,figsize=(12,4)); delta=[]
    for i,ax in zip((1,2),axes):
        p=e2/f"E2_{i}"
        target=table(p/"resumo_teste.json"); ref=table(p/"resumo_teste_referencia.json")
        for label,df in [("alvo",target),("referencia",ref)]:
            summarize(df,["modelo"]).to_csv(out/f"E2_{i}_{label}_figuras_merito.csv",index=False,sep=";")
        bar(target,ax,f"E2.{i} — teste alvo")
        diff=target.groupby("modelo").balanced_accuracy.mean()-ref.groupby("modelo").balanced_accuracy.mean()
        delta.extend({"protocolo":f"E2.{i}","modelo":NAMES[k],"delta_alvo_referencia_pp":100*diff[k]} for k in NAMES)
    save(fig,out/"E2_desempenho")
    pd.DataFrame(delta).to_csv(out/"E2_diferenca_alvo_referencia.csv",index=False,sep=";")
    fig,ax=plt.subplots(figsize=(8,5))
    for (k,name),c in zip(NAMES.items(),COLORS):
        g=d3[d3.modelo==k].groupby("n_por_classe").balanced_accuracy.agg(["mean","std"])*100
        ax.errorbar(g.index,g["mean"],yerr=g["std"],label=name,marker="o",capsize=3,color=c)
    ax.set(xscale="log",xticks=[8,16,40,80,160,312],xticklabels=[8,16,40,80,160,312],xlabel="Amostras rotuladas por classe",ylabel="Acurácia balanceada (%)",title="E3 — eficiência amostral")
    ax.grid(alpha=.2); ax.legend(); save(fig,out/"E3_eficiencia_amostral")
    tr=pd.DataFrame(load(e3/"resumo_treino.json")["execucoes"]); tr=tr[tr.modelo.isin(NAMES)]
    costs=tr.groupby("modelo").tempo_treino_s.agg(["mean","std","sum"]).reindex(NAMES)
    times=d3.groupby("modelo").inferencia_s.agg(["mean","std"]).reindex(NAMES)
    pd.concat([costs.add_prefix("treino_"),times.add_prefix("inferencia_")],axis=1).rename(index=NAMES).to_csv(out/"E3_tempos.csv",sep=";")
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,g,ttl in [(axes[0],costs,"Treinamento supervisionado (s)"),(axes[1],times,"Inferência por conjunto de teste (s)")]:
        ax.bar(list(NAMES.values()),g["mean"],yerr=g["std"],capsize=3,color=COLORS); ax.set_title(ttl); ax.tick_params(axis="x",rotation=12); ax.set_yscale("log")
    save(fig,out/"E3_tempos")
    matrices(d1,out/"E1_matrizes_confusao","E1")
    matrices(d3[d3.n_por_classe==8],out/"E3_n8_matrizes_confusao","E3 — 8 por classe")
    loss(e1,out)
    config=load(e1/"configuracao.json")
    hyper=[("RF-Estatístico — árvores",config["trees"]),("Redes — otimizador","Adam"),("Taxa de aprendizado",config["lr"]),("Lote",config["batch"]),("Épocas supervisionadas",config["epochs"]),("Paciência",config["patience"]),("Perda supervisionada","Entropia cruzada"),("Épocas AE",config["ae_epochs"]),("Perda AE","MSE"),("Dropout / weight decay (modelos do artigo)","0 / 0"),("Sementes",",".join(map(str,config["seeds"]))),("Threads CPU",config["threads"])]
    pd.DataFrame(hyper,columns=["hiperparametro","valor"]).to_csv(out/"hiperparametros.csv",sep=";",index=False)
    if "pretreinos" in load(e3/"resumo_treino.json"):
        pre=load(e3/"resumo_treino.json")["pretreinos"]
        pd.DataFrame(pre).drop(columns=["history"],errors="ignore").to_csv(out/"E3_pretreino_AE.csv",index=False,sep=";")
    if a.fonte=="referencia":
        shutil.copytree(base/"figuras_metodologia",out/"figuras_metodologia_arquivadas",dirs_exist_ok=True)
    print("Figuras e tabelas:",out)
if __name__=="__main__": main()
