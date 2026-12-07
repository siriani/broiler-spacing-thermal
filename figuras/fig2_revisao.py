"""Figura 2 revisada (revisão Irenilza, item 13): (a) e (b) como em analise/padroes.py; (c) médias por lote de NND_BL por tratamento.
Fontes: analise/padroes_quadros.csv, analise/padroes_box_data.csv. Saída: figuras/nnd_idade_hora_v2.png"""
import pandas as pd,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ORD=["frio","termoneutro","calor"]; COR={"frio":"#2b6cb0","termoneutro":"#2f855a","calor":"#c53030"}; LAB={"frio":"Cold","termoneutro":"Thermoneutral","calor":"Heat"}
F=pd.read_csv("analise/padroes_quadros.csv"); M=pd.read_csv("analise/padroes_box_data.csv"); F["h"]=F.hora.astype(int)
fig,ax=plt.subplots(1,3,figsize=(13,3.7),gridspec_kw=dict(width_ratios=[1,1,0.75]))
mk={"rep1":"o","rep2":"s","rep3":"^"}
for t in ORD:
    for _,r in M[M.trat==t].iterrows(): ax[0].plot(r.idade+{"frio":-0.6,"termoneutro":0,"calor":0.6}[t],r.nnd_bl,mk[r.lote],color=COR[t],ms=5)
    ax[0].plot([],[],"o",color=COR[t],label=LAB[t])
for l,m in mk.items(): ax[0].plot([],[],m,color="k",mfc="none",label=l.replace("rep","Batch L"))
ax[0].set_xlabel("Age (d)"); ax[0].set_ylabel("Nearest-neighbor distance (body lengths)"); ax[0].legend(frameon=False,fontsize=8,ncol=2); ax[0].set_title("(a)",loc="left",fontsize=10,fontweight="bold")
for data,g in F.groupby("data"):
    if g.h.nunique()<4: continue
    for t in ORD:
        s=g[g.trat==t].groupby("h").nnd_bl.median(); ax[1].plot(s.index,s.values,"-o",ms=3,color=COR[t],alpha=0.8)
    ax[1].text(s.index[-1]+0.1,s.values[-1],f"{g.idade.iloc[0]} d",fontsize=7)
ax[1].axvspan(16,17.4,color="0.9",zorder=0); ax[1].text(16.7,ax[1].get_ylim()[1]*0.985,"after\nsession",fontsize=7,ha="center",va="top",color="0.4")
ax[1].set_xlabel("Clock hour"); ax[1].set_ylabel("NND (body lengths)"); ax[1].set_title("(b)",loc="left",fontsize=10,fontweight="bold"); ax[1].set_title("Long recordings: 8 d (L3), 20 and 40 d (L1)",fontsize=9)
L=M.groupby(["lote","trat"]).nnd_bl.mean().unstack()[ORD]
x=np.arange(3)
for l,m in mk.items():
    ax[2].plot(x,L.loc[l].values,"-",color="0.6",lw=0.8,zorder=1)
    for i,t in enumerate(ORD): ax[2].plot(i,L.loc[l,t],m,color=COR[t],ms=6,zorder=2)
    ax[2].text(2.12,L.loc[l,"calor"],l.replace("rep","L"),fontsize=7,va="center")
ax[2].set_xticks(x,[LAB[t] if t!="termoneutro" else "TN" for t in ORD]); ax[2].set_xlim(-0.3,2.4)
ax[2].set_ylabel("Batch mean NND (body lengths)"); ax[2].set_title("(c)",loc="left",fontsize=10,fontweight="bold"); ax[2].set_title("Batch means (experimental units)",fontsize=9)
plt.tight_layout(); plt.savefig("figuras/nnd_idade_hora_v2.png",dpi=250); print(L.round(3))
