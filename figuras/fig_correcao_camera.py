"""Figura nova (revisão Irenilza, item 16): efeito da geometria da câmera nas medidas espaciais.
(a) NND (cm) sem correção de distorção; (b) com correção (CAM1/CAM3; CAM2 sem correção); (c) NND_BL; (d) fator de correção por câmera.
Fontes: analise/distorcao_efeito_nnd.csv, analise/box_data.csv. Saída: figuras/fig_correcao_camera.png"""
import pandas as pd,numpy as np,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ORD=["frio","termoneutro","calor"]; COR={"frio":"#2b6cb0","termoneutro":"#2f855a","calor":"#c53030"}; LAB={"frio":"Cold","termoneutro":"TN","calor":"Heat"}
D=pd.read_csv("analise/distorcao_efeito_nnd.csv"); B=pd.read_csv("analise/box_data.csv")
D["k"]=D.lote.str.replace("rep","L")+" "+D.idade.astype(str)+" d"; B["k"]=B.lote.str.replace("rep","L")+" "+B.idade.astype(str)+" d"
keys=sorted(D.k.unique(),key=lambda s:(int(s.split()[1]),s)); x=np.arange(len(keys)); off={"frio":-0.22,"termoneutro":0,"calor":0.22}
fig,ax=plt.subplots(1,4,figsize=(14,3.6),gridspec_kw=dict(width_ratios=[1,1,1,0.6]))
def painel(a,df,col,yl,tit,letra):
    nh=0
    for kk in keys:
        s=df[df.k==kk].set_index("trat")[col]; nh+=s.idxmax()=="calor"
    for t in ORD:
        s=df[df.trat==t].set_index("k")[col].reindex(keys); a.plot(x+off[t],s.values,"o",color=COR[t],ms=4.5,label=LAB[t])
    a.set_xticks(x,keys,rotation=60,fontsize=7); a.set_ylabel(yl); a.set_title(f"({letra})",loc="left",fontweight="bold"); a.set_title(f"{tit}\nheat largest on {nh}/{len(keys)} dates",fontsize=8.5)
painel(ax[0],D,"nnd_sem","NND (cm)","Before lens correction","a")
painel(ax[1],D,"nnd_com","NND (cm)","After correction (CAM1, CAM3)","b")
painel(ax[2],B,"nnd_bl","NND (body lengths)","Body-length-normalized","c")
ax[0].legend(frameon=False,fontsize=7)
lo=min(ax[0].get_ylim()[0],ax[1].get_ylim()[0]); hi=max(ax[0].get_ylim()[1],ax[1].get_ylim()[1]); ax[0].set_ylim(lo,hi); ax[1].set_ylim(lo,hi)
for cam in (1,2,3):
    v=D[D.box==cam].razao; ax[3].plot(np.full(len(v),cam)+np.linspace(-.12,.12,len(v)),v,"o",color="0.3",ms=4)
ax[3].axhline(1,color="0.6",lw=.8,ls="--"); ax[3].set_xticks([1,2,3],["CAM1","CAM2\n(uncorrected)","CAM3"],fontsize=7.5)
ax[3].set_ylabel("Corrected / uncorrected NND"); ax[3].set_title("(d)",loc="left",fontweight="bold"); ax[3].set_title("Correction factor",fontsize=8.5)
plt.tight_layout(); plt.savefig("figuras/fig_correcao_camera.png",dpi=250)
print(D.groupby("box").razao.agg(["min","max"]).round(3))
