"""Figura nova (pedido R1.2 da revisão): como se mede o NND_BL num quadro. Quadros medianos de 40 d (L1; NND_BL do quadro igual à mediana do dia, entre 10 e 12 h), retificados ao
plano da cama; para cada ave: centróide, círculo de raio igual ao seu eixo maior (1 comprimento de corpo) e segmento até o
vizinho mais próximo, rotulado com d_i/l_i. Posições sem correção de distorção, como na variável primária."""
import json,glob,numpy as np,pandas as pd,cv2,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.spatial import cKDTree
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":7.5})
CAL=json.load(open("dados/calibracao_v1.json")); K=json.load(open("dados/cantos_cam2_por_lote.json")); S=3.0
T3=["frio","termoneutro","calor"]; LAB={"frio":"Cold","termoneutro":"TN","calor":"Heat"}; CT={"frio":"#2b6cb0","termoneutro":"#2f855a","calor":"#c53030"}
SEL=pd.read_csv("dados/quadros_figura_nnd/selecao.csv")
fig,axs=plt.subplots(1,3,figsize=(7.1,2.45)); fig.subplots_adjust(wspace=.05)
for ax,t in zip(axs,T3):
    r=SEL[SEL.trat==t].iloc[0]; cam=int(r.box); L,A=CAL[f"CAM{cam}"]["dim_cm"]; dst=np.float32([[0,0],[L,0],[L,A],[0,A]])
    H=cv2.getPerspectiveTransform(np.float32(K.get("rep1_2026-03-16",K["rep1"])),dst).astype(float) if cam==2 else np.array(CAL[f"CAM{cam}"]["H_img_para_cm"],float)
    im=cv2.imread(f"dados/quadros_figura_nnd/rep1_40_{t}_mediano.png"); Wp=cv2.warpPerspective(im,np.diag([S,S,1])@H,(int(L*S),int(A*S)))
    ax.imshow(cv2.cvtColor(Wp,cv2.COLOR_BGR2RGB),extent=(0,L,A,0),alpha=.8)
    d=pd.concat(pd.read_csv(x) for x in glob.glob(f"dados/medicao_v1/seg_todas_idades_v1_best/rep1_2026-03-16_CAM{cam}*.csv")); g=d[(d.video==r.video)&(d.quadro==r.quadro)]
    P=g[["x_cm","y_cm"]].to_numpy(float); ell=g.eixo_maior_cm.to_numpy(float); dd,ii=cKDTree(P).query(P,k=2); dn,jn=dd[:,1],ii[:,1]
    for k in range(len(P)):
        ax.add_patch(Circle(P[k],ell[k],fill=False,ec="white",lw=.6,ls=":",alpha=.9))
        ax.annotate("",xy=P[jn[k]],xytext=P[k],arrowprops=dict(arrowstyle="-|>",color=CT[t],lw=1.0,shrinkA=0,shrinkB=2,mutation_scale=6))
        ax.text(min(max(P[k,0]+2,2),L-16),min(max(P[k,1]-2,7),A-3),f"{dn[k]/ell[k]:.2f}",fontsize=5.2,color="white",fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12",fc=CT[t],ec="none",alpha=.85))
    ax.scatter(P[:,0],P[:,1],s=9,c="white",edgecolors="#1a202c",linewidths=.5,zorder=3)
    ax.set_xlim(0,L); ax.set_ylim(A,0); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color(CT[t]); sp.set_linewidth(2)
    ax.set_title(f"({'abc'[T3.index(t)]}) {LAB[t]}: NND$_{{BL}}$ = {(dn/ell).mean():.2f}",fontsize=7.2,color=CT[t],fontweight="bold",loc="left")
fig.savefig("figuras/fig_nnd_bl.png",dpi=300,bbox_inches="tight"); fig.savefig("figuras/fig_nnd_bl.pdf",bbox_inches="tight"); print("ok")
