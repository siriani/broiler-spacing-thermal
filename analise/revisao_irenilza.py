"""Análises pedidas na revisão da Irenilza (2026-11-27).
(8) simulação aleatória por compartimento-data, com comprimento corporal da data e excluindo comedouro e bebedouros;
(14) índice de ocupação do bebedouro normalizado pela área (observado/esperado), testes de aleatorização;
(1,9) Tabela 2 ampliada: mín–máx, temperatura recomendada Ross pelo peso, entalpia.
Saída: analise/revisao_irenilza.txt e analise/revisao_irenilza_sim.csv"""
import glob,json,itertools,numpy as np,pandas as pd
from scipy.spatial import cKDTree
out=[];P=lambda *a: out.append(" ".join(str(x) for x in a)); rng=np.random.default_rng(7)
CAL=json.load(open("dados/calibracao_v1.json"))
B=pd.read_csv("analise/box_data.csv"); EQ=pd.read_csv("dados/equipamentos_por_data.csv")
# comprimento médio (eixo maior) por compartimento-data, quadros com 10 aves
ax={}
for f in glob.glob("dados/medicao_v1/seg_todas_idades_v1_best/rep*.csv"):
    d=pd.read_csv(f)
    if d.empty: continue
    n=d.groupby("quadro").size(); d=d[d.quadro.isin(n[n==10].index)]
    if d.empty: continue
    k=(d.lote.iloc[0],str(d.data.iloc[0]),int(d.box.iloc[0])); ax.setdefault(k,[]).append(d.eixo_maior_cm.to_numpy(float))
ax={k:np.concatenate(v).mean() for k,v in ax.items()}
R_BEB,R_COM=10.0,15.0   # raio aproximado do prato (cm): bebedouro ~10 (zona de 30 cm ≈ 20 cm do prato); comedouro ~15
NS=1000; rows=[]
for _,r in B.iterrows():
    k=(r.lote,str(r.data),int(r.box)); L,A=CAL[f"CAM{int(r.box)}"]["dim_cm"]; a=ax[k]
    e=EQ[(EQ.lote==r.lote)&(EQ.data==r.data)&(EQ.box==r.box)]
    eq=[(x,y,R_BEB if t=="bebedouro" else R_COM) for x,y,t in zip(e.x_cm,e.y_cm,e.tipo)]
    def sim(excl,equip):
        v=[]
        for _ in range(NS):
            pts=[]
            while len(pts)<10:
                p=rng.uniform([0,0],[L,A])
                if equip and any(np.hypot(p[0]-x,p[1]-y)<rr for x,y,rr in eq): continue
                if all(np.hypot(*(p-q))>=excl for q in pts): pts.append(p)
            pts=np.array(pts); dd,_=cKDTree(pts).query(pts,k=2); v.append(dd[:,1].mean())
        return np.mean(v)
    s_old=sim(0,False); s_ex=sim(0.6*a,False); s_full=sim(0.6*a,True)
    rows.append(dict(lote=r.lote,idade=r.idade,data=r.data,box=r.box,trat=r.trat,ax=a,obs_cm=r.nnd,obs_bl=r.nnd_bl,
        aleat_cm=s_old,min_cm=s_ex,min_equip_cm=s_full,min_equip_bl=s_full/a,razao_obs_esp=r.nnd/s_full))
S=pd.DataFrame(rows); S.to_csv("analise/revisao_irenilza_sim.csv",index=False)
P("(8) Simulação por compartimento-data (1000 por compartimento-data), distância mínima 0,6 × eixo maior médio da data, excluindo discos do comedouro (15 cm) e bebedouros (10 cm):")
P(S[["idade","lote","trat","ax","obs_cm","aleat_cm","min_cm","min_equip_cm","obs_bl","min_equip_bl","razao_obs_esp"]].round(2).to_string(index=False))
P(f"   esperado com restrição e equipamentos: {S.min_equip_cm.min():.1f}–{S.min_equip_cm.max():.1f} cm ({S.min_equip_bl.min():.2f}–{S.min_equip_bl.max():.2f} comprimentos); sem restrição {S.aleat_cm.min():.1f}–{S.aleat_cm.max():.1f} cm")
P(f"   observado/esperado: {S.razao_obs_esp.min():.2f}–{S.razao_obs_esp.max():.2f}; abaixo de 1 em {(S.razao_obs_esp<1).sum()}/21")
P("   média do observado/esperado por tratamento:",S.groupby("trat").razao_obs_esp.mean().round(3).to_dict())
# (14) índice normalizado do bebedouro
R=pd.read_csv("suplemento/Table_S6_resources.csv"); R["ib"]=R["Drinker zone (%)"]/R["Drinker zone expected (%)"]; R["ic"]=R["Feeder zone (%)"]/R["Feeder zone expected (%)"]
lotes=sorted(R.Batch.unique()); comp={(l,c):R[(R.Batch==l)&(R.Compartment==c)].Treatment.iloc[0] for l in lotes for c in ("C1","C2","C3")}
def teste(col):
    M=R.pivot_table(index=["Batch","Date"],columns="Compartment",values=col)
    def stat(assign):  # assign: dict lote->perm of treatments to C1..C3
        lm={};df=[]
        for (l,dt),row in M.iterrows():
            t=dict(zip(("C1","C2","C3"),assign[l])); lm.setdefault(l,[]).append({t[c]:row[c] for c in t})
        rank=0
        for l,v in lm.items():
            m={tr:np.mean([x[tr] for x in v]) for tr in ("Cold","TN","Heat")}; rank+=max(m,key=m.get)=="Heat"
        dif=np.mean([x["Heat"]-x["TN"] for v in lm.values() for x in v])
        return rank,dif
    obs={l:[comp[(l,c)] for c in ("C1","C2","C3")] for l in lotes}; r0,d0=stat(obs)
    perms=list(itertools.permutations(["Cold","TN","Heat"])); rs=[];ds=[]
    for pp in itertools.product(perms,repeat=3):
        r,d=stat(dict(zip(lotes,pp))); rs.append(r); ds.append(d)
    rs,ds=np.array(rs),np.array(ds)
    lm=R.groupby(["Batch","Treatment"])[col].mean().unstack()[["Cold","TN","Heat"]]
    return r0,(rs>=r0).mean(),d0,(ds>=d0-1e-12).mean(),lm
for col,nome in (("ib","bebedouro"),("ic","comedouro")):
    r0,pr,d0,pd_,lm=teste(col)
    P(f"(14) índice {nome} (observado/esperado pela área): médias por lote\n{lm.round(2).to_string()}\n   médias: {lm.mean().round(2).to_dict()}; calor maior em {r0}/3 (p={pr:.3f}); calor−TN {d0:+.3f} (p unilateral={pd_:.3f})")
# (1,9) Tabela 2 ampliada
T=pd.read_csv("analise/temperatura_janelas.csv")
def h(T,UR,Pk=93.9):  # entalpia específica (kJ/kg ar seco), pressão local 93,9 kPa
    es=0.61078*np.exp(17.27*T/(T+237.3)); e=UR/100*es; w=0.622*e/(Pk-e); return 1.006*T+w*(2501+1.86*T)
T["h"]=h(T.T_janela,T.UR_janela); ross={8:27,15:25,20:24,29:20,36:20,40:20}  # Ross pela última pesagem antes da data (tn_ross)
T["ross"]=T.idade.map(ross)
P("(1,9) Tabela 2 ampliada:"); P(T[["idade","lote","trat","T_janela","T_min","T_max","UR_janela","h","ross"]].to_string(index=False))
open("analise/revisao_irenilza.txt","w").write("\n".join(out)); print("\n".join(out))
