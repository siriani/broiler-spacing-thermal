"""Análises pedidas pelos revisores (Animals, animals-4772215, rodada 1, 07/12/2026). Saída: analise/revisao_r1.txt.
A  limiar da zona do bebedouro (R3): 20–50 cm e raio em comprimentos de corpo
B  viés de seleção da regra das 10 aves corrigido com a validação manual (R2.7, R3)
C  eixo maior × distância ao centro da cama (R2.8) e normalizações alternativas: comprimento comum por data e
   comprimento alométrico pelo peso (k·W^(1/3)), com distância bruta e corrigida de distorção (R2.8, R3.5)
D  paralaxe: centróides na altura do dorso, não na cama (R2.10)
E  ITU de frangos (Tao & Xin 2003) a partir da Tabela 2 (R2.5)
Todos os testes: mesmos 216 rearranjos por lote da análise principal (6^3), unilaterais na direção indicada."""
import glob, itertools, os, numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
out=[]; P=lambda *a: (print(*a), out.append(" ".join(str(x) for x in a)))
T3=["frio","termoneutro","calor"]
src=open("analise/explora_espacamento.py").read(); ns={}; exec(src[:src.index("rows=[]")],ns); corretor=ns["corretor"]; CAL=ns["CAL"]

def alocacoes(B):
    bx=B.groupby(["lote","box"]).trat.first(); lotes=sorted(B.lote.unique()); al=[]
    for perms in itertools.product(list(itertools.permutations(T3)),repeat=len(lotes)):
        a={}
        for l,p in zip(lotes,perms):
            for b,t in zip(sorted(bx[l].index),p): a[(l,b)]=t
        al.append(a)
    return bx.to_dict(),al
def testa(B,col,alvo="frio",sinal=-1):
    """alvo frio: menor (sinal −1); alvo calor: maior (sinal +1). Retorna ordem obs, p ordem, dif média obs, p dif."""
    obs,al=alocacoes(B)
    def st(a):
        Y=B.assign(t2=[a[(l,b)] for l,b in zip(B.lote,B.box)]); L=Y.groupby(["lote","t2"])[col].mean().unstack()
        o=((L.idxmin(axis=1) if sinal<0 else L.idxmax(axis=1))==alvo).sum()
        V=Y.pivot_table(index="data",columns="t2",values=col); return o,(V[alvo]-V["termoneutro"]).mean()
    o,d=st(obs); v=np.array([st(a) for a in al])
    return o,(v[:,0]>=o).mean(),d,((v[:,1]*sinal)>=d*sinal).mean()
def resumo(B,col,nome):
    a=testa(B,col,"frio",-1); b=testa(B,col,"calor",+1)
    P(f"{nome}: frio menor {a[0]}/3 (p={a[1]:.3f}), frio−TN {a[2]:+.3f} (p={a[3]:.3f}); calor maior {b[0]}/3 (p={b[1]:.3f}), calor−TN {b[2]:+.3f} (p={b[3]:.3f})")

S5=[]
def reg(B,col,nome):
    """Linha das Tabelas S5a/S5b: médias por lote, ordenações, razões e p dos testes."""
    L=B.groupby(["lote","trat"])[col].mean().unstack(); W=B.pivot_table(index="data",columns="trat",values=col)
    a=testa(B,col,"frio",-1); b=testa(B,col,"calor",+1)
    S5.append(dict(analise=nome,**{f"{l}_{t}":round(L.loc[l,t],3) for l in L.index for t in T3},
        frio_menor=f"{a[0]}/3",calor_maior=f"{b[0]}/3",razao_frio=round((W.frio/W.termoneutro).mean(),3),razao_calor=round((W.calor/W.termoneutro).mean(),3),
        p_ordem_frio=round(a[1],3),p_dif_frio=round(a[3],3),dif_frio=round(a[2],3),p_ordem_calor=round(b[1],3),p_dif_calor=round(b[3],3),dif_calor=round(b[2],3)))

# ---------- dados por ave (quadros com exatamente 10 detecções)
D=[]
for f in sorted(glob.glob("dados/medicao_v1/seg_todas_idades_v1_best/rep*.csv")):
    d=pd.read_csv(f)
    if d.empty: continue
    D.append(d[d.n_aves_quadro==10])
D=pd.concat(D).reset_index(drop=True); D["trat"]=D.tratamento; D["box"]=D.box.astype(int)
key=["lote","data","box","trat","video","quadro"]
# NND por ave (posições sem correção, como na variável primária)
nn=[]
for _,g in D.groupby(key,sort=False):
    X=g[["x_cm","y_cm"]].to_numpy(float); nn.append(pd.Series(cKDTree(X).query(X,k=2)[0][:,1],index=g.index))
D["nnd"]=pd.concat(nn)
def caixa(D,col):
    Q=D.groupby(key)[col].mean().reset_index(); B=Q.groupby(["lote","data","box","trat"])[col].median().reset_index()
    return B
D["r_bl"]=D.nnd/D.eixo_maior_cm
B0=caixa(D,"r_bl"); ref=pd.read_csv("analise/padroes_box_data.csv")
chk=B0.merge(ref[["data","box","nnd_bl"]],on=["data","box"]); P(f"Reprodução da variável primária: |dif| máx = {(chk.r_bl-chk.nnd_bl).abs().max():.4f} BL")
P("\n== Principal (reproduzido)"); resumo(B0,"r_bl","NND_BL")

# ---------- A. limiar do bebedouro
P("\n== A. Zona do bebedouro: limiar (centro do bebedouro a ≤ r cm; posições corrigidas CAM1/CAM3)")
E=pd.read_csv("dados/equipamentos_por_data.csv"); rng=np.random.default_rng(1)
Zs=[]
for (l,dt,bx,tr),g in D.groupby(["lote","data","box","trat"]):
    Pc=corretor(bx)(g[["x_cm","y_cm"]].to_numpy(float)); L,A=CAL[f"CAM{bx}"]["dim_cm"]
    U=np.c_[rng.uniform(0,L,50000),rng.uniform(0,A,50000)]; ax=g.eixo_maior_cm.median()
    for tipo in ["bebedouro","comedouro"]:
        Q=E[(E.lote==l)&(E.data==dt)&(E.box==bx)&(E.tipo==tipo)][["x_cm","y_cm"]].to_numpy(float)
        dd=np.linalg.norm(Pc[:,None]-Q[None],axis=2).min(1); du=np.linalg.norm(U[:,None]-Q[None],axis=2).min(1)
        for r in [20,25,30,40,50,"1BL","2BL"]:
            rr=(10 if tipo=="bebedouro" else 15)+ax*int(r[0]) if isinstance(r,str) else r   # em BL: borda do prato (raio 10 cm bebedouro, 15 cm comedouro) + 1 ou 2 eixos maiores
            Zs.append(dict(lote=l,data=dt,box=bx,trat=tr,tipo=tipo,r=str(r),pct=100*(dd<=rr).mean(),esp=100*(du<=rr).mean()))
Z=pd.DataFrame(Zs); Z["idx"]=Z.pct/Z.esp; S7=[]
for tipo in ["bebedouro","comedouro"]:
    for r in ["20","25","30","40","50","1BL","2BL"]:
        S=Z[(Z.tipo==tipo)&(Z.r==r)]; m=S.groupby("trat").pct.mean(); o,po,dif,pd_=testa(S,"pct","calor",+1); oi,poi,difi,pdi=testa(S,"idx","calor",+1)
        S7.append({"Zone":{"bebedouro":"Drinker","comedouro":"Feeder"}[tipo],"Radius":r.replace("BL"," body length(s) beyond pan edge") if "BL" in r else r+" cm",
                   "Cold (%)":round(m.frio,1),"TN (%)":round(m.termoneutro,1),"Heat (%)":round(m.calor,1),"Expected (%)":round(S.esp.mean(),1),
                   "Heat largest (batches)":f"{o}/3","p (ranking)":round(po,3),"Heat − TN (pp)":round(dif,1),"p (mean difference)":round(pd_,3),
                   "Index heat − TN":round(difi,2),"p (index)":round(pdi,3)})
        P(f"{tipo:10s} r={r:>4}: % frio {m.frio:.1f}, TN {m.termoneutro:.1f}, calor {m.calor:.1f} (esperado {S.esp.mean():.1f}); calor maior {o}/3 p={po:.3f}; calor−TN {dif:+.1f} pp p={pd_:.3f}; índice calor−TN {difi:+.2f} p={pdi:.3f}")
Z.round(3).to_csv("analise/revisao_r1_zonas_limiar.csv",index=False); pd.DataFrame(S7).to_csv("suplemento/Table_S7_zone_radius.csv",index=False)

# ---------- B. viés de seleção (principal: viés comum; por tratamento só como limite; incerteza por bootstrap dos pares)
P("\n== B. Correção do viés da regra das 10 aves pela validação manual")
M=pd.read_csv("validacao_manual/por_quadro.csv"); M["data"]=M.data.astype(str)
R=M[M.set=="retained"].groupby(["data","box"]).nndbl_manual.mean(); X=M[(M.set=="excluded")&(M.n_manual==10)].groupby(["data","box","trat"]).nndbl_manual.mean()
V=X.reset_index().merge(R.reset_index().rename(columns={"nndbl_manual":"ret"}),on=["data","box"]); V["vies"]=V.nndbl_manual-V.ret
for t,g in [("todos",V)]+list(V.groupby("trat")):
    P(f"viés excluído − retido, {t}: média {g.vies.mean():+.4f} BL, EP {g.vies.std(ddof=1)/np.sqrt(len(g)):.4f}, negativo em {(g.vies<0).sum()}/{len(g)}")
from scipy.stats import binomtest
P(f"   sinal (todos, unilateral): p = {binomtest((V.vies<0).sum(),len(V),0.5,alternative='greater').pvalue:.3f}")
S2=pd.read_csv("suplemento/Table_S2_retention.csv").rename(columns={"Date":"data","Compartment":"box","Fraction with exactly 10":"ret"})
S2["data"]=S2.data.astype(str); S2["box"]=S2.box.astype(str).str.extract(r"(\d)")[0].astype(int)
Bb=B0.merge(S2[["data","box","ret"]],on=["data","box"]); assert len(Bb)==len(B0)==21, len(Bb)
P(f"retenção por compartimento-data: {Bb.ret.min():.2f}–{Bb.ret.max():.2f}")
def ajusta(vies_por_trat): return Bb.r_bl+(1-Bb.ret)*Bb.trat.map(vies_por_trat)
def contrastes(y):
    W=Bb.assign(y=y).pivot_table(index="data",columns="trat",values="y"); return (W.frio-W.termoneutro).mean(),(W.calor-W.termoneutro).mean()
vg=V.vies.mean(); vt=V.groupby("trat").vies.mean()
for nome,vv in [("viés comum",{t:vg for t in T3}),("viés por tratamento (limite)",vt.to_dict())]:
    Bb["adj"]=ajusta(vv); resumo(Bb,"adj",f"NND_BL corrigida, {nome}"); reg(Bb,"adj",nome)
    W=Bb.pivot_table(index="data",columns="trat",values="adj"); P(f"   razão média frio/TN {(W.frio/W.termoneutro).mean():.3f}, calor/TN {(W.calor/W.termoneutro).mean():.3f}; |correção| máx {(Bb.adj-Bb.r_bl).abs().max():.4f} BL, média por tratamento {(Bb.adj-Bb.r_bl).groupby(Bb.trat).mean().round(4).to_dict()}")
rb=np.random.default_rng(7); bs=[]
for _ in range(4000):
    vv={t:rb.choice(g.vies.values,len(g)).mean() for t,g in V.groupby("trat")}; bs.append(contrastes(ajusta(vv)))
bs=np.array(bs); P(f"   bootstrap dos pares (viés por tratamento): frio−TN IC95% {np.percentile(bs[:,0],2.5):+.3f} a {np.percentile(bs[:,0],97.5):+.3f}; calor−TN {np.percentile(bs[:,1],2.5):+.3f} a {np.percentile(bs[:,1],97.5):+.3f}")

# ---------- C. eixo maior × posição; normalizações alternativas e seu desempenho (R3.5)
P("\n== C. Eixo maior × distância ao centro da cama; normalizações alternativas")
D["rad"]=np.hypot(D.x_cm-D.box.map(lambda b:CAL[f'CAM{b}']['dim_cm'][0]/2),D.y_cm-D.box.map(lambda b:CAL[f'CAM{b}']['dim_cm'][1]/2))
sl=[]
for (dt,bx,tr),g in D.groupby(["data","box","trat"]):
    b1,b0=np.polyfit(g.rad,g.eixo_maior_cm,1); sl.append(dict(data=dt,box=bx,trat=tr,razao70=(b0+70*b1)/b0))
SL=pd.DataFrame(sl); P(f"eixo previsto a 70 cm do centro da cama / no centro: mediana {SL.razao70.median():.3f} (faixa {SL.razao70.min():.3f}–{SL.razao70.max():.3f}); por câmera {SL.groupby('box').razao70.median().round(3).to_dict()}")
P(f"distância média ao centro da cama por tratamento (cm): {D.groupby('trat').rad.mean().round(1).to_dict()}")
# (i) comprimento comum por data (mediana do eixo de todas as aves da data); (ii) alométrico pelo peso do compartimento: k·W^(1/3)
pes=pd.read_csv("dados/pesagens_peso_medio_por_ave.csv",sep=";",encoding="utf-8-sig"); pes["lote"]=pes.lote.str.replace("Lote ","rep"); pes=pes.rename(columns={"compartimento":"box"}).dropna(subset=["peso_medio_por_ave_kg"])
idade={(l,dt):a for l,dt,a in D[["lote","data","idade_d"]].drop_duplicates().itertuples(index=False)}
def peso(l,b,a):
    g=pes[(pes.lote==l)&(pes.box==b)].sort_values("idade_dias"); x=g.idade_dias.values; y=np.log(g.peso_medio_por_ave_kg.values)
    if a<=x.max(): return float(np.exp(np.interp(a,x,y)))
    # L3 sem pesagem após 28 d: extrapola com o crescimento médio de L1/L2 entre a última pesagem e a idade
    o=pes[pes.lote!=l]; f=[np.exp(np.interp(a,h.idade_dias,np.log(h.peso_medio_por_ave_kg))-np.interp(x.max(),h.idade_dias,np.log(h.peso_medio_por_ave_kg))) for _,h in o.groupby(["lote","box"])]
    return float(np.exp(y[-1])*np.mean(f))
Wt={(l,dt,b):peso(l,b,idade[(l,dt)]) for l,dt,b in D[["lote","data","box"]].drop_duplicates().itertuples(index=False)}
D["W"]=[Wt[k] for k in zip(D.lote,D.data,D.box)]; kk=D.eixo_maior_cm.median()/np.median(D.W**(1/3))
nc=[]
for bx,g0 in D.groupby("box"):
    cor=corretor(bx)
    for _,g in g0.groupby(key,sort=False):
        X=cor(g[["x_cm","y_cm"]].to_numpy(float)); nc.append(pd.Series(cKDTree(X).query(X,k=2)[0][:,1],index=g.index))
D["nnd_c"]=pd.concat(nc); D["r_alo_c"]=D.nnd_c/(kk*D.W**(1/3))
D["r_com"]=D.nnd/D.data.map(D.groupby("data").eixo_maior_cm.median()); D["r_alo"]=D.nnd/(kk*D.W**(1/3))
P(f"peso interpolado por compartimento-data (kg): {pd.Series(Wt).round(2).to_dict()}")
F=[]
for col,nome in [("r_bl","eixo da própria ave (principal)"),("r_com","comprimento comum por data"),("r_alo","comprimento alométrico pelo peso (k·W^1/3)"),("r_alo_c","alométrico, distância corrigida de distorção (CAM1/CAM3)")]:
    Bx=caixa(D,col); resumo(Bx,col,nome)
    if col in ("r_alo","r_alo_c"): reg(Bx,col,nome)
    W=Bx.pivot_table(index="data",columns="trat",values=col); P(f"   razão média frio/TN {(W.frio/W.termoneutro).mean():.3f}, calor/TN {(W.calor/W.termoneutro).mean():.3f}")
    Q=D.groupby(key)[col].mean().reset_index(); Q["k"]=Q.groupby(["data","box"]).cumcount()%2
    H2=Q.groupby(["data","box","k"])[col].median().unstack(); cv=Q.groupby(["data","box"])[col].agg(lambda x:x.std()/x.mean()).median()
    P(f"   desempenho: CV entre quadros (mediana dos compartimentos-data) {cv:.3f}; par×ímpar |dif| máx {(H2[0]-H2[1]).abs().max():.4f}; ρ(idade, valor) {spearmanr([idade[(l,dt)] for l,dt in zip(Bx.lote,Bx.data)],Bx[col])[0]:+.2f}")

# ---------- D. paralaxe
P("\n== D. Paralaxe (lente a 202 cm da cama; centróide na altura h do dorso)")
Hc=202.0
for h in [6,10,14,18]:
    k=Hc/(Hc-h); P(f"h={h:>2} cm: distâncias no plano do dorso ampliadas por {k:.3f} (+{100*(k-1):.1f}%); deslocamento a 70 cm do centro {70*(k-1):.1f} cm")
P("Uma ampliação uniforme afeta igualmente a distância ao vizinho e o eixo maior → cancela em NND_BL. Diferença de altura entre aves vizinhas (deitada × em pé):")
for h1,h2 in [(6,9),(12,18)]:
    d=(Hc/(Hc-h2)-Hc/(Hc-h1)); P(f"  {h1} × {h2} cm: diferença de escala {100*d:.1f}% → a 70 cm do centro, {70*d:.1f} cm de deslocamento relativo")

# ---------- E. ITU de frangos
P("\n== E. ITU de frangos (Tao & Xin 2003: 0,85·Tbs + 0,15·Tbu), médias da Tabela 2")
def tbu(T,RH):   # Stull (2011)
    return T*np.arctan(0.151977*(RH+8.313659)**0.5)+np.arctan(T+RH)-np.arctan(RH-1.676331)+0.00391838*RH**1.5*np.arctan(0.023101*RH)-4.686035
T2=[(8,"L3",24.2,65,28.6,57,31.7,50),(15,"L2",21.0,82,26.9,79,29.5,74),(20,"L1",18.9,71,23.3,81,27.1,90),(29,"L2",15.8,81,17.8,78,24.9,86),
    (36,"L3",15.2,79,21.3,84,24.2,80),(40,"L1",18.0,64,19.8,65,25.5,89),(40,"L2",16.2,62,19.8,79,25.3,92)]
for a,l,tc,uc,tn,un,th,uh in T2:
    f=lambda T,U:0.85*T+0.15*tbu(T,U); P(f"{a:>2} d {l}: ITU frio {f(tc,uc):.1f}, TN {f(tn,un):.1f}, calor {f(th,uh):.1f}")

pd.DataFrame(S5).to_csv("analise/revisao_r1_S5.csv",index=False)
open("analise/revisao_r1.txt","w").write("\n".join(out))
