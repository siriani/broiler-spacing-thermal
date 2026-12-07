"""Amostra estratificada para validação manual das distâncias (revisão Irenilza, item 5).
Por compartimento-data (21 estratos: tratamento × câmera × idade): 2 quadros retidos (exatamente 10 detecções) e 2 excluídos
(≠10 detecções), sorteados (semente 2029) com pelo menos 10 min entre quadros do mesmo estrato. Saída: analise/amostra_anotacao.csv
Anotar no CVAT: centróide (ponto) de cada ave visível + contagem verdadeira; comparar NND e NND_BL manual × automático."""
import glob,numpy as np,pandas as pd
rng=np.random.default_rng(2029); rows=[]
for f in glob.glob("dados/medicao_v1/seg_todas_idades_v1_best/rep*.csv"):
    d=pd.read_csv(f,usecols=["lote","data","idade_d","box","tratamento","video","quadro","t_s","n_aves_quadro"]).drop_duplicates(["video","quadro"])
    rows.append(d)
Q=pd.concat(rows); out=[]
for k,g in Q.groupby(["lote","data","box"]):
    for tipo,sub in (("retained",g[g.n_aves_quadro==10]),("excluded",g[g.n_aves_quadro!=10])):
        sub=sub.sample(frac=1,random_state=int(rng.integers(1e9))); pick=[]
        for _,r in sub.iterrows():
            tabs=r.t_s  # t_s é relativo ao vídeo; afastamento só vale dentro do mesmo vídeo
            if all(not(p.video==r.video and abs(p.t_s-r.t_s)<600) for p in pick): pick.append(r)
            if len(pick)==2: break
        for p in pick: out.append({**p.to_dict(),"set":tipo})
A=pd.DataFrame(out); A.to_csv("analise/amostra_anotacao.csv",index=False)
print(len(A),"quadros;",A.groupby(["set"]).size().to_dict(),"; por tratamento",A.groupby("tratamento").size().to_dict())
print("excluídos por n detectado:",A[A.set=="excluded"].n_aves_quadro.value_counts().sort_index().to_dict())
