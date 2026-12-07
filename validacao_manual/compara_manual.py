"""Compara as medidas da anotação manual (CVAT, revisada pelo Allan) com as automáticas do v1, nos 84 quadros.
Mesma geometria da medição (medir_videos.py): polígono -> máscara -> contorno (CHAIN_APPROX_NONE) -> homografia ->
centróide (média do contorno em cm) e eixo maior (cv2.fitEllipse). CAM2 com os cantos do período (cantos_cam2_por_lote.json).
Automático = valores gravados pela medição (dados/medicao_v1/seg_todas_idades_v1_best) para o mesmo vídeo e quadro.
Saída: validacao_manual/resultado_validacao.txt e por_quadro.csv"""
import json, glob, numpy as np, pandas as pd, cv2
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
A2 = "."; VD = "validacao_manual"  # rodar da raiz do repositório
CAL = json.load(open(f"{A2}/dados/calibracao_v1.json")); K = json.load(open(f"{A2}/dados/cantos_cam2_por_lote.json"))
J = json.load(open(f"{VD}/revisado_cvat.json")); CH = pd.read_csv(f"{VD}/chave_validacao.csv")
fr = {i: f["name"] for i, f in enumerate(J["meta"]["frames"])}
def Hm(lote, data, cam):
    L, A = CAL[f"CAM{cam}"]["dim_cm"]; dst = np.float32([[0, 0], [L, 0], [L, A], [0, A]])
    if cam == 2: return cv2.getPerspectiveTransform(np.float32(K.get(f"{lote}_{data}", K[lote])), dst)
    return np.array(CAL[f"CAM{cam}"]["H_img_para_cm"], float)
def medir(polys, H, wh):
    out = []
    for pts in polys:
        mk = np.zeros((wh[1], wh[0]), np.uint8); cv2.fillPoly(mk, [np.round(np.array(pts).reshape(-1, 2)).astype(np.int32)], 1)
        cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs: continue
        ct = max(cs, key=cv2.contourArea).reshape(-1, 1, 2).astype(np.float32); cm = cv2.perspectiveTransform(ct, H).reshape(-1, 2)
        (_, _), (a1, a2), _ = cv2.fitEllipse(cm.astype(np.float32)); out.append((*cm.mean(0), max(a1, a2)))
    return np.array(out)
def nnd(B):
    if len(B) < 2: return np.nan, np.nan
    d, _ = cKDTree(B[:, :2]).query(B[:, :2], k=2); return d[:, 1].mean(), (d[:, 1] / B[:, 2]).mean()
seg = {}
def auto(r):
    k = (r.lote, r.data, r.box)
    if k not in seg: seg[k] = pd.concat(pd.read_csv(f) for f in glob.glob(f"{A2}/dados/medicao_v1/seg_todas_idades_v1_best/{r.lote}_{r.data}_CAM{r.box}_*.csv"))
    g = seg[k]; g = g[(g.video == r.video) & (g.quadro == r.quadro)]
    return g[["x_cm", "y_cm", "eixo_maior_cm"]].to_numpy(float)
shapes = {}
for s in J["ann"]["shapes"]: shapes.setdefault(fr[s["frame"]], []).append(s["points"])
rows = []; pares = []
for _, r in CH.iterrows():
    cam = int(r.box); wh = CAL[f"CAM{cam}"]["res"]; H = Hm(r.lote, r.data, cam)
    M = medir(shapes.get(r.imagem, []), H, wh); Au = auto(r)
    nm, nmb = nnd(M); na, nab = nnd(Au)
    rows.append(dict(imagem=r.imagem, lote=r.lote, data=r.data, idade=r.idade_d, box=cam, trat=r.tratamento, set=r.set,
                     n_auto=len(Au), n_manual=len(M), nnd_auto=na, nnd_manual=nm, nndbl_auto=nab, nndbl_manual=nmb))
    if len(M) and len(Au):
        D = np.linalg.norm(M[:, None, :2] - Au[None, :, :2], axis=2); i, j = linear_sum_assignment(D)
        for a, b in zip(i, j):
            if D[a, b] < 15: pares.append(dict(set=r.set, trat=r.tratamento, cam=cam, idade=r.idade_d, dcent=D[a, b], eixo_m=M[a, 2], eixo_a=Au[b, 2]))
R = pd.DataFrame(rows); Pp = pd.DataFrame(pares); R.to_csv(f"{VD}/por_quadro.csv", index=False)
out = []; P = lambda *a: out.append(" ".join(str(x) for x in a))
P("Contagem manual (verdadeira) por tipo de quadro:"); P(pd.crosstab(R.set, R.n_manual).to_string())
P("\nContagem automática × manual:"); P(pd.crosstab([R.set, R.n_auto], R.n_manual).to_string())
ret = R[R.set == "retained"]; ok = ret[ret.n_manual == 10]
e = ok.nndbl_auto - ok.nndbl_manual; ec = ok.nnd_auto - ok.nnd_manual
P(f"\nRetidos com 10 aves de fato: {len(ok)}/{len(ret)}")
P(f"NND_BL auto − manual (retidos): média {e.mean():+.4f}, mediana {e.median():+.4f}, DP {e.std():.4f}, |erro| máx {e.abs().max():.4f}; relativo médio {(e/ok.nndbl_manual).mean()*100:+.2f}%")
P(f"NND cm auto − manual (retidos): média {ec.mean():+.2f} cm, DP {ec.std():.2f}, máx |{ec.abs().max():.2f}|")
P("Erro NND_BL por tratamento (média):", (ok.assign(e=e).groupby("trat").e.mean().round(4).to_dict()))
P(f"Concordância (Lin/Pearson) NND_BL: r = {np.corrcoef(ok.nndbl_auto, ok.nndbl_manual)[0,1]:.4f}")
P(f"\nPares ave manual–automática (centróide < 15 cm): {len(Pp)}; erro de centróide mediana {Pp.dcent.median():.2f} cm (P95 {Pp.dcent.quantile(.95):.2f}); eixo maior auto/manual mediana {(Pp.eixo_a/Pp.eixo_m).median():.3f}")
P("Eixo maior auto/manual por câmera:", (Pp.assign(r=Pp.eixo_a/Pp.eixo_m).groupby("cam").r.median().round(3).to_dict()))
exc = R[(R.set == "excluded") & (R.n_manual == 10)]
P(f"\nExcluídos com 10 aves na anotação manual: {len(exc)}/{(R.set=='excluded').sum()}")
cmp = []
for (l, d, b), g in R[R.n_manual == 10].groupby(["lote", "data", "box"]):
    a = g[g.set == "retained"].nndbl_manual; x = g[g.set == "excluded"].nndbl_manual
    if len(a) and len(x): cmp.append(dict(trat=g.trat.iloc[0], dif=x.mean() - a.mean()))
C = pd.DataFrame(cmp)
P(f"NND_BL manual: excluído − retido, no mesmo compartimento-data ({len(C)} pares): média {C.dif.mean():+.4f}, mediana {C.dif.median():+.4f}; negativo em {(C.dif<0).sum()}/{len(C)}")
P("Por tratamento:", C.groupby("trat").dif.agg(["mean", "count"]).round(4).to_dict("index"))
open(f"{VD}/resultado_validacao.txt", "w").write("\n".join(out)); print("\n".join(out))
