"""Tabela S3 (revisão Irenilza): curso horário de temperatura e UR do registrador (Elitech, 5 min) em cada compartimento
durante a sessão (08:00–16:00) de cada data de gravação. Complementa a Tabela 2 (médias nos quadros analisados).
O registrador grava em intervalos irregulares (5 min, e 2 min ou menos em parte das excursões de frio), então a média
de cada hora é ponderada pelo tempo: a série é interpolada linearmente num passo de 1 min. Mín–máx: leituras da hora.
Saída: suplemento/Table_S3_hourly_logger.csv"""
import glob, pandas as pd
P = "dados/registrador"
L = []
for f in glob.glob(f"{P}/Repetição */dl_rep*_camara*_*.csv"):
    rep, cam = f.split("dl_rep")[1].split("_camara"); d = pd.read_csv(f, sep=";", encoding="utf-8-sig")
    d.columns = ["t", "T", "UR"]; d["t"] = pd.to_datetime(d.t); d["lote"] = f"rep{rep}"; d["box"] = int(cam[0]); L.append(d)
R = pd.concat(L)


def media_tempo(lote, box, data, h, col):
    """Média ponderada pelo tempo na hora [h, h+1): interpolação linear das leituras num passo de 1 min."""
    x = R[(R.lote == lote) & (R.box == box) & (R.t.dt.strftime("%Y-%m-%d") == data)].groupby("t")[col].mean().sort_index()
    g = pd.date_range(f"{data} {h:02d}:00", periods=60, freq="1min")
    v = x.reindex(x.index.union(g)).interpolate(method="time", limit_area="inside").reindex(g)
    return v.mean() if v.notna().sum() >= 30 else float("nan")
J = pd.read_csv("analise/temperatura_janelas.csv")[["data", "lote", "idade", "box", "trat"]]
NM = {"frio": "Cold", "termoneutro": "TN", "calor": "Heat"}; BT = {"rep1": "L1", "rep2": "L2", "rep3": "L3"}
rows = []
for (data, lote, idade), g in J.groupby(["data", "lote", "idade"]):
    for h in range(8, 16):
        row = {"Age (d)": idade, "Batch": BT[lote], "Date": data, "Hour": f"{h:02d}:00–{h+1:02d}:00"}
        for _, c in g.iterrows():
            r = R[(R.lote == lote) & (R.box == c.box) & (R.t >= pd.Timestamp(f"{data} {h:02d}:00")) & (R.t < pd.Timestamp(f"{data} {h+1:02d}:00"))]
            t = NM[c.trat]
            row[f"{t} T (°C)"] = f"{media_tempo(lote, c.box, data, h, 'T'):.1f} ({r['T'].min():.1f}–{r['T'].max():.1f})" if len(r) else "–"
            row[f"{t} RH (%)"] = f"{media_tempo(lote, c.box, data, h, 'UR'):.0f}" if len(r) else "–"
        rows.append(row)
cols = ["Age (d)", "Batch", "Date", "Hour"] + [f"{t} {v}" for t in ("Cold", "TN", "Heat") for v in ("T (°C)", "RH (%)")]
O = pd.DataFrame(rows)[cols].sort_values(["Age (d)", "Batch", "Hour"]); O.to_csv("suplemento/Table_S3_hourly_logger.csv", index=False)
print(O.head(10).to_string(index=False)); print(len(O), "linhas; células vazias:", (O == "–").sum().sum())
