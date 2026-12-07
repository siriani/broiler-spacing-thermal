"""Acrescenta à Table S3 (registros horários) o índice de temperatura e umidade de frangos (THI)
de Tao & Xin (2003): THI = 0,85·Tbs + 0,15·Tbu, com Tbu pela equação de Stull (2011).
Usa a temperatura média de cada hora (o primeiro número da célula "média (mín–máx)") e a UR média."""
import os, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
def tbu(T, RH):
    return (T*np.arctan(0.151977*(RH+8.313659)**0.5)+np.arctan(T+RH)-np.arctan(RH-1.676331)
            +0.00391838*RH**1.5*np.arctan(0.023101*RH)-4.686035)
p = "suplemento/Table_S3_hourly_logger.csv"
S = pd.read_csv(p, dtype=str)
for t in ["Cold", "TN", "Heat"]:
    T = S[f"{t} T (°C)"].str.extract(r"^([\d.]+)")[0].astype(float); U = S[f"{t} RH (%)"].astype(float)
    S[f"{t} THI"] = (0.85*T + 0.15*tbu(T, U)).round(1)
S.to_csv(p, index=False)
