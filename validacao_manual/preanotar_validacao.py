"""Validação manual das distâncias (revisão Irenilza, item 5): extrai os 84 quadros sorteados
(analise/amostra_anotacao.csv, semente 2029) e pré-anota com o modelo v1 nas mesmas condições da medição
(imgsz 1024, conf 0,25, retina_masks) -> COCO 1.0 para o CVAT.
Nomes cegos (v001.jpg...) em ordem aleatória (semente 2030), para o anotador não ver tratamento, câmera nem se o
quadro foi retido ou excluído; a chave fica em chave_validacao.csv (não abrir antes de terminar a revisão).
Roda no Spark, container sam3_unrest (/w = ~/jobs/unrest_videos):
  docker exec -w /w/artigo2/validacao sam3_unrest python preanotar_validacao.py"""
import os, json, zipfile, cv2, numpy as np, pandas as pd
from ultralytics import YOLO
V = "/w/data/videos"; MOD = "/w/medicao/seg_todas_idades_v1_best.pt"
A = pd.read_csv("amostra_anotacao.csv").sample(frac=1, random_state=2030).reset_index(drop=True)
m = YOLO(MOD); os.makedirs("imagens", exist_ok=True); os.makedirs("ann/annotations", exist_ok=True)
coco = dict(images=[], annotations=[], categories=[dict(id=1, name="ave")]); aid = 0; chave = []
for k, r in A.iterrows():
    nome = f"v{k+1:03d}.jpg"; caminho = f"{V}/{r.lote}/{r.data}/{r.video}"
    assert os.path.exists(caminho), caminho
    cap = cv2.VideoCapture(caminho); cap.set(1, int(r.quadro)); ok, im = cap.read(); cap.release()
    assert ok, (caminho, r.quadro)
    cv2.imwrite(f"imagens/{nome}", im, [cv2.IMWRITE_JPEG_QUALITY, 95]); h, w = im.shape[:2]
    res = m.predict(im, imgsz=1024, conf=0.25, verbose=False, retina_masks=True)[0]
    coco["images"].append(dict(id=k+1, file_name=nome, width=w, height=h)); n = 0
    if res.masks is not None:
        for mk in res.masks.data.cpu().numpy():
            cs, _ = cv2.findContours((mk > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cs: continue
            c = max(cs, key=cv2.contourArea); c = cv2.approxPolyDP(c, 1.0, True)
            if len(c) < 3: continue
            x, y, bw, bh = cv2.boundingRect(c); aid += 1; n += 1
            coco["annotations"].append(dict(id=aid, image_id=k+1, category_id=1, segmentation=[c.reshape(-1).astype(float).tolist()],
                                            bbox=[x, y, bw, bh], area=float(cv2.contourArea(c)), iscrowd=0))
    chave.append({**r.to_dict(), "imagem": nome, "n_preanotado": n})
json.dump(coco, open("ann/annotations/instances_default.json", "w"))
pd.DataFrame(chave).to_csv("chave_validacao.csv", index=False)
with zipfile.ZipFile("imagens.zip", "w") as z:
    for f in sorted(os.listdir("imagens")): z.write(f"imagens/{f}", f)
with zipfile.ZipFile("preanotacao_coco.zip", "w") as z: z.write("ann/annotations/instances_default.json", "annotations/instances_default.json")
C = pd.DataFrame(chave); print("quadros", len(C), "| máscaras", aid); print(C.groupby("set").n_preanotado.value_counts().sort_index().to_string())
