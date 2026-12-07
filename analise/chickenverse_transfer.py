"""Transferência do modelo v1 (YOLO26m-seg) para o conjunto de teste do ChickenDet
(ChickenVerse; Amirivojdan et al., Zenodo 10.5281/zenodo.20672799; licença CC BY-NC-SA 4.0).

O teste são 250 imagens de um galpão comercial (granja F04) que não entra no treino do
ChickenVerse e não tem nenhuma relação com os dados do nosso modelo. Avaliação SEM ajuste
fino (zero-shot), em resposta ao R1.6.

Saídas em results/:
  (1) mAP de caixa e de máscara no protocolo COCO (pycocotools), para comparar com a
      referência do ChickenVerse (modelos treinados no próprio ChickenVerse);
  (2) ponto de operação do artigo (conf 0,25): precisão, recall, IoU médio das máscaras
      pareadas (IoU >= 0,5), erro de contagem por imagem e razão de área prevista/referência.

Uso (no container): python chickenverse_transfer.py <pesos.pt> <dir ChickenDet> <saida>
"""
import json, sys, time
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mu
from ultralytics import YOLO

W, ROOT, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
# O export do CVAT marca todas as 12.620 aves com iscrowd=1 (RLE não comprimido); para o COCOeval
# isso as tornaria regiões ignoradas. Cada anotação é uma ave, então usamos iscrowd=0.
_j = json.load(open(ROOT / "annotations/instances_Test.json"))
for _a in _j["annotations"]:
    _a["iscrowd"] = 0
json.dump(_j, open(OUT / "instances_Test_iscrowd0.json", "w"))
gt = COCO(str(OUT / "instances_Test_iscrowd0.json"))
cat = gt.getCatIds()[0]
model = YOLO(W)
res = {}

def predict(img_path, imgsz, conf):
    r = model.predict(str(img_path), imgsz=imgsz, conf=conf, iou=0.7, max_det=300,
                      retina_masks=True, verbose=False)[0]
    if r.masks is None:
        return []
    m = r.masks.data.cpu().numpy().astype(np.uint8)
    out = []
    for k in range(len(m)):
        rle = mu.encode(np.asfortranarray(m[k])); rle["counts"] = rle["counts"].decode()
        x1, y1, x2, y2 = r.boxes.xyxy[k].tolist()
        out.append(dict(segmentation=rle, bbox=[x1, y1, x2 - x1, y2 - y1],
                        score=float(r.boxes.conf[k]), area=float(m[k].sum())))
    return out

for imgsz in (1024, 1280, 640):
    t0 = time.time(); dets = []; op = []
    for info in gt.loadImgs(gt.getImgIds()):
        p = ROOT / "images/Test" / Path(info["file_name"]).name
        pr = predict(p, imgsz, 0.001)
        for d in pr:
            d.update(image_id=info["id"], category_id=cat)
        dets += pr
        # ponto de operação (conf 0,25), pareamento guloso por IoU de máscara
        pp = [d for d in pr if d["score"] >= 0.25]
        anns = gt.loadAnns(gt.getAnnIds(imgIds=info["id"]))
        g_rle = [gt.annToRLE(a) for a in anns]
        if pp and g_rle:
            iou = mu.iou([d["segmentation"] for d in pp], g_rle, [0] * len(g_rle))
            used_p, used_g, pairs = set(), set(), []
            for i, j in sorted(np.argwhere(iou >= 0.5).tolist(), key=lambda ij: -iou[ij[0], ij[1]]):
                if i in used_p or j in used_g:
                    continue
                used_p.add(i); used_g.add(j)
                pairs.append((iou[i, j], pp[i]["area"] / max(float(mu.area(g_rle[j])), 1)))
        else:
            pairs = []
        op.append(dict(n_gt=len(g_rle), n_pred=len(pp), tp=len(pairs),
                       iou=[a for a, _ in pairs], area_ratio=[b for _, b in pairs]))
    json.dump(dets, open(OUT / f"dets_{imgsz}.json", "w"))
    r = {}
    for t in ("bbox", "segm"):
        if not dets:
            r[t] = None; continue
        E = COCOeval(gt, gt.loadRes(str(OUT / f"dets_{imgsz}.json")), t)
        E.params.maxDets = [1, 10, 300]  # até ~100 aves por imagem
        E.evaluate(); E.accumulate()
        # summarize() do pycocotools fixa maxDets=100 no AP geral; calculamos com maxDets=300
        pr = E.eval["precision"][:, :, 0, :, 2]  # [IoU, recall, área, maxDets=300]
        ap = lambda x: float(np.mean(x[x > -1])) if (x > -1).any() else float("nan")
        r[t] = dict(mAP50_95=ap(pr[:, :, 0]), mAP50=ap(pr[0, :, 0]), mAP75=ap(pr[5, :, 0]),
                    mAP50_95_small=ap(pr[:, :, 1]), mAP50_95_medium=ap(pr[:, :, 2]), mAP50_95_large=ap(pr[:, :, 3]),
                    AR300=float(np.mean(E.eval["recall"][:, 0, 0, 2])))
    tp = sum(o["tp"] for o in op); ng = sum(o["n_gt"] for o in op); npd = sum(o["n_pred"] for o in op)
    ious = np.concatenate([o["iou"] for o in op if o["iou"]]) if tp else np.array([np.nan])
    ar = np.concatenate([o["area_ratio"] for o in op if o["area_ratio"]]) if tp else np.array([np.nan])
    ce = np.array([o["n_pred"] - o["n_gt"] for o in op])
    r["conf025"] = dict(precision=tp / max(npd, 1), recall=tp / max(ng, 1), n_gt=ng, n_pred=npd,
                        mean_iou_matched=float(np.nanmean(ious)), median_area_ratio=float(np.nanmedian(ar)),
                        count_err_mean=float(ce.mean()), count_abs_err_mean=float(np.abs(ce).mean()),
                        gt_per_image_mean=ng / len(op))
    r["seconds"] = time.time() - t0
    res[imgsz] = r
    print(imgsz, json.dumps(r, indent=1), flush=True)

json.dump(res, open(OUT / "chickenverse_transfer.json", "w"), indent=1)
