r"""
Usa un modelo entrenado para encontrar posibles errores de etiquetado:
  - FALTA: el modelo ve un pozo o una senda que nadie marcó.
  - DUDOSA: hay un pozo o una senda marcada donde el modelo no ve nada.
Guarda los candidatos (con su polígono) en candidatos.json y hojas para revisarlos a ojo.

Uso (desde D:\Baches):
    .venv\Scripts\python scripts\proponer_etiquetas.py ds_comb --pesos modelos\pozos_v4.pt
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("dataset")
ap.add_argument("--pesos", required=True)
ap.add_argument("--clases", nargs="+", default=["pozo", "Paso_Cebras"])
ap.add_argument("--conf", type=float, default=0.4)
ap.add_argument("--salida", default="revision")
a = ap.parse_args()
m = YOLO(a.pesos)
ids = {v: k for k, v in m.names.items()}
quiero = {ids[c] for c in a.clases}
out = Path(a.salida); out.mkdir(exist_ok=True)
cands = []
SALTEAR = ("dnit_", "iv_", "neg_", "vneg_", "mlyneg_")
for img in sorted(Path(a.dataset).glob("*/images/*")):
    if img.name.startswith(SALTEAR):
        continue
    lab = img.parent.parent / "labels" / (img.stem + ".txt")
    im = cv2.imread(str(img)); h, w = im.shape[:2]
    gt = []
    for l in (lab.read_text().splitlines() if lab.exists() else []):
        v = l.split()
        if v and int(v[0]) in quiero:
            p = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)
            mk = np.zeros((h, w), np.uint8); cv2.fillPoly(mk, [p], 1)
            gt.append((int(v[0]), mk.astype(bool), p))
    r = m.predict(im, conf=0.1, classes=list(quiero), retina_masks=True, verbose=False)[0]
    preds = []
    if r.masks is not None:
        for mk, c, cf in zip(r.masks.data.cpu().numpy() > 0.5, r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            preds.append((int(c), mk, cf))
    for c, mk, cf in preds:                                  # el modelo ve algo que no está marcado
        if cf < a.conf:
            continue
        solap = max([(mk & g).sum() / max(mk.sum(), 1) for k, g, _ in gt if k == c] + [0])
        if solap < 0.2:
            cs, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cmax = max(cs, key=cv2.contourArea)
            pol = cv2.approxPolyDP(cmax, 0.002 * cv2.arcLength(cmax, True), True).reshape(-1, 2)
            if len(pol) >= 3 and cv2.contourArea(cmax) > 0.0005 * w * h:
                cands.append({"tipo": "FALTA", "img": str(img), "clase": c, "conf": round(cf, 2),
                              "pol": (pol / [w, h]).round(6).tolist()})
    for k, g, p in gt:                                       # está marcado pero el modelo no lo ve
        vis = max([(mk & g).sum() / max(g.sum(), 1) for c, mk, cf in preds if c == k] + [0])
        if vis < 0.05:
            cands.append({"tipo": "DUDOSA", "img": str(img), "clase": k, "conf": 0,
                          "pol": (p / [w, h]).round(6).tolist()})
json.dump(cands, open(out / "candidatos.json", "w"), indent=0)
from collections import Counter
print(Counter((c["tipo"], m.names[c["clase"]]) for c in cands))
