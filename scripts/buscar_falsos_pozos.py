r"""
Recorre un video con el modelo y guarda los cuadros donde detecta pozos,
para revisarlos a ojo: los que son falsos se usan como ejemplos negativos.

Uso (desde D:\Baches):
    .venv\Scripts\python scripts\buscar_falsos_pozos.py video\video_baches.mp4 --pesos runs\segment\coco_11s\weights\best.pt
"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--pesos", required=True)
ap.add_argument("--cada", type=int, default=15, help="analizar 1 de cada N cuadros")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--salida", default="minado_pozos")
a = ap.parse_args()
out = Path(a.salida); (out / "crudos").mkdir(parents=True, exist_ok=True); (out / "marcados").mkdir(exist_ok=True)
m = YOLO(a.pesos)
pozo = [k for k, v in m.names.items() if v == "pozo"]
cap = cv2.VideoCapture(a.video); i = n = 0
while True:
    ok = cap.grab()
    if not ok:
        break
    if i % a.cada == 0:
        _, img = cap.retrieve()
        r = m.predict(img, conf=a.conf, classes=pozo, verbose=False)[0]
        if len(r.boxes):
            nombre = f"vid_{i:06d}"
            cv2.imwrite(str(out / "crudos" / f"{nombre}.jpg"), img)
            cv2.imwrite(str(out / "marcados" / f"{nombre}.jpg"), cv2.resize(r.plot(), (640, 360)))
            n += 1
    i += 1
print(f"{n} cuadros con pozos detectados de {i // a.cada} analizados")
