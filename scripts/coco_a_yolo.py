"""
Convierte exportaciones COCO de Roboflow (polígonos y máscaras RLE) a YOLO de segmentación,
quedándose solo con las clases elegidas. Respeta la división train/valid/test de cada zip.

Uso (desde D:\\Baches):
    .venv\\Scripts\\python scripts\\coco_a_yolo.py coco_src/11-50_am coco_src/9-38_pm --destino ds_coco
"""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mu

CLASES = ["Paso_Cebras", "Tapa_Rejilla", "Tortuguitas", "pozo"]
ALIAS = {"paso_cebras": 0, "tapa_rejilla": 1, "tortuguitas": 2, "pozo": 3}


def a_texto(pts, w, h):
    return " ".join(f"{min(max(x / w, 0), 1):.6f} {min(max(y / h, 0), 1):.6f}" for x, y in pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("origenes", nargs="+")
    ap.add_argument("--destino", default="ds_coco")
    args = ap.parse_args()
    dest = Path(args.destino)
    shutil.rmtree(dest, ignore_errors=True)
    cuenta, salteadas = Counter(), Counter()
    for org in args.origenes:
        for split in ("train", "valid", "test"):
            j = Path(org, split, "_annotations.coco.json")
            if not j.exists():
                continue
            (dest / split / "images").mkdir(parents=True, exist_ok=True)
            (dest / split / "labels").mkdir(parents=True, exist_ok=True)
            d = json.load(open(j, encoding="utf-8"))
            cats = {c["id"]: ALIAS.get(c["name"].lower()) for c in d["categories"]}
            por_img = {}
            for a in d["annotations"]:
                por_img.setdefault(a["image_id"], []).append(a)
            for im in d["images"]:
                w, h = im["width"], im["height"]
                lineas = []
                for a in por_img.get(im["id"], []):
                    k = cats.get(a["category_id"])
                    if k is None:
                        salteadas["clase quitada"] += 1
                        continue
                    s = a.get("segmentation")
                    partes = []
                    if isinstance(s, dict):                                   # máscara RLE
                        rle = mu.frPyObjects(s, h, w) if isinstance(s["counts"], list) else s
                        m = mu.decode(rle).astype(np.uint8)
                        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        for c in cs:
                            if cv2.contourArea(c) < 0.00002 * w * h:
                                continue
                            c = cv2.approxPolyDP(c, 0.0015 * cv2.arcLength(c, True), True).reshape(-1, 2)
                            if len(c) >= 3:
                                partes.append(c.tolist())
                    elif s:
                        for p in s:
                            if len(p) >= 6:
                                partes.append(list(zip(p[0::2], p[1::2])))
                    if not partes:
                        salteadas["sin forma válida"] += 1
                        continue
                    for p in partes:
                        lineas.append(f"{k} {a_texto(p, w, h)}")
                        cuenta[split, CLASES[k]] += 1
                nombre = Path(im["file_name"]).stem
                shutil.copy2(Path(org, split, im["file_name"]), dest / split / "images" / (nombre + Path(im["file_name"]).suffix))
                (dest / split / "labels" / f"{nombre}.txt").write_text("\n".join(lineas) + ("\n" if lineas else ""))
    (dest / "data.yaml").write_text(
        f"path: {dest.resolve().as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\n\n"
        f"nc: {len(CLASES)}\nnames: {CLASES}\n")
    for k in sorted(cuenta):
        print(k, cuenta[k])
    print("salteadas:", dict(salteadas))


if __name__ == "__main__":
    main()
