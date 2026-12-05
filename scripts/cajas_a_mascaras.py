"""
Convierte etiquetas YOLO de recuadros (pozos del dataset IVCNZ) en máscaras de segmentación
usando SAM 2 con cada recuadro como guía, y las copia al dataset de segmentación.

Uso (desde D:\\Baches):
    .venv\\Scripts\\python scripts\\cajas_a_mascaras.py --origen dataset --destino ds_v3 --clase 3
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import SAM

SPLITS = {"train": "train", "val": "valid", "test": "test"}


def poligono(mascara, w, h):
    cont, _ = cv2.findContours(mascara.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cont:
        return None
    c = max(cont, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 0.002 * cv2.arcLength(c, True), True).reshape(-1, 2)
    if len(c) < 3:
        return None
    return " ".join(f"{x / w:.6f} {y / h:.6f}" for x, y in c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--origen", default="dataset")
    ap.add_argument("--destino", default="ds_v3")
    ap.add_argument("--clase", type=int, default=3, help="índice de 'pozo' en el dataset destino")
    ap.add_argument("--excluir", default="", help="archivo con nombres originales a saltear (uno por línea)")
    ap.add_argument("--sam", default="sam2.1_b.pt")
    args = ap.parse_args()

    excluir = set(Path(args.excluir).read_text().split()) if args.excluir else set()
    sam = SAM(args.sam)
    n_img = n_obj = n_caja = 0
    for so, sd in SPLITS.items():
        for img in sorted(Path(args.origen, "images", so).glob("*.jpg")):
            if img.stem.removeprefix("ivcnz_") in excluir:
                continue
            lab = Path(args.origen, "labels", so, img.stem + ".txt")
            filas = [l.split() for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
            im = cv2.imread(str(img)); h, w = im.shape[:2]
            cajas = [[(float(x) - float(bw) / 2) * w, (float(y) - float(bh) / 2) * h,
                      (float(x) + float(bw) / 2) * w, (float(y) + float(bh) / 2) * h]
                     for _, x, y, bw, bh in filas]
            lineas = []
            if cajas:
                r = sam(im, bboxes=cajas, verbose=False)[0]
                mascaras = r.masks.data.cpu().numpy() if r.masks is not None else []
                for caja, m in zip(cajas, mascaras):
                    x1, y1, x2, y2 = (int(round(v)) for v in caja)
                    recorte = np.zeros_like(m, dtype=bool)
                    recorte[max(y1, 0):y2, max(x1, 0):x2] = True
                    m = m.astype(bool) & recorte           # que la máscara no se salga del recuadro
                    area_caja = max((x2 - x1) * (y2 - y1), 1)
                    p = poligono(m, w, h) if m.sum() > 0.15 * area_caja else None
                    if p is None:                          # SAM falló: uso el recuadro como polígono
                        n_caja += 1
                        p = f"{x1/w:.6f} {y1/h:.6f} {x2/w:.6f} {y1/h:.6f} {x2/w:.6f} {y2/h:.6f} {x1/w:.6f} {y2/h:.6f}"
                    lineas.append(f"{args.clase} {p}")
                    n_obj += 1
            nombre = "iv_" + img.stem.removeprefix("ivcnz_")
            shutil.copy2(img, Path(args.destino, sd, "images", nombre + ".jpg"))
            Path(args.destino, sd, "labels", nombre + ".txt").write_text("\n".join(lineas) + ("\n" if lineas else ""))
            n_img += 1
    print(f"{n_img} imágenes, {n_obj} pozos convertidos ({n_caja} quedaron como recuadro porque SAM no los resolvió)")


if __name__ == "__main__":
    main()
