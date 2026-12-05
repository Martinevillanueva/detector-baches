r"""
Une las franjas sueltas de una senda peatonal (etiquetadas una por una) en un solo
polígono que cubre la senda entera. Trabaja sobre las etiquetas YOLO de segmentación.

Uso (desde D:\Baches):
    .venv\Scripts\python scripts\unir_franjas.py ds_comb            # modifica las etiquetas
    .venv\Scripts\python scripts\unir_franjas.py ds_comb --probar   # solo cuenta, no cambia nada
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

SENDA = 0
W = H = 2000        # lienzo de trabajo (las coordenadas son normalizadas)


def unir(polis, tol):
    lienzo = np.zeros((H, W), np.uint8)
    for p in polis:
        cv2.fillPoly(lienzo, [(np.array(p) * [W, H]).astype(np.int32)], 1)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (int(W * tol), max(3, int(H * tol / 6))))   # junta a los costados, casi nada hacia adelante
    cerrado = cv2.morphologyEx(lienzo, cv2.MORPH_CLOSE, k)
    n, et = cv2.connectedComponents(cerrado)
    salida = []
    for j in range(1, n):
        zona = (et == j).astype(np.uint8)
        cs, _ = cv2.findContours(zona, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        casco = cv2.convexHull(np.vstack(cs)).reshape(-1, 2)
        if len(casco) >= 3:
            salida.append(casco / [W, H])
    return salida


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--tol", type=float, default=0.08, help="distancia máxima entre franjas, a los costados (fracción del ancho)")
    ap.add_argument("--probar", action="store_true")
    args = ap.parse_args()
    fotos = cambiadas = antes = despues = 0
    for f in Path(args.dataset).glob("*/labels/*.txt"):
        filas = [l.split() for l in f.read_text().splitlines() if l.strip()]
        sendas = [np.array(l[1:], float).reshape(-1, 2) for l in filas if int(l[0]) == SENDA]
        if not sendas:
            continue
        fotos += 1
        if len(sendas) < 2:
            continue
        nuevas = unir(sendas, args.tol)
        if len(nuevas) == len(sendas):
            continue
        cambiadas += 1; antes += len(sendas); despues += len(nuevas)
        if not args.probar:
            otras = [" ".join(l) for l in filas if int(l[0]) != SENDA]
            lineas = otras + [f"{SENDA} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in p) for p in nuevas]
            f.write_text("\n".join(lineas) + "\n")
    print(f"{fotos} fotos con sendas; {cambiadas} tenían franjas sueltas: {antes} pedazos -> {despues} sendas")


if __name__ == "__main__":
    main()
