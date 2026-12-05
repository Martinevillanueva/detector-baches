"""
Entrena un modelo YOLO de segmentación con el dataset de Roboflow (ds_pozos/data.yaml).

Uso (desde D:\\Baches):
    .venv\\Scripts\\python scripts\\entrenar_seg.py
    .venv\\Scripts\\python scripts\\entrenar_seg.py --modelo yolo12s-seg.pt --nombre v12

Resultado: runs/segment/<nombre>/weights/best.pt
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(RAIZ / "ds_pozos" / "data.yaml"))
    ap.add_argument("--modelo", default="yolo11s-seg.pt")
    ap.add_argument("--epocas", type=int, default=100)
    ap.add_argument("--img", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--nombre", default="v11s")
    args = ap.parse_args()

    modelo = YOLO(args.modelo)
    modelo.train(
        data=args.data,
        epochs=args.epocas,
        imgsz=args.img,
        batch=args.batch,
        project=str(RAIZ / "runs" / "segment"),
        name=args.nombre,
        exist_ok=True,
        patience=30,
        workers=4,        # en Windows, muchos workers suelen colgar el dataloader
        fliplr=0.5,
        flipud=0.0,       # la calle nunca aparece dada vuelta
        degrees=0.0,
        seed=42,
        plots=True,
    )
    m = modelo.val(data=args.data, split="test")
    print(f"\nTEST  mascaras mAP50={m.seg.map50:.3f}  mAP50-95={m.seg.map:.3f}  "
          f"| recuadros mAP50={m.box.map50:.3f}")


if __name__ == "__main__":
    main()
