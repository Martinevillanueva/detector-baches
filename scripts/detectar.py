"""
Prueba el modelo entrenado sobre una foto, una carpeta de fotos, un video o la cámara.
Muestra las máscaras en pantalla y guarda el resultado en resultados/.

Mejoras respecto de la versión anterior:
  - Une los pedazos de una misma senda peatonal (franjas sueltas) en una sola detección.
  - Recorta el cielo (arriba) y, si se pide, una franja de abajo (capó, texto sobreimpreso)
    antes de detectar: ahí nunca hay pozos ni sendas y solo generan falsos positivos.
  - Permite detectar a mayor tamaño (--img 960) para objetos lejanos.
  - Pozos: exige más confianza (--conf-pozo) y, en videos, que el pozo aparezca en el mismo
    lugar en al menos 2 de los últimos 3 cuadros (--confirmar). Lo que aparece un solo
    cuadro (sombras, manchas, reflejos) se descarta.
  - Busca pozos, rejillas y tortuguitas solo dentro de la calle: un trapecio fijo delante del
    auto (--zona-horizonte, --zona-ancho) más la calle que marca el modelo modelos/calle.pt.
    Las sendas no se filtran. Activo en videos y cámara; en fotos sueltas hay que pedirlo con
    --zona, porque depende de dónde está puesta la cámara. --sin-zona lo desactiva.

Uso (desde D:\\Baches):
    .venv\\Scripts\\python scripts\\detectar.py foto.jpg
    .venv\\Scripts\\python scripts\\detectar.py carpeta_con_fotos
    .venv\\Scripts\\python scripts\\detectar.py video.mp4 --cada 3
    .venv\\Scripts\\python scripts\\detectar.py video.mp4 --cada 3 --abajo 0.1 --img 960
    .venv\\Scripts\\python scripts\\detectar.py 0                  # webcam / cámara USB
    .venv\\Scripts\\python scripts\\detectar.py video.mp4 --solo pozo Paso_Cebras
    .venv\\Scripts\\python scripts\\detectar.py video.mp4 --no-unir --arriba 0   # como antes

Teclas en la ventana: Q o Esc para salir, Espacio para pausar.
"""
import argparse
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

RAIZ = Path(__file__).resolve().parent.parent
VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
FOTO = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COLORES = {"pozo": (0, 0, 255), "Paso_Cebras": (255, 80, 40), "Tapa_Rejilla": (230, 210, 0),
           "Tortuguitas": (0, 200, 255)}
UNIBLES = {"Paso_Cebras"}       # clases cuyos pedazos cercanos se juntan en uno


def cuadros(fuente, cada):
    """Devuelve (nombre, imagen) para fotos, carpetas, videos o cámara."""
    if isinstance(fuente, int) or Path(fuente).suffix.lower() in VIDEO:
        cap = cv2.VideoCapture(fuente)
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if i % cada == 0:
                yield f"cuadro_{i:06d}", img
            i += 1
        cap.release()
        return
    p = Path(fuente)
    fotos = sorted(f for f in p.iterdir() if f.suffix.lower() in FOTO) if p.is_dir() else [p]
    for f in fotos:
        img = cv2.imread(str(f))
        if img is not None:
            yield f.stem, img


def detecciones(r, nombres, alto_total, desde, ancho):
    """Pasa el resultado del recorte a máscaras del tamaño del cuadro completo."""
    salida = []
    if r.masks is None:
        return salida
    ms = r.masks.data.cpu().numpy() > 0.5
    for m, c, conf in zip(ms, r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        if m.shape != (r.orig_shape[0], r.orig_shape[1]):
            m = cv2.resize(m.astype(np.uint8), (r.orig_shape[1], r.orig_shape[0])) > 0
        completa = np.zeros((alto_total, ancho), bool)
        completa[desde:desde + m.shape[0]] = m
        salida.append({"clase": nombres[int(c)], "conf": conf, "mask": completa})
    return salida


def unir(dets, ancho):
    """Junta detecciones de la misma clase (sendas) que están pegadas o muy cerca."""
    salida = [d for d in dets if d["clase"] not in UNIBLES]
    for clase in UNIBLES:
        grupo = [d for d in dets if d["clase"] == clase]
        if len(grupo) < 2:
            salida += grupo
            continue
        union = np.zeros_like(grupo[0]["mask"], np.uint8)
        for d in grupo:
            union |= d["mask"].astype(np.uint8)
        k = max(3, int(ancho * 0.03))                     # tolerancia: 3% del ancho de la imagen
        cerrada = cv2.morphologyEx(union, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        n, etiquetas = cv2.connectedComponents(cerrada)
        for j in range(1, n):
            zona = etiquetas == j
            miembros = [d for d in grupo if (d["mask"] & zona).any()]
            if miembros:
                salida.append({"clase": clase, "conf": max(d["conf"] for d in miembros), "mask": zona})
    return salida


def caja(m):
    ys, xs = np.nonzero(m)
    return xs.min(), ys.min(), xs.max(), ys.max()


def cerca(a, b, margen):
    return not (a[2] + margen < b[0] or b[2] + margen < a[0] or a[3] + margen < b[1] or b[3] + margen < a[1])


def confirmar(dets, historia, necesarios, ancho):
    """Deja un pozo solo si hubo otro pozo en el mismo lugar en cuadros recientes."""
    margen = int(ancho * 0.05)
    cajas_previas = [c for cuadro in historia for c in cuadro]
    salida, actuales = [], []
    for d in dets:
        if d["clase"] != "pozo":
            salida.append(d)
            continue
        c = caja(d["mask"])
        actuales.append(c)
        veces = 1 + sum(any(cerca(c, p, margen) for p in cuadro) for cuadro in historia)
        if veces >= necesarios:
            salida.append(d)
    historia.append(actuales)
    return salida


EN_CALLE = {"pozo", "Tapa_Rejilla", "Tortuguitas"}


def zona_calle(img, modelo_calle, id_calle, horizonte, ancho, y0):
    """Máscara de la calle: trapecio fijo delante del auto + calle detectada por el modelo."""
    H, W = img.shape[:2]
    zona = np.zeros((H, W), np.uint8)
    yh = int(H * horizonte)
    trap = np.array([[W * (0.5 - ancho / 2), yh], [W * (0.5 + ancho / 2), yh], [W * 1.05, H], [W * -0.05, H]], np.int32)
    cv2.fillPoly(zona, [trap], 1)
    if modelo_calle is not None:
        r = modelo_calle.predict(img[y0:], conf=0.3, classes=[id_calle], retina_masks=True, verbose=False)[0]
        if r.masks is not None:
            calle = (r.masks.data.cpu().numpy() > 0.5).any(0).astype(np.uint8)
            if calle.shape != (H - y0, W):
                calle = cv2.resize(calle, (W, H - y0), interpolation=cv2.INTER_NEAREST)
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(W * 0.04),) * 2)
            zona[y0:] |= cv2.dilate(calle, k)                  # un poco más ancha: tapas junto al cordón
    return zona.astype(bool)


def filtrar_zona(dets, zona):
    return [d for d in dets if d["clase"] not in EN_CALLE
            or (d["mask"] & zona).sum() >= 0.5 * max(d["mask"].sum(), 1)]


def dibujar(img, dets):
    capa = img.copy()
    for d in dets:
        color = COLORES.get(d["clase"], (0, 255, 0))
        capa[d["mask"]] = color
    img = cv2.addWeighted(capa, 0.4, img, 0.6, 0)
    for d in dets:
        color = COLORES.get(d["clase"], (0, 255, 0))
        cs, _ = cv2.findContours(d["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, color, 2)
        x, y, w, h = cv2.boundingRect(np.vstack(cs)) if cs else (0, 0, 0, 0)
        txt = f"{d['clase']} {d['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x, max(y - th - 8, 0)), (x + tw + 6, max(y, th + 8)), color, -1)
        cv2.putText(img, txt, (x + 3, max(y - 5, th + 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fuente", help="foto, carpeta, video o número de cámara (0, 1...)")
    ap.add_argument("--pesos", default=str(RAIZ / "modelos" / "pozos_v4.pt"))
    ap.add_argument("--conf", type=float, default=0.35, help="confianza mínima (0-1)")
    ap.add_argument("--conf-pozo", type=float, default=0.3, help="confianza mínima para pozos")
    ap.add_argument("--confirmar", type=int, default=2,
                    help="en videos: el pozo debe verse en N de los últimos 3 cuadros (1 = sin filtro)")
    ap.add_argument("--solo", nargs="*", help="mostrar solo estas clases, ej: --solo pozo Tapa_Rejilla")
    ap.add_argument("--img", type=int, default=640, help="tamaño de detección (960 ve mejor lo lejano, es más lento)")
    ap.add_argument("--arriba", type=float, default=0.3, help="fracción de arriba a ignorar (cielo). 0 = nada")
    ap.add_argument("--abajo", type=float, default=0.0, help="fracción de abajo a ignorar (capó, texto). ej 0.1")
    ap.add_argument("--no-unir", action="store_true", help="no juntar los pedazos de una misma senda")
    ap.add_argument("--sin-zona", action="store_true", help="buscar en toda la imagen, no solo en la calle")
    ap.add_argument("--zona", action="store_true", help="usar la zona de calle también en fotos sueltas")
    ap.add_argument("--pesos-calle", default=str(RAIZ / "modelos" / "calle.pt"),
                    help="modelo que marca la calle ('' = usar solo el trapecio)")
    ap.add_argument("--zona-horizonte", type=float, default=0.66,
                    help="altura (0-1) donde se juntan los bordes de la calle")
    ap.add_argument("--zona-ancho", type=float, default=0.12, help="ancho (0-1) de la calle en el horizonte")
    ap.add_argument("--ver-zona", action="store_true", help="dibujar la zona de calle analizada")
    ap.add_argument("--sin-ventana", action="store_true", help="no abrir ventana, solo guardar")
    ap.add_argument("--cada", type=int, default=1,
                    help="en videos, procesar 1 de cada N cuadros (ej. 3 = 10 por segundo en un video de 30 fps)")
    ap.add_argument("--salida", default=str(RAIZ / "resultados"))
    args = ap.parse_args()

    modelo = YOLO(args.pesos)
    nombres = modelo.names
    clases = None
    if args.solo:
        clases = [i for i, n in nombres.items() if n in args.solo]
        if not clases:
            raise SystemExit(f"Ninguna clase coincide. Disponibles: {list(nombres.values())}")

    fuente = int(args.fuente) if args.fuente.isdigit() else args.fuente
    es_stream = isinstance(fuente, int) or Path(str(fuente)).suffix.lower() in VIDEO
    if not es_stream and not args.zona:
        args.sin_zona = True
    modelo_calle, id_calle = None, None
    if not args.sin_zona and args.pesos_calle and Path(args.pesos_calle).exists():
        modelo_calle = YOLO(args.pesos_calle)
        id_calle = next(k for k, v in modelo_calle.names.items() if v == "calle")

    fuente = int(args.fuente) if args.fuente.isdigit() else args.fuente
    es_stream = isinstance(fuente, int) or Path(str(fuente)).suffix.lower() in VIDEO
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    escritor, total, t0, n = None, Counter(), time.time(), 0
    historia = deque(maxlen=2)
    for nombre, img in cuadros(fuente, args.cada):
        n += 1
        H, W = img.shape[:2]
        y0, y1 = int(H * args.arriba), H - int(H * args.abajo)
        r = modelo.predict(img[y0:y1], conf=min(args.conf, args.conf_pozo), imgsz=args.img, classes=clases,
                           verbose=False, retina_masks=True)[0]
        dets = [d for d in detecciones(r, nombres, H, y0, W)
                if d["conf"] >= (args.conf_pozo if d["clase"] == "pozo" else args.conf)]
        zona = None
        if not args.sin_zona:
            zona = zona_calle(img, modelo_calle, id_calle, args.zona_horizonte, args.zona_ancho, y0)
            dets = filtrar_zona(dets, zona)
        if es_stream and args.confirmar > 1:
            dets = confirmar(dets, historia, args.confirmar, W)
        if not args.no_unir:
            dets = unir(dets, W)
        cuenta = Counter(d["clase"] for d in dets)
        total.update(cuenta)
        if zona is not None and args.ver_zona:
            cs, _ = cv2.findContours(zona.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cs, -1, (0, 255, 0), 2)
        img = dibujar(img, dets)
        if args.arriba > 0 or args.abajo > 0:                   # muestra la zona analizada
            cv2.line(img, (0, y0), (W, y0), (160, 160, 160), 1)
            cv2.line(img, (0, y1 - 1), (W, y1 - 1), (160, 160, 160), 1)

        texto = "  ".join(f"{k}: {v}" for k, v in sorted(cuenta.items())) or "sin detecciones"
        if es_stream:
            texto += f"   |  {n / max(time.time() - t0, 1e-6):.1f} FPS"
        cv2.rectangle(img, (0, 0), (W, 34), (0, 0, 0), -1)
        cv2.putText(img, texto, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if es_stream:
            if escritor is None:
                base = "camara" if isinstance(fuente, int) else Path(fuente).stem
                fps = 25 if isinstance(fuente, int) else (cv2.VideoCapture(fuente).get(cv2.CAP_PROP_FPS) or 30) / args.cada
                escritor = cv2.VideoWriter(str(salida / f"{base}_detectado.mp4"),
                                           cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
            escritor.write(img)
        else:
            cv2.imwrite(str(salida / f"{nombre}_detectado.jpg"), img)
            print(f"{nombre}: {texto}")

        if not args.sin_ventana:
            alto = 720
            vista = cv2.resize(img, (int(W * alto / H), alto)) if H > alto else img
            cv2.imshow("Deteccion de pozos", vista)
            tecla = cv2.waitKey(1 if es_stream else 0) & 0xFF
            if tecla in (ord("q"), 27):
                break
            if tecla == ord(" "):
                cv2.waitKey(0)

    if escritor:
        escritor.release()
    cv2.destroyAllWindows()
    print(f"\n{n} imágenes/cuadros procesados. Detecciones totales: {dict(total)}")
    print(f"Resultados guardados en {salida}")


if __name__ == "__main__":
    main()
