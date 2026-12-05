"""
Baja fotos de calles argentinas desde Mapillary donde hay sendas peatonales (y tapas/rejillas),
con los polígonos que detecta Mapillary, y las guarda en formato YOLO de segmentación.

Las máscaras son automáticas (las genera Mapillary): hay que revisarlas a ojo antes de entrenar.

Uso (desde D:\\Baches):
    .venv\\Scripts\\python scripts\\mapillary_sendas.py --por-ciudad 60
    # fotos "negativas": flechas y líneas pintadas en la calle SIN senda peatonal
    .venv\\Scripts\\python scripts\\mapillary_sendas.py --negativos --por-ciudad 25 --salida descargas/mapillary_flechas
"""
import argparse
import base64
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import mapbox_vector_tile as mvt
import requests

RAIZ = Path(__file__).resolve().parent.parent
G = "https://graph.mapillary.com"
CIUDADES = {
    "caba": (-34.6037, -58.3816), "caba_flores": (-34.6285, -58.4636), "la_plata": (-34.9214, -57.9545),
    "lomas_zamora": (-34.7609, -58.4060), "moron": (-34.6534, -58.6198), "cordoba": (-31.4201, -64.1888),
    "rosario": (-32.9468, -60.6393), "mendoza": (-32.8895, -68.8458), "mar_del_plata": (-38.0055, -57.5426),
    "tucuman": (-26.8083, -65.2176), "salta": (-24.7821, -65.4232), "santa_fe": (-31.6333, -60.7000),
    "neuquen": (-38.9516, -68.0591), "parana": (-31.7319, -60.5238), "bahia_blanca": (-38.7196, -62.2724),
    "corrientes": (-27.4692, -58.8306), "san_juan": (-31.5375, -68.5364), "rio_cuarto": (-33.1232, -64.3493),
}
# clases del dataset: 0 Paso_Cebras, 1 Tapa_Rejilla, 2 Tortuguitas, 3 pozo
CLASES = {"marking--discrete--crosswalk-zebra": 0, "object--catch-basin": 1, "object--manhole": 1}


def token():
    return re.search(r"MAPILLARY_TOKEN\s*=\s*(\S+)", (RAIZ / ".env").read_text()).group(1).strip("\"'")


def pedir(s, url, **params):
    for i in range(6):
        try:
            r = s.get(url, params=params, timeout=60)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (400, 401, 403):
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))
    return None


def poligonos(geom_b64):
    capa = next(iter(mvt.decode(base64.b64decode(geom_b64), default_options={"y_coord_down": True}).values()))
    ext = capa.get("extent", 4096)
    salida = []
    for f in capa["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"] if g["type"] == "MultiPolygon" else []
        for p in polys:
            anillo = p[0]
            if len(anillo) >= 3:
                salida.append([(min(max(x / ext, 0), 1), min(max(y / ext, 0), 1)) for x, y in anillo])
    return salida


def area(pts):
    return abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]))) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default=str(RAIZ / "descargas" / "mapillary_sendas"))
    ap.add_argument("--por-ciudad", type=int, default=60)
    ap.add_argument("--negativos", action="store_true",
                    help="bajar fotos con flechas pintadas y SIN sendas (para que no confunda líneas con sendas)")
    args = ap.parse_args()
    buscar = "marking--discrete--arrow--straight" if args.negativos else "marking--discrete--crosswalk-zebra"
    out = Path(args.salida); (out / "images").mkdir(parents=True, exist_ok=True); (out / "labels").mkdir(exist_ok=True)
    tok = token(); s = requests.Session(); s.params = {"access_token": tok}
    random.seed(7)
    vistas, secuencias = set(), {}
    total = 0
    for ciudad, (lat0, lon0) in CIUDADES.items():
        n = 0
        celdas = [(lat0 + dy * 0.004, lon0 + dx * 0.004) for dy in range(-4, 5) for dx in range(-4, 5)]
        random.shuffle(celdas)
        for lat, lon in celdas:
            if n >= args.por_ciudad:
                break
            bbox = f"{lon:.5f},{lat:.5f},{lon + 0.004:.5f},{lat + 0.004:.5f}"
            feats = (pedir(s, f"{G}/map_features", bbox=bbox, fields="id",
                           object_values=buscar) or {}).get("data", [])
            random.shuffle(feats)
            for f in feats[:6]:
                if n >= args.por_ciudad:
                    break
                ims = ((pedir(s, f"{G}/{f['id']}", fields="images") or {}).get("images") or {}).get("data", [])
                random.shuffle(ims)
                for im in ims[:3]:
                    iid = im["id"]
                    if iid in vistas:
                        continue
                    vistas.add(iid)
                    info = pedir(s, f"{G}/{iid}", fields="camera_type,width,height,captured_at,thumb_2048_url,sequence")
                    if not info or info.get("camera_type") not in ("perspective", "fisheye", None):
                        continue
                    if not info.get("width") or info["width"] < info["height"]:      # descarto fotos verticales
                        continue
                    if datetime.fromtimestamp(info["captured_at"] / 1000, timezone.utc).year < 2018:
                        continue
                    if secuencias.get(info.get("sequence"), 0) >= 2:                  # no más de 2 por recorrido
                        continue
                    dets = (pedir(s, f"{G}/{iid}/detections", fields="value,geometry") or {}).get("data", [])
                    lineas, hay_senda = [], False
                    if args.negativos:
                        flecha = any(d["value"].startswith("marking--discrete--arrow") and
                                     any(area(p) >= 0.0008 for p in poligonos(d["geometry"])) for d in dets)
                        if not flecha or any(d["value"].startswith("marking--discrete--crosswalk") for d in dets):
                            continue
                    for d in dets:
                        k = CLASES.get(d["value"])
                        if k is None:
                            continue
                        for p in poligonos(d["geometry"]):
                            a = area(p)
                            if a < (0.004 if k == 0 else 0.0004):                     # muy chica para servir
                                continue
                            if k == 0:
                                hay_senda = True
                            if args.negativos and k == 0:
                                continue
                            lineas.append(f"{k} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in p))
                    if not hay_senda and not args.negativos:
                        continue
                    try:
                        img = requests.get(info["thumb_2048_url"], timeout=60).content
                    except requests.RequestException:
                        continue
                    nombre = f"{'mlyneg' if args.negativos else 'mly'}_{ciudad}_{iid}"
                    (out / "images" / f"{nombre}.jpg").write_bytes(img)
                    (out / "labels" / f"{nombre}.txt").write_text("\n".join(lineas) + "\n")
                    secuencias[info.get("sequence")] = secuencias.get(info.get("sequence"), 0) + 1
                    n += 1; total += 1
                    break                                                            # una foto por senda
        print(f"{ciudad}: {n} fotos", flush=True)
    print(f"Total: {total} fotos en {out}")


if __name__ == "__main__":
    main()
