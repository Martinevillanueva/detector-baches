r"""
Aplica la revisión manual de candidatos (revision/candidatos.json) a las etiquetas:
agrega los FALTA aceptados y borra los DUDOSA rechazados.
"""
import json
from pathlib import Path

ACEPTAR = {8, 13, 30, 45, 46, 50, 76, 83, 87, 146, 179, 192, 196,                       # pozos
           14, 15, 25, 39, 57, 90, 91, 92, 93, 94, 95, 96, 98, 99, 100, 101, 103, 105, 106, # sendas
           108, 109, 110, 111, 113, 114, 115, 116, 118, 119, 120, 121, 122, 124, 125, 126,
           127, 130, 131, 132, 133, 137, 139, 143, 145, 170, 186, 188, 190}
BORRAR = {2, 3, 32, 38, 97, 134}

c = json.load(open("revision/candidatos.json"))
cambios = {}
for i, k in enumerate(c):
    lab = Path(k["img"]).parent.parent / "labels" / (Path(k["img"]).stem + ".txt")
    d = cambios.setdefault(lab, {"agregar": [], "borrar": []})
    if i in ACEPTAR and k["tipo"] == "FALTA":
        d["agregar"].append(f"{k['clase']} " + " ".join(f"{x:.6f} {y:.6f}" for x, y in k["pol"]))
    if i in BORRAR and k["tipo"] == "DUDOSA":
        d["borrar"].append((k["clase"], k["pol"]))
na = nb = 0
for lab, d in cambios.items():
    if not d["agregar"] and not d["borrar"]:
        continue
    lineas = lab.read_text().splitlines()
    for clase, pol in d["borrar"]:
        for j, l in enumerate(lineas):
            v = l.split()
            if v and int(v[0]) == clase and len(v) - 1 == 2 * len(pol):
                pts = list(zip(map(float, v[1::2]), map(float, v[2::2])))
                if all(abs(a - x) < 2e-3 and abs(b - y) < 2e-3 for (a, b), (x, y) in zip(pts, pol)):
                    lineas.pop(j); nb += 1; break
    lineas += d["agregar"]; na += len(d["agregar"])
    lab.write_text("\n".join(lineas) + "\n")
print(f"{na} marcas agregadas, {nb} borradas")
