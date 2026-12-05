"""
Arma ds_comb: sus datos (ds_coco) + sendas de Mapillary revisadas + pozos DNIT (Brasil)
+ pozos IVCNZ (SAM) + cuadros negativos del video. Lo extra va solo a train;
valid y test quedan iguales a ds_coco para comparar justo.
"""
import shutil, sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent
D = R / "ds_comb"
shutil.rmtree(D, ignore_errors=True)
shutil.copytree(R / "ds_coco", D)
idx = Path(sys.argv[1]).read_text().split()
malas = {99, 102, 104, 219, 300, 342, 384, 395, 410}
fuentes = [(R / "descargas/mapillary_sendas", [n for i, n in enumerate(idx) if i not in malas]),
           (R / "descargas/dnit_yolo", None)]
n = 0
for src, nombres in fuentes:
    for img in sorted((src / "images").glob("*.jpg")):
        if nombres is not None and img.name not in nombres:
            continue
        shutil.copy2(img, D / "train/images" / img.name)
        shutil.copy2(src / "labels" / (img.stem + ".txt"), D / "train/labels" / (img.stem + ".txt"))
        n += 1
for img in sorted((R / "ds_v3/train/images").glob("*")):
    if img.name.startswith(("iv_", "neg_")):
        shutil.copy2(img, D / "train/images" / img.name)
        shutil.copy2(R / "ds_v3/train/labels" / (img.stem + ".txt"), D / "train/labels" / (img.stem + ".txt"))
        n += 1
(D / "data.yaml").write_text((D / "data.yaml").read_text().replace((R / "ds_coco").as_posix(), D.as_posix()))
print("extra:", n, "train total:", len(list((D / "train/images").iterdir())))
