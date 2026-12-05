# Detección de pozos y elementos de la calle

Sistema que detecta, desde un vehículo, elementos de calles argentinas y marca su forma exacta
(segmentación) con YOLO11s-seg:

| Clase | Qué es |
|---|---|
| `pozo` | Baches y agujeros en el asfalto |
| `Paso_Cebras` | Sendas peatonales (marcadas enteras) |
| `Tapa_Rejilla` | Tapas de alcantarilla y rejillas de desagüe |
| `Tortuguitas` | Reductores de velocidad |

## Modelos (`modelos/`)

- `pozos_v4.pt`: modelo principal.
- `calle.pt`: segmenta la calle. `detectar.py` lo usa para buscar pozos, rejillas y
  tortuguitas solo dentro de la calle en videos.

Resultados de `pozos_v4.pt` en el test (fotos del equipo, mAP50 de máscaras):

| Clase | mAP50 |
|---|---|
| Paso_Cebras | 0.35 |
| pozo | 0.38 |
| Tapa_Rejilla | 0.43 |
| Tortuguitas | 0.09 |

Con confianza 0.35 encuentra el 56% de los pozos marcados en validación y test, con 10 falsos.

## Instalación

```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Uso

```
# Video (procesa 1 de cada 3 cuadros, ignora el 10% de abajo: capó o texto sobreimpreso)
python scripts\detectar.py video.mp4 --cada 3 --abajo 0.1

# Ver la zona de calle donde se buscan pozos
python scripts\detectar.py video.mp4 --cada 3 --abajo 0.1 --ver-zona

# Foto o carpeta de fotos
python scripts\detectar.py foto.jpg
python scripts\detectar.py carpeta_con_fotos

# Cámara en vivo
python scripts\detectar.py 0
```

Los resultados se guardan en `resultados/`. Teclas: Q o Esc para salir, Espacio para pausar.

Para probarlo enseguida, `ejemplos/` tiene 10 fotos del equipo (del test, el modelo no las vio al entrenar):

```
python scripts\detectar.py ejemplos
```

Opciones útiles:

| Opción | Para qué |
|---|---|
| `--conf-pozo 0.3` | Confianza mínima para pozos. Más baja = más pozos y más falsos |
| `--confirmar 2` | En video, el pozo debe verse en 2 de 3 cuadros seguidos (1 = sin filtro) |
| `--solo pozo Paso_Cebras` | Mostrar solo esas clases |
| `--sin-zona` | Buscar en toda la imagen, no solo en la calle |
| `--zona-horizonte`, `--zona-ancho` | Ajustar la zona de calle a otra cámara |
| `--no-unir` | No juntar los pedazos de una misma senda |
| `--img 960` | Ver mejor objetos lejanos (más lento) |

## Cómo se armó el dataset

Las fotos del dataset no están en el repo. El dataset final, listo para entrenar, está en Drive:

**[dataset_pozos.zip (589 MB)](PONER_ACA_EL_LINK_DE_DRIVE)**: 2.280 fotos de train, 95 de valid y
47 de test, con las etiquetas revisadas. Adentro, `LEEME.txt` explica el origen y la licencia de
cada grupo de fotos.

Descomprimirlo dentro de la carpeta del repo, para que quede `dataset_pozos/` al lado de
`scripts/` (está en `.gitignore`, no se sube). Después, para entrenar:

```
python scripts\entrenar_seg.py --data dataset_pozos\data.yaml --nombre v5 --epocas 150
```

El modelo entrenado queda en `runs\segment\v5\weights\best.pt`. Para usarlo:
`python scripts\detectar.py video.mp4 --pesos runs\segment\v5\weights\best.pt`

Las fotos originales del equipo están en el proyecto de Roboflow "Pozos_yolo". Así se armó el
dataset a partir de ellas:

1. Fotos del equipo etiquetadas en Roboflow, exportadas en COCO:
   `scripts\coco_a_yolo.py` (solo las 4 clases).
2. Sendas marcadas franja por franja, unidas en un solo polígono: `scripts\unir_franjas.py`.
3. Datos extra, solo en entrenamiento:
   - Sendas de Mapillary en ciudades argentinas: `scripts\mapillary_sendas.py`
     (con `--negativos`: flechas y líneas pintadas sin senda).
   - Pozos del dataset DNIT (Brasil) e IVCNZ; los recuadros de IVCNZ se pasaron a máscaras
     con SAM 2: `scripts\cajas_a_mascaras.py`.
   - Cuadros de video con pozos falsos (árboles, paredes, texto, manchas) como negativos:
     `scripts\buscar_falsos_pozos.py`.
   - Todo junto: `scripts\armar_combinado.py`.
4. Revisión de etiquetas con el modelo: `scripts\proponer_etiquetas.py` busca marcas
   faltantes o dudosas, se revisan a ojo y se aplican con `scripts\aplicar_revision.py`.
5. Entrenamiento: `python scripts\entrenar_seg.py --data ds_comb\data.yaml --nombre v4 --epocas 150`

## Criterio para etiquetar en Roboflow

- **Paso_Cebras:** un solo polígono por senda, que cubra la senda entera (no franja por franja).
- **pozo:** solo agujeros con borde y profundidad. No marcar grietas finas, parches ya
  reparados, charcos sin agujero ni tapas.
