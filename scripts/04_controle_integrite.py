
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "01_DATA" / "ORIGINAL"
OUT = ROOT / "08_QUALITY_CONTROL"

OUT.mkdir(parents=True, exist_ok=True)

results = []
errors = []
metadata = []

tiffs = sorted(
    p for p in DATA.rglob("*")
    if p.is_file() and p.suffix.lower() in [".tif", ".tiff"]
)

jpgs = sorted(
    p for p in DATA.rglob("*")
    if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg"]
)

dats = sorted(DATA.rglob("*.dat"))

print("=" * 60)
print("CONTROLE D'INTEGRITE DES DONNEES")
print("=" * 60)

# 1. Verification des TIFF
for i, file in enumerate(tiffs, 1):
    try:
        with rasterio.open(file) as src:
            arr = src.read(1)

            band = file.stem.split("_")[-1]
            valid = np.isfinite(arr)

            results.append({
                "filename": file.name,
                "band": band,
                "width": src.width,
                "height": src.height,
                "dtype": src.dtypes[0],
                "readable": True,
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "zero_percent": float(np.mean(arr == 0) * 100),
                "saturation_percent": float(
                    np.mean(arr == 65535) * 100
                ),
                "nonfinite_pixels": int(np.size(arr) - np.count_nonzero(valid)),
                "all_black": bool(np.max(arr) == 0),
                "crs": str(src.crs),
                "nodata": src.nodata,
            })

            if src.width != 1280 or src.height != 960:
                errors.append(f"DIMENSIONS: {file.name}")

            if src.dtypes[0] != "uint16":
                errors.append(f"DTYPE: {file.name}")

            if np.max(arr) == 0:
                errors.append(f"IMAGE NOIRE: {file.name}")

            if not np.all(valid):
                errors.append(f"PIXELS NON FINIS: {file.name}")

            if i == 1:
                metadata.append("EXEMPLE DE METADONNEES TIFF")
                metadata.append(str(src.tags()))
                metadata.append("\nNOMS DES TAGS :")
                metadata.append(json.dumps(
                    src.tags(ns="IMAGE_STRUCTURE"),
                    indent=2
                ))

    except Exception as e:
        errors.append(f"LECTURE IMPOSSIBLE: {file.name} -> {e}")

    if i % 100 == 0:
        print(f"TIFF vérifiés : {i}/{len(tiffs)}")

# 2. Verification des JPG
jpg_ok = 0

for file in jpgs:
    try:
        with Image.open(file) as img:
            img.verify()
        jpg_ok += 1
    except Exception as e:
        errors.append(f"JPG CORROMPU: {file.name} -> {e}")

# 3. Examen des fichiers DAT
dat_report = []

for file in dats:
    raw = file.read_bytes()

    dat_report.append({
        "filename": file.name,
        "size_bytes": len(raw),
        "first_bytes_hex": raw[:32].hex(" "),
        "text_preview": raw[:500].decode(
            "utf-8", errors="replace"
        )
    })

pd.DataFrame(results).to_csv(
    OUT / "controle_integrite_tiff.csv",
    index=False
)

pd.DataFrame(dat_report).to_csv(
    OUT / "examen_fichiers_dat.csv",
    index=False
)

(OUT / "metadonnees_exemple.txt").write_text(
    "\n".join(metadata),
    encoding="utf-8"
)

# 4. Resume
df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("BILAN DU CONTROLE")
print("=" * 60)

print("TIFF détectés :", len(tiffs))
print("TIFF lisibles :", len(df))
print("JPG détectés :", len(jpgs))
print("JPG lisibles :", jpg_ok)
print("Fichiers DAT :", len(dats))

if not df.empty:
    print("\nRépartition des bandes :")
    print(df["band"].value_counts())

    print("\nDimensions :")
    print(df.groupby(["width", "height"]).size())

    print("\nTypes :")
    print(df["dtype"].value_counts())

    print("\nImages entièrement noires :",
          df["all_black"].sum())

    print("\nPixels non finis :",
          df["nonfinite_pixels"].sum())

    print("\nStatistiques par bande :")
    print(
        df.groupby("band")[
            ["min", "max", "mean", "std",
             "zero_percent", "saturation_percent"]
        ].mean().round(3)
    )

print("\nAnomalies détectées :", len(errors))

for error in errors:
    print("ERREUR :", error)

if not errors:
    print("Aucune anomalie bloquante détectée.")

print("\nRapports enregistrés dans :", OUT)
print("CONTROLE TERMINE")
