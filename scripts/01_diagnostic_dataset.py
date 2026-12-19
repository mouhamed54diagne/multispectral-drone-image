
from pathlib import Path
import rasterio
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "01_DATA" / "ORIGINAL"
OUTPUT = ROOT / "08_QUALITY_CONTROL"

OUTPUT.mkdir(parents=True, exist_ok=True)

extensions = {".tif", ".tiff"}
files = sorted(
    p for p in DATA.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
)

print("=" * 60)
print("DIAGNOSTIC DU DATASET MULTISPECTRAL")
print("=" * 60)
print("Nombre de fichiers TIFF :", len(files))

results = []

for i, file in enumerate(files, 1):
    try:
        with rasterio.open(file) as src:
            data = src.read()

            info = {
                "filename": str(file.relative_to(DATA)),
                "width": src.width,
                "height": src.height,
                "bands": src.count,
                "dtype": str(src.dtypes[0]),
                "crs": str(src.crs),
                "nodata": src.nodata,
                "min": float(np.nanmin(data)),
                "max": float(np.nanmax(data)),
                "mean": float(np.nanmean(data)),
                "resolution_x": src.res[0],
                "resolution_y": src.res[1],
            }

            results.append(info)

        if i % 50 == 0:
            print(f"Images analysées : {i}/{len(files)}")

    except Exception as e:
        print(f"ERREUR : {file.name} -> {e}")

df = pd.DataFrame(results)

csv_path = OUTPUT / "diagnostic_tiff.csv"
df.to_csv(csv_path, index=False)

print("\n" + "=" * 60)
print("DIAGNOSTIC TERMINE")
print("=" * 60)

if not df.empty:
    print("\nDimensions :")
    print(df[["width", "height"]].value_counts())

    print("\nNombre de bandes :")
    print(df["bands"].value_counts())

    print("\nTypes de données :")
    print(df["dtype"].value_counts())

    print("\nSystèmes de coordonnées :")
    print(df["crs"].value_counts())

print("\nRapport enregistré dans :", csv_path)
