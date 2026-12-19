
import rasterio
import xml.etree.ElementTree as ET
import csv
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "01_DATA" / "ORIGINAL"
OUTPUT = ROOT / "03_CALIBRATION" / "results" / "irradiance_diagnostic"

KEYWORDS = (
    "irradiance",
    "sun",
    "spectral",
    "horizontal",
    "calibrationmeasurement",
)

rows = []
counts = Counter()
errors = []

for path in sorted(SOURCE.glob("*.TIF")):
    try:
        with rasterio.open(path) as src:
            xmp = src.tags(ns="xml:XMP")["xml:XMP"]

        root = ET.fromstring(xmp)

        scene = path.stem[-9:-5]
        band = path.stem.split("_")[-1]

        for element in root.iter():

            for key, value in element.attrib.items():
                name = key.split("}")[-1].split(":")[-1]

                if any(k in name.lower() for k in KEYWORDS):
                    rows.append({
                        "filename": path.name,
                        "scene": scene,
                        "band": band,
                        "field": name,
                        "value": value[:2000]
                    })
                    counts[name] += 1

            name = element.tag.split("}")[-1].split(":")[-1]

            if any(k in name.lower() for k in KEYWORDS):
                value = "".join(element.itertext()).strip()

                if value:
                    rows.append({
                        "filename": path.name,
                        "scene": scene,
                        "band": band,
                        "field": name,
                        "value": value[:2000]
                    })
                    counts[name] += 1

    except Exception as exc:
        errors.append({
            "filename": path.name,
            "error": str(exc)
        })

def save(name, data):
    if not data:
        return

    with open(OUTPUT / name, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(data[0].keys()),
            delimiter=";"
        )
        writer.writeheader()
        writer.writerows(data)

save("11_inventaire_champs.csv", rows)
save("12_erreurs_inventaire.csv", errors)

print("=" * 65)
print("INVENTAIRE DES METADONNEES D'IRRADIANCE")
print("=" * 65)

for name, count in sorted(counts.items()):
    print(f"{name:<45} {count}")

print("\nNombre de champs extraits :", len(rows))
print("Nombre d'erreurs :", len(errors))
print("\nRapport :", OUTPUT / "11_inventaire_champs.csv")
print("=" * 65)
