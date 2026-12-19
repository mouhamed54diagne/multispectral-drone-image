

import rasterio
import xml.etree.ElementTree as ET
import base64
import struct
import csv
import re
import math
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "01_DATA" / "ORIGINAL"
OUTPUT_DIR = ROOT / "03_CALIBRATION" / "results" / "irradiance_diagnostic"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FORMAT = "<qHHHHfff"
RECORD_SIZE = struct.calcsize(FORMAT)

def local_name(name):
    return name.split("}")[-1].split(":")[-1]

def parse_filename(filename):
    match = re.search(r"_(\d{4})_(GRE|RED|REG|NIR)\.TIF$", filename, re.I)
    if not match:
        return None, None
    return match.group(1), match.group(2).upper()

def extract_irradiance(root):
    for element in root.iter():
        if local_name(element.tag) == "IrradianceList":
            return "".join(element.itertext()).strip()

        for key, value in element.attrib.items():
            if local_name(key) == "IrradianceList":
                return value

    return None

def write_csv(name, rows):
    if not rows:
        return
    with open(OUTPUT_DIR / name, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
            delimiter=";"
        )
        writer.writeheader()
        writer.writerows(rows)

records = []
images = []
errors = []

files = sorted(INPUT_DIR.glob("*.TIF"))

print("=" * 70)
print("DECODAGE CORRIGE IRRADIANCELIST")
print("=" * 70)
print("Format :", FORMAT)
print("Taille enregistrement :", RECORD_SIZE)

for index, path in enumerate(files, 1):
    scene, band = parse_filename(path.name)
    if scene is None:
        continue

    try:
        with rasterio.open(path) as src:
            xmp = src.tags(ns="xml:XMP")["xml:XMP"]

        root = ET.fromstring(xmp)
        encoded = extract_irradiance(root)

        if not encoded:
            raise ValueError("IrradianceList absente")

        binary = base64.b64decode(
            re.sub(r"\s+", "", encoded),
            validate=True
        )

        remainder = len(binary) % RECORD_SIZE

        if remainder != 0:
            raise ValueError(
                f"Taille {len(binary)} non divisible par {RECORD_SIZE}"
            )

        count = len(binary) // RECORD_SIZE

        images.append({
            "scene": scene,
            "band": band,
            "filename": path.name,
            "binary_bytes": len(binary),
            "records": count,
            "remainder": remainder
        })

        for i, values in enumerate(
            struct.iter_unpack(FORMAT, binary)
        ):
            timestamp, u1, u2, u3, u4, f1, f2, f3 = values

            records.append({
                "scene": scene,
                "band": band,
                "record": i,
                "field_q": timestamp,
                "field_u16_1": u1,
                "field_u16_2": u2,
                "field_u16_3": u3,
                "field_u16_4": u4,
                "field_f32_1": f1,
                "field_f32_2": f2,
                "field_f32_3": f3
            })

    except Exception as exc:
        errors.append({
            "filename": path.name,
            "error": str(exc)
        })

    if index % 100 == 0:
        print(f"Images : {index}/{len(files)}")

write_csv("06_images_decodees.csv", images)
write_csv("07_enregistrements_corriges.csv", records)
write_csv("08_erreurs_decodage.csv", errors)

# Statistiques des champs
stats = []

fields = [
    "field_q",
    "field_u16_1",
    "field_u16_2",
    "field_u16_3",
    "field_u16_4",
    "field_f32_1",
    "field_f32_2",
    "field_f32_3"
]

for field in fields:
    values = [float(r[field]) for r in records]
    values = [v for v in values if math.isfinite(v)]

    stats.append({
        "field": field,
        "count": len(values),
        "min": min(values) if values else "",
        "max": max(values) if values else "",
        "mean": sum(values) / len(values) if values else ""
    })

write_csv("09_statistiques_corrigees.csv", stats)

# Vérification de l'évolution du premier champ
time_rows = []

for (scene, band), group in defaultdict(list).items():
    pass

grouped = defaultdict(list)

for row in records:
    grouped[(row["scene"], row["band"])].append(row)

for (scene, band), group in grouped.items():
    values = [r["field_q"] for r in group]

    time_rows.append({
        "scene": scene,
        "band": band,
        "records": len(values),
        "first": values[0],
        "last": values[-1],
        "strictly_increasing": all(
            values[i] < values[i + 1]
            for i in range(len(values) - 1)
        )
    })

write_csv("10_controle_compteur.csv", time_rows)

print("\n" + "=" * 70)
print("BILAN DU DECODAGE")
print("=" * 70)
print("Images :", len(images))
print("Enregistrements :", len(records))
print("Erreurs :", len(errors))

print("\nPremiers enregistrements scene 0000 GRE :")
for row in records:
    if row["scene"] == "0000" and row["band"] == "GRE":
        print(row)
        if row["record"] == 4:
            break

print("\nStatistiques :")
for row in stats:
    print(row)

print("\nRapports generes :")
for path in sorted(OUTPUT_DIR.glob("*.csv")):
    print(path.name)

print("\nAucune image originale ou calibree n'a ete modifiee.")
print("=" * 70)
