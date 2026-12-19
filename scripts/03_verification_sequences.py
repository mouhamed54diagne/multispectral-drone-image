
from pathlib import Path
from collections import defaultdict, Counter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "01_DATA" / "ORIGINAL"
OUT = ROOT / "08_QUALITY_CONTROL"

OUT.mkdir(parents=True, exist_ok=True)

BANDS = ["GRE", "RED", "REG", "NIR", "RGB"]
scenes = defaultdict(lambda: defaultdict(list))
band_counts = Counter()
ignored = []

for file in DATA.rglob("*"):
    if not file.is_file():
        continue

    if file.suffix.upper() not in [".TIF", ".TIFF", ".JPG", ".JPEG"]:
        continue

    parts = file.stem.split("_")

    if len(parts) < 4:
        ignored.append(file.name)
        continue

    band = parts[-1].upper()
    sequence = parts[-2]
    timestamp = parts[-3]

    if band not in BANDS:
        ignored.append(file.name)
        continue

    scenes[sequence][band].append({
        "filename": file.name,
        "timestamp": timestamp
    })

    band_counts[band] += 1

results = []
details = []

for sequence, files in sorted(scenes.items()):
    row = {"sequence": sequence}

    for band in BANDS:
        entries = files.get(band, [])
        row[f"{band}_count"] = len(entries)
        row[band] = "; ".join(
            e["filename"] for e in entries
        )

        for entry in entries:
            details.append({
                "sequence": sequence,
                "band": band,
                "timestamp": entry["timestamp"],
                "filename": entry["filename"]
            })

    row["complete_4_bands"] = all(
        len(files.get(b, [])) == 1
        for b in ["GRE", "RED", "REG", "NIR"]
    )

    row["complete_RGB"] = len(files.get("RGB", [])) == 1

    row["duplicates"] = any(
        len(files.get(b, [])) > 1
        for b in BANDS
    )

    row["missing_bands"] = ",".join(
        b for b in ["GRE", "RED", "REG", "NIR"]
        if len(files.get(b, [])) == 0
    )

    row["timestamps"] = ",".join(sorted({
        e["timestamp"]
        for band in BANDS
        for e in files.get(band, [])
    }))

    results.append(row)

df = pd.DataFrame(results)
detail_df = pd.DataFrame(details)

df.to_csv(
    OUT / "verification_sequences.csv",
    index=False
)

detail_df.to_csv(
    OUT / "verification_fichiers.csv",
    index=False
)

print("\n" + "=" * 60)
print("VERIFICATION PAR NUMERO DE SEQUENCE")
print("=" * 60)

print("\nNombre de fichiers par bande :")
for band in BANDS:
    print(f"{band}: {band_counts[band]}")

print("\nNombre de séquences :", len(df))

print(
    "Séquences avec 4 bandes complètes :",
    df["complete_4_bands"].sum()
)

print(
    "Séquences avec RGB :",
    df["complete_RGB"].sum()
)

print(
    "Séquences avec bandes manquantes :",
    (~df["complete_4_bands"]).sum()
)

print(
    "Séquences avec doublons :",
    df["duplicates"].sum()
)

print("\nSéquences nécessitant une vérification :")

anomalies = df[
    (~df["complete_4_bands"]) |
    (~df["complete_RGB"]) |
    (df["duplicates"])
]

if anomalies.empty:
    print("Aucune anomalie détectée.")
else:
    print(
        anomalies[
            ["sequence", "GRE_count", "RED_count",
             "REG_count", "NIR_count", "RGB_count",
             "missing_bands", "timestamps"]
        ].to_string(index=False)
    )

print("\nRapports enregistrés :")
print(OUT / "verification_sequences.csv")
print(OUT / "verification_fichiers.csv")

print("\nVERIFICATION TERMINEE")
