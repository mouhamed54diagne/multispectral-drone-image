
from pathlib import Path
from collections import defaultdict
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "01_DATA" / "ORIGINAL"
OUT = ROOT / "08_QUALITY_CONTROL"

OUT.mkdir(parents=True, exist_ok=True)

bands = ["GRE", "RED", "REG", "NIR", "RGB"]
scenes = defaultdict(lambda: defaultdict(list))

for file in DATA.rglob("*"):
    if not file.is_file():
        continue

    suffix = file.stem.split("_")[-1].upper()

    if suffix not in bands:
        continue

    scene_id = file.stem.rsplit("_", 1)[0]
    scenes[scene_id][suffix].append(file.name)

results = []

for scene_id, files in sorted(scenes.items()):
    row = {"scene_id": scene_id}

    for band in bands:
        names = files.get(band, [])
        row[band] = names[0] if names else None
        row[f"{band}_count"] = len(names)

    row["complete_4_bands"] = all(
        len(files.get(b, [])) == 1
        for b in ["GRE", "RED", "REG", "NIR"]
    )

    row["complete_RGB"] = len(files.get("RGB", [])) == 1

    row["duplicates"] = any(
        len(files.get(b, [])) > 1 for b in bands
    )

    results.append(row)

df = pd.DataFrame(results)

csv_file = OUT / "inventaire_scenes.csv"
df.to_csv(csv_file, index=False)

print("=" * 55)
print("INVENTAIRE DES SCENES MULTISPECTRALES")
print("=" * 55)

print("Nombre total de scènes :", len(df))
print("Scènes avec 4 bandes complètes :",
      df["complete_4_bands"].sum())
print("Scènes avec RGB :", df["complete_RGB"].sum())
print("Scènes avec bandes manquantes :",
      (~df["complete_4_bands"]).sum())
print("Scènes avec RGB manquant :",
      (~df["complete_RGB"]).sum())
print("Scènes avec doublons :", df["duplicates"].sum())

print("\nScènes incomplètes :")

print(
    df[
        (~df["complete_4_bands"]) |
        (~df["complete_RGB"]) |
        (df["duplicates"])
    ][["scene_id", "complete_4_bands",
       "complete_RGB", "duplicates"]].to_string(index=False)
)

print("\nRapport enregistré :", csv_file)
print("\nINVENTAIRE TERMINE")
