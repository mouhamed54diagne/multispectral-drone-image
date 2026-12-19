

from pathlib import Path
import rasterio
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "01_DATA" / "ORIGINAL"
OUT = ROOT / "08_QUALITY_CONTROL"

OUT.mkdir(parents=True, exist_ok=True)

BANDS = ["GRE", "RED", "REG", "NIR"]

scenes = {}

for file in DATA.rglob("*"):
    if not file.is_file() or file.suffix.lower() not in [".tif", ".tiff"]:
        continue

    parts = file.stem.split("_")

    if len(parts) < 2:
        continue

    band = parts[-1].upper()
    sequence = parts[-2]

    if band in BANDS and sequence.isdigit():
        scenes.setdefault(sequence, {})[band] = file

complete = {
    seq: files
    for seq, files in scenes.items()
    if all(band in files for band in BANDS)
}

sequences = sorted(complete, key=int)

if not sequences:
    raise RuntimeError("Aucune séquence complète trouvée.")

indices = sorted(set([
    0,
    len(sequences) // 2,
    len(sequences) - 1
]))

selected = [sequences[i] for i in indices]

report = []

def add(text=""):
    report.append(str(text))

add("=" * 75)
add("ANALYSE DES METADONNEES TIFF")
add("=" * 75)
add(f"Nombre de séquences complètes : {len(sequences)}")
add(f"Séquences examinées : {selected}")

for sequence in selected:
    add("\n" + "#" * 75)
    add(f"SEQUENCE : {sequence}")
    add("#" * 75)

    for band in BANDS:
        file = complete[sequence][band]

        add("\n" + "-" * 75)
        add(f"BANDE : {band}")
        add(f"FICHIER : {file.name}")
        add("-" * 75)

        try:
            with rasterio.open(file) as src:

                add("\n1. PROPRIETES GENERALES")
                add(f"Dimensions : {src.width} x {src.height}")
                add(f"Nombre de bandes : {src.count}")
                add(f"Type de données : {src.dtypes}")
                add(f"CRS : {src.crs}")
                add(f"Transform : {src.transform}")
                add(f"NoData : {src.nodata}")
                add(f"Driver : {src.driver}")
                add(f"Compression : {src.compression}")
                add(f"Résolution : {src.res}")
                add(f"Bounds : {src.bounds}")
                add(f"Scales : {src.scales}")
                add(f"Offsets : {src.offsets}")
                add(f"Units : {src.units}")
                add(f"Color interpretation : {src.colorinterp}")

                add("\n2. TAGS PRINCIPAUX")
                add(json.dumps(src.tags(), indent=4,
                               ensure_ascii=False, default=str))

                add("\n3. NAMESPACES DISPONIBLES")

                try:
                    namespaces = src.tag_namespaces()
                except Exception:
                    namespaces = []

                add(f"Namespaces : {namespaces}")

                for namespace in namespaces:
                    add(f"\n--- NAMESPACE : {namespace} ---")
                    add(json.dumps(
                        src.tags(ns=namespace),
                        indent=4,
                        ensure_ascii=False,
                        default=str
                    ))

                add("\n4. TAGS DE LA BANDE 1")
                add(json.dumps(src.tags(1), indent=4,
                               ensure_ascii=False, default=str))

                add("\n5. PROFIL TIFF")
                add(json.dumps(
                    {key: str(value) for key, value in src.profile.items()},
                    indent=4,
                    ensure_ascii=False
                ))

        except Exception as error:
            add(f"ERREUR : {error}")

output = OUT / "analyse_metadonnees_tiff.txt"
output.write_text("\n".join(report), encoding="utf-8")

# Résumé court dans PowerShell
print("\n" + "=" * 50)
print("ANALYSE TERMINEE")
print("=" * 50)
print(f"Sequences completes : {len(sequences)}")
print(f"Sequences examinees : {selected}")
print(f"Images analysees : {len(selected) * len(BANDS)}")
print(f"Rapport complet : {output}")
print(f"Taille du rapport : {output.stat().st_size / 1024:.1f} Ko")
print("=" * 50)
