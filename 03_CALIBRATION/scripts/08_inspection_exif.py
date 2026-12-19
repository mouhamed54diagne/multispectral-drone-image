
import rasterio
from pathlib import Path
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "01_DATA" / "ORIGINAL"

files = sorted(DATA.rglob("*.TIF"))

if not files:
    raise FileNotFoundError("Aucun TIFF trouvé.")

path = files[0]

print("=" * 60)
print("INSPECTION DES TAGS TIFF ET EXIF")
print("=" * 60)
print("Fichier :", path.name)

with rasterio.open(path) as src:
    print("\nNAMESPACES DISPONIBLES :")
    namespaces = src.tag_namespaces()
    print(namespaces)

    print("\nTAGS PAR DEFAUT :")
    for key, value in src.tags().items():
        print(f"{key} = {value}")

    print("\nTAGS DE CHAQUE NAMESPACE :")
    for namespace in namespaces:
        print(f"\n--- {namespace} ---")
        try:
            tags = src.tags(ns=namespace)
            for key, value in tags.items():
                print(f"{key} = {value}")
        except Exception as error:
            print("Erreur :", error)

print("\nINSPECTION TERMINEE.")
