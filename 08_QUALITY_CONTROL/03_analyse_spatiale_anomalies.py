
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parent.parent

DOSSIERS = {
    "NDVI": ROOT / "07_INDICES" / "NDVI",
    "NDRE": ROOT / "07_INDICES" / "NDRE"
}

SCENES = ["0000", "0001", "0011", "0012", "0096"]

SORTIE = (
    ROOT / "08_QUALITY_CONTROL"
    / "results" / "controle_indices"
    / "analyse_spatiale_5_scenes.csv"
)

resultats = []

print("=" * 70)
print("ANALYSE SPATIALE DES 5 SCENES ATYPIQUES")
print("=" * 70)

for scene in SCENES:
    for indice, dossier in DOSSIERS.items():

        fichier = dossier / f"{indice}_{scene}.TIF"

        if not fichier.exists():
            print(f"[ERREUR] Fichier absent : {fichier}")
            continue

        with rasterio.open(fichier) as src:
            image = src.read(1).astype(np.float32)

        hauteur, largeur = image.shape

        print(f"\nSCENE {scene} | {indice}")

        for ligne in range(3):
            for colonne in range(3):

                y1 = ligne * hauteur // 3
                y2 = (ligne + 1) * hauteur // 3
                x1 = colonne * largeur // 3
                x2 = (colonne + 1) * largeur // 3

                zone = image[y1:y2, x1:x2]
                valeurs = zone[np.isfinite(zone)]

                total = zone.size
                valides = valeurs.size
                validite = 100 * valides / total if total else 0

                if valides:
                    minimum = float(np.min(valeurs))
                    maximum = float(np.max(valeurs))
                    moyenne = float(np.mean(valeurs))
                    mediane = float(np.median(valeurs))
                    ecart_type = float(np.std(valeurs))
                    p10 = float(np.percentile(valeurs, 10))
                    p90 = float(np.percentile(valeurs, 90))
                else:
                    minimum = maximum = moyenne = mediane = np.nan
                    ecart_type = p10 = p90 = np.nan

                nom_zone = f"Z{ligne+1}{colonne+1}"

                resultats.append({
                    "scene": scene,
                    "indice": indice,
                    "zone": nom_zone,
                    "validite_pct": validite,
                    "minimum": minimum,
                    "maximum": maximum,
                    "moyenne": moyenne,
                    "mediane": mediane,
                    "ecart_type": ecart_type,
                    "p10": p10,
                    "p90": p90
                })

                print(
                    f"{nom_zone} | "
                    f"valide={validite:6.2f}% | "
                    f"moy={moyenne:8.4f} | "
                    f"med={mediane:8.4f} | "
                    f"std={ecart_type:7.4f}"
                )

df = pd.DataFrame(resultats)
df.to_csv(SORTIE, index=False, encoding="utf-8-sig")

print("\n" + "=" * 70)
print("ANALYSE TERMINEE")
print("Zones analysées :", len(df))
print("Rapport :", SORTIE)
print("=" * 70)
