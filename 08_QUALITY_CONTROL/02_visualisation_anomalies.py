
from pathlib import Path

import numpy as np
import rasterio
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent

NDVI_DIR = ROOT / "07_INDICES" / "NDVI"
NDRE_DIR = ROOT / "07_INDICES" / "NDRE"

OUTPUT_DIR = (
    ROOT / "08_QUALITY_CONTROL"
    / "results" / "controle_indices"
    / "inspection_anomalies"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SCENES = ["0000", "0001", "0011", "0012", "0096"]


def lire_indice(path):
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32)

    data[~np.isfinite(data)] = np.nan
    return data


print("=" * 65)
print("INSPECTION VISUELLE DES SCENES ATYPIQUES")
print("=" * 65)

for scene in SCENES:

    fichier_ndvi = NDVI_DIR / f"NDVI_{scene}.TIF"
    fichier_ndre = NDRE_DIR / f"NDRE_{scene}.TIF"

    if not fichier_ndvi.exists() or not fichier_ndre.exists():
        print(f"[ERREUR] Fichiers manquants pour la scène {scene}")
        continue

    ndvi = lire_indice(fichier_ndvi)
    ndre = lire_indice(fichier_ndre)

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    for ax, data, nom in [
        (axes[0], ndvi, "NDVI"),
        (axes[1], ndre, "NDRE")
    ]:
        image = ax.imshow(
            data,
            cmap="RdYlGn",
            vmin=-1,
            vmax=1
        )

        ax.set_title(f"{nom} - Scène {scene}")
        ax.set_axis_off()

        fig.colorbar(
            image,
            ax=ax,
            fraction=0.046,
            pad=0.04
        )

        valeurs = data[np.isfinite(data)]

        if valeurs.size:
            print(
                f"Scène {scene} | {nom} | "
                f"moyenne={np.mean(valeurs):.4f} | "
                f"médiane={np.median(valeurs):.4f} | "
                f"min={np.min(valeurs):.4f} | "
                f"max={np.max(valeurs):.4f}"
            )

    fig.suptitle(
        f"Inspection des indices multispectraux - Scène {scene}",
        fontsize=14
    )

    plt.tight_layout()

    sortie = OUTPUT_DIR / f"inspection_{scene}.png"
    plt.savefig(sortie, dpi=180, bbox_inches="tight")
    plt.close()

    print(f"[OK] Carte créée : {sortie}")

print("\nInspection terminée.")
print("Dossier :", OUTPUT_DIR)
