
from pathlib import Path

import numpy as np
import rasterio
import matplotlib.pyplot as plt

ROOT = Path(r"C:\Users\diagn\Multispectral_Drone_Project_V2")

ORIGINAL = ROOT / "01_DATA" / "ORIGINAL" / "IMG_191106_100048_0000_GRE.TIF"

CORRIGEE = ROOT / "05_FISHEYE" / "results" / "corrigees" / "IMG_191106_100048_0000_GRE_FISHEYE.TIF"

SORTIE = ROOT / "09_RESULTS" / "visualisations" / "COMPARAISON_GRE_0000.png"


def lire_tiff(path):
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    with rasterio.open(path) as src:
        image = src.read(1).astype(np.float32)
        print(f"{path.name}")
        print(f"  Dimensions : {src.width} x {src.height}")
        print(f"  Type : {src.dtypes[0]}")
        print(f"  Min / Max : {np.nanmin(image):.4f} / {np.nanmax(image):.4f}")

    image[~np.isfinite(image)] = np.nan
    return image


def contraste(image):
    pixels = image[np.isfinite(image)]
    p2, p98 = np.percentile(pixels, [2, 98])

    if p98 <= p2:
        raise ValueError("Contraste invalide.")

    return np.clip((image - p2) / (p98 - p2), 0, 1)


def main():
    print("LECTURE DES DEUX IMAGES")
    originale = lire_tiff(ORIGINAL)
    corrigee = lire_tiff(CORRIGEE)

    if originale.shape != corrigee.shape:
        raise ValueError("Les deux images n'ont pas les mêmes dimensions.")

    print("\nCREATION DE LA COMPARAISON")

    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 7),
        gridspec_kw={"width_ratios": [1, 0.035, 1]}
    )

    axes[0].imshow(contraste(originale), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("GRE originale — sans correction", fontsize=13)
    axes[0].axis("off")

    axes[1].set_facecolor("#777777")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    for spine in axes[1].spines.values():
        spine.set_visible(False)

    axes[2].imshow(contraste(corrigee), cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("GRE — après les trois corrections", fontsize=13)
    axes[2].axis("off")

    fig.suptitle(
        "Comparaison de la scène 0000 — bande GRE",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(SORTIE, dpi=300, bbox_inches="tight")
    plt.close()

    print("\nCOMPARAISON CREEE AVEC SUCCES")
    print(SORTIE)


if __name__ == "__main__":
    main()
