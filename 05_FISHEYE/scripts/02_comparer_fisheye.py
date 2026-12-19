
import numpy as np
import rasterio
import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

BEFORE = (
    ROOT / "04_VIGNETTING" / "results" / "corrigees"
    / "IMG_191106_100048_0000_GRE.TIF"
)

AFTER = (
    ROOT / "05_FISHEYE" / "results" / "test"
    / "IMG_191106_100048_0000_GRE_FISHEYE.TIF"
)

OUTPUT = (
    ROOT / "05_FISHEYE" / "results" / "test"
    / "comparaison_fisheye.png"
)


def load_image(path):
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32)


def stretch(image):
    valid = image[np.isfinite(image)]

    low, high = np.percentile(valid, [2, 98])

    return np.clip((image - low) / (high - low), 0, 1)


def main():

    print("Chargement des images...")

    before = load_image(BEFORE)
    after = load_image(AFTER)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    axes[0].imshow(stretch(before), cmap="gray")
    axes[0].set_title("AVANT - Correction fisheye")
    axes[0].axis("off")

    axes[1].imshow(stretch(after), cmap="gray")
    axes[1].set_title("APRES - Correction fisheye")
    axes[1].axis("off")

    fig.suptitle(
        "Comparaison de la correction fisheye - Parrot Sequoia",
        fontsize=14
    )

    plt.tight_layout()
    plt.savefig(OUTPUT, dpi=150, bbox_inches="tight")
    plt.show()

    print("\nComparaison enregistree :")
    print(OUTPUT)


if __name__ == "__main__":
    main()
