
from pathlib import Path
import numpy as np
import rasterio
import matplotlib.pyplot as plt

# Projet
ROOT = Path(r"C:\Users\diagn\Multispectral_Drone_Project_V2")

# Scene 0000 - bande GRE
original_path = (
    ROOT / "01_DATA" / "ORIGINAL" /
    "IMG_191106_100048_0000_GRE.TIF"
)

corrected_path = (
    ROOT / "05_FISHEYE" / "results" / "corrigees" /
    "IMG_191106_100048_0000_GRE_FISHEYE.TIF"
)

# Dossier de sortie
output_dir = ROOT / "09_RESULTS" / "visualisations" / "COMPARAISON_CORRECTIONS"
output_dir.mkdir(parents=True, exist_ok=True)


def load_image(path):
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32)


def save_grayscale(image, output_path, title):
    valid = np.isfinite(image)

    p2, p98 = np.percentile(image[valid], [2, 98])

    plt.figure(figsize=(10, 7))
    plt.imshow(image, cmap="gray", vmin=p2, vmax=p98)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


# Vérification des fichiers
if not original_path.exists():
    raise FileNotFoundError(f"Original introuvable : {original_path}")

if not corrected_path.exists():
    raise FileNotFoundError(f"Image corrigée introuvable : {corrected_path}")

# Chargement
original = load_image(original_path)
corrected = load_image(corrected_path)

# Export des deux images
save_grayscale(
    original,
    output_dir / "scene_0000_GRE_ORIGINAL.png",
    "Original Image - Scene 0000 GRE"
)

save_grayscale(
    corrected,
    output_dir / "scene_0000_GRE_FULLY_CORRECTED.png",
    "Fully Corrected Image - Scene 0000 GRE"
)

print("COMPARISON EXPORT COMPLETED")
print(f"Original shape: {original.shape}")
print(f"Corrected shape: {corrected.shape}")
print(f"Output folder: {output_dir}")
