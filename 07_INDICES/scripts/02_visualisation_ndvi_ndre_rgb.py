
from pathlib import Path
import re

import numpy as np
import rasterio
import matplotlib.pyplot as plt
from PIL import Image

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

NDVI_DIR = ROOT / "07_INDICES" / "results" / "NDVI_V2"
NDRE_DIR = ROOT / "07_INDICES" / "results" / "NDRE_V2"
RGB_DIR = ROOT / "01_DATA" / "ORIGINAL"

OUT_DIR = ROOT / "09_RESULTS" / "visualisations" / "NDVI_NDRE_RGB_V2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# RECHERCHE DES SCENES RGB
# ============================================================

rgb_files = {}

for path in RGB_DIR.rglob("*"):
    if path.is_file():
        match = re.search(r"_(\d{4})_RGB\.JPG$", path.name, re.IGNORECASE)
        if match:
            rgb_files[match.group(1)] = path

ndvi_files = {
    p.name.replace("_NDVI_V2.TIF", ""): p
    for p in NDVI_DIR.glob("*_NDVI_V2.TIF")
}

ndre_files = {
    p.name.replace("_NDRE_V2.TIF", ""): p
    for p in NDRE_DIR.glob("*_NDRE_V2.TIF")
}

scenes = sorted(
    set(ndvi_files) & set(ndre_files) & set(rgb_files)
)

print("=" * 65)
print("VISUALISATION NDVI - NDRE - RGB : TOUTES LES SCENES")
print("=" * 65)
print("Scenes NDVI :", len(ndvi_files))
print("Scenes NDRE :", len(ndre_files))
print("Photos RGB  :", len(rgb_files))
print("Scenes communes :", len(scenes))

# ============================================================
# LECTURE DES INDICES
# ============================================================

def read_index(path):
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32)

        if src.nodata is not None and np.isfinite(src.nodata):
            data[data == src.nodata] = np.nan

        data[~np.isfinite(data)] = np.nan

    return data


# ============================================================
# TRAITEMENT
# ============================================================

success = 0
errors = []

for i, scene in enumerate(scenes, 1):

    print(f"\n[{i}/{len(scenes)}] Scene {scene}")

    try:
        ndvi = read_index(ndvi_files[scene])
        ndre = read_index(ndre_files[scene])

        if ndvi.shape != ndre.shape:
            raise ValueError("Dimensions NDVI et NDRE differentes")

        with Image.open(rgb_files[scene]) as img:
            rgb = img.convert("RGB")
            rgb = rgb.resize(
                (ndvi.shape[1], ndvi.shape[0]),
                Image.Resampling.LANCZOS
            )
            rgb = np.asarray(rgb)

        # Figure trois panneaux
        fig, axes = plt.subplots(1, 3, figsize=(19, 7))

        im1 = axes[0].imshow(
            ndvi,
            cmap="RdYlGn",
            vmin=-1,
            vmax=1
        )
        axes[0].set_title("NDVI - V2", fontsize=14, fontweight="bold")
        axes[0].axis("off")
        fig.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.03)

        im2 = axes[1].imshow(
            ndre,
            cmap="RdYlGn",
            vmin=-1,
            vmax=1
        )
        axes[1].set_title("NDRE - V2", fontsize=14, fontweight="bold")
        axes[1].axis("off")
        fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.03)

        axes[2].imshow(rgb)
        axes[2].set_title("RGB original", fontsize=14, fontweight="bold")
        axes[2].axis("off")

        fig.suptitle(
            f"Visualisation multispectrale - Scene {scene}",
            fontsize=17,
            fontweight="bold"
        )

        plt.tight_layout()

        output = OUT_DIR / f"scene_{scene}_NDVI_NDRE_RGB.png"

        fig.savefig(
            output,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)
        success += 1

        print("  OK :", output.name)

    except Exception as e:
        errors.append({
            "scene": scene,
            "erreur": str(e)
        })
        plt.close("all")
        print("  ERREUR :", e)

# ============================================================
# BILAN
# ============================================================

print("\n" + "=" * 65)
print("BILAN FINAL")
print("=" * 65)
print("Scenes communes :", len(scenes))
print("Figures generees :", success)
print("Erreurs :", len(errors))
print("Dossier :", OUT_DIR)
print("=" * 65)

if errors:
    import csv

    error_path = OUT_DIR / "erreurs_visualisation.csv"

    with open(error_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["scene", "erreur"]
        )
        writer.writeheader()
        writer.writerows(errors)
