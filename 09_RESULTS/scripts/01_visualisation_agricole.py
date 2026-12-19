
from pathlib import Path
import re
import csv
import warnings

import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

RGB_DIR = ROOT / "01_DATA" / "ORIGINAL"
NDVI_DIR = ROOT / "07_INDICES" / "NDVI"
NDRE_DIR = ROOT / "07_INDICES" / "NDRE"

OUTPUT_DIR = ROOT / "09_RESULTS" / "visualisations_agricoles"
PNG_DIR = OUTPUT_DIR / "images"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PNG_DIR.mkdir(parents=True, exist_ok=True)

PDF_PATH = OUTPUT_DIR / "comparaison_RGB_NDVI_NDRE.pdf"
CSV_PATH = OUTPUT_DIR / "statistiques_visualisations.csv"

# Echelles fixes pour conserver les mêmes couleurs
# entre les différentes scènes.
NDVI_MIN = -0.75
NDVI_MAX = 0.95

NDRE_MIN = -0.65
NDRE_MAX = 0.75

# ============================================================
# RECHERCHE DES IMAGES RGB
# ============================================================

print("=" * 65)
print("VISUALISATION AGRICOLE : RGB / NDVI / NDRE")
print("=" * 65)

rgb_files = {}

for path in RGB_DIR.rglob("*"):
    if path.suffix.lower() not in [".jpg", ".jpeg"]:
        continue

    match = re.search(r"_(\d{4})_RGB$", path.stem, re.IGNORECASE)

    if match:
        scene = match.group(1)
        rgb_files[scene] = path

# Recherche des indices
ndvi_files = {}
ndre_files = {}

for path in NDVI_DIR.glob("*"):
    match = re.search(r"NDVI_(\d{4})$", path.stem, re.IGNORECASE)
    if match:
        ndvi_files[match.group(1)] = path

for path in NDRE_DIR.glob("*"):
    match = re.search(r"NDRE_(\d{4})$", path.stem, re.IGNORECASE)
    if match:
        ndre_files[match.group(1)] = path

scenes = sorted(
    set(rgb_files.keys())
    & set(ndvi_files.keys())
    & set(ndre_files.keys())
)

print(f"Images RGB trouvees : {len(rgb_files)}")
print(f"Images NDVI trouvees : {len(ndvi_files)}")
print(f"Images NDRE trouvees : {len(ndre_files)}")
print(f"Scenes completes : {len(scenes)}")

if not scenes:
    raise RuntimeError("Aucune scene commune trouvee.")

# ============================================================
# FONCTIONS
# ============================================================

def lire_indice(path):
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32)

        if src.nodata is not None:
            data[data == src.nodata] = np.nan

        data[~np.isfinite(data)] = np.nan

    return data


def statistiques(data):
    valid = data[np.isfinite(data)]

    if valid.size == 0:
        return {
            "pixels_valides": 0,
            "minimum": np.nan,
            "maximum": np.nan,
            "moyenne": np.nan,
            "mediane": np.nan,
        }

    return {
        "pixels_valides": int(valid.size),
        "minimum": float(np.min(valid)),
        "maximum": float(np.max(valid)),
        "moyenne": float(np.mean(valid)),
        "mediane": float(np.median(valid)),
    }


def creer_planche(scene, rgb_path, ndvi_path, ndre_path):
    # RGB originale
    with Image.open(rgb_path) as img:
        rgb = np.asarray(img.convert("RGB"))

    # Indices calcules
    ndvi = lire_indice(ndvi_path)
    ndre = lire_indice(ndre_path)

    stats_ndvi = statistiques(ndvi)
    stats_ndre = statistiques(ndre)

    # --------------------------------------------------------
    # CREATION DE LA FIGURE
    # --------------------------------------------------------

    fig, axes = plt.subplots(1, 3, figsize=(17, 7))

    fig.suptitle(
        f"ANALYSE MULTISPECTRALE AGRICOLE - SCENE {scene}",
        fontsize=17,
        fontweight="bold",
        y=0.97
    )

    # RGB
    axes[0].imshow(rgb)
    axes[0].set_title(
        "IMAGE RGB\nCouleurs naturelles",
        fontsize=13,
        fontweight="bold"
    )
    axes[0].axis("off")

    # NDVI
    im1 = axes[1].imshow(
        np.ma.masked_invalid(ndvi),
        cmap="RdYlGn",
        vmin=NDVI_MIN,
        vmax=NDVI_MAX
    )

    axes[1].set_title(
        f"NDVI\nMoyenne : {stats_ndvi['moyenne']:.3f}",
        fontsize=13,
        fontweight="bold"
    )
    axes[1].axis("off")

    cb1 = fig.colorbar(
        im1,
        ax=axes[1],
        fraction=0.046,
        pad=0.03
    )
    cb1.set_label("NDVI", fontsize=11)

    # NDRE
    im2 = axes[2].imshow(
        np.ma.masked_invalid(ndre),
        cmap="RdYlGn",
        vmin=NDRE_MIN,
        vmax=NDRE_MAX
    )

    axes[2].set_title(
        f"NDRE\nMoyenne : {stats_ndre['moyenne']:.3f}",
        fontsize=13,
        fontweight="bold"
    )
    axes[2].axis("off")

    cb2 = fig.colorbar(
        im2,
        ax=axes[2],
        fraction=0.046,
        pad=0.03
    )
    cb2.set_label("NDRE", fontsize=11)

    # --------------------------------------------------------
    # LEGENDE ET PRECAUTIONS D'INTERPRETATION
    # --------------------------------------------------------

    fig.text(
        0.5,
        0.105,
        "Lecture indicative : rouge = valeurs faibles ; "
        "jaune = valeurs intermediaires ; vert = valeurs elevees.",
        ha="center",
        fontsize=10
    )

    fig.text(
        0.5,
        0.065,
        "NDVI : indicateur de couverture et de vigueur vegetale. "
        "NDRE : indicateur complementaire sensible au red-edge.",
        ha="center",
        fontsize=9
    )

    fig.text(
        0.5,
        0.025,
        "Ces indices sont des indicateurs d'observation, "
        "pas un diagnostic agronomique a eux seuls.",
        ha="center",
        fontsize=9,
        style="italic"
    )

    plt.tight_layout(rect=[0, 0.14, 1, 0.92])

    # Sauvegarde PNG
    png_path = PNG_DIR / f"comparaison_scene_{scene}.png"

    fig.savefig(
        png_path,
        dpi=150,
        bbox_inches="tight"
    )

    return fig, stats_ndvi, stats_ndre, png_path


# ============================================================
# TRAITEMENT DE TOUTES LES SCENES
# ============================================================

rapport = []
nombre_erreurs = 0

with PdfPages(PDF_PATH) as pdf:

    for i, scene in enumerate(scenes, start=1):

        print(f"\n[{i}/{len(scenes)}] Scene {scene}")

        try:
            fig, sn, sr, png_path = creer_planche(
                scene,
                rgb_files[scene],
                ndvi_files[scene],
                ndre_files[scene]
            )

            pdf.savefig(fig)
            plt.close(fig)

            rapport.append({
                "scene": scene,
                "rgb": str(rgb_files[scene]),
                "ndvi": str(ndvi_files[scene]),
                "ndre": str(ndre_files[scene]),
                "ndvi_moyenne": sn["moyenne"],
                "ndvi_minimum": sn["minimum"],
                "ndvi_maximum": sn["maximum"],
                "ndvi_mediane": sn["mediane"],
                "ndvi_pixels_valides": sn["pixels_valides"],
                "ndre_moyenne": sr["moyenne"],
                "ndre_minimum": sr["minimum"],
                "ndre_maximum": sr["maximum"],
                "ndre_mediane": sr["mediane"],
                "ndre_pixels_valides": sr["pixels_valides"],
                "image_png": str(png_path)
            })

            print("   OK - planche creee")

        except Exception as e:
            nombre_erreurs += 1
            print(f"   ERREUR : {e}")

# ============================================================
# RAPPORT CSV
# ============================================================

if rapport:
    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=rapport[0].keys(),
            delimiter=";"
        )
        writer.writeheader()
        writer.writerows(rapport)

# ============================================================
# BILAN
# ============================================================

print("\n" + "=" * 65)
print("BILAN DE LA VISUALISATION")
print("=" * 65)

print(f"Scenes disponibles : {len(scenes)}")
print(f"Planches creees : {len(rapport)}")
print(f"Erreurs : {nombre_erreurs}")

print("\nDOSSIERS DE SORTIE :")
print(f"Images PNG : {PNG_DIR}")
print(f"PDF : {PDF_PATH}")
print(f"Statistiques : {CSV_PATH}")

print("\nVISUALISATION TERMINEE.")
