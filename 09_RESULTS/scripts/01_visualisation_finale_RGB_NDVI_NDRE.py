
from pathlib import Path
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from PIL import Image

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(r"C:\Users\diagn\Multispectral_Drone_Project_V2")

RGB_DIRS = [
    ROOT / "01_DATA" / "ORIGINAL",
    ROOT / "01_DATA" / "WORKING",
    ROOT / "01_DATA" / "PROCESSED"
]

NDVI_DIR = ROOT / "07_INDICES" / "results" / "NDVI_V2"
NDRE_DIR = ROOT / "07_INDICES" / "results" / "NDRE_V2"

OUTPUT_DIR = (
    ROOT / "09_RESULTS" / "visualisations" / "COMPARAISON_FINALE"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LECTURE DES IMAGES
# ============================================================

def lire_indice(path):

    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32)
        nodata = src.nodata

    data[~np.isfinite(data)] = np.nan

    if nodata is not None:
        data[data == nodata] = np.nan

    return data


def lire_rgb(path):

    image = Image.open(path).convert("RGB")
    return np.asarray(image)


# ============================================================
# RECHERCHE DE L'IMAGE RGB CORRESPONDANTE
# ============================================================

def trouver_rgb(scene):

    for dossier in RGB_DIRS:

        if not dossier.exists():
            continue

        for path in dossier.rglob("*"):

            if path.suffix.lower() not in [".jpg", ".jpeg"]:
                continue

            # Exemple :
            # IMG_191106_100048_0000_RGB.JPG
            if path.stem.endswith(f"_{scene}_RGB"):
                return path

    return None


# ============================================================
# CONTRASTE ADAPTATIF NDRE
# ============================================================

def contraste_adaptatif(data):

    valeurs = data[np.isfinite(data)]

    if valeurs.size == 0:
        return data

    p2, p98 = np.percentile(valeurs, [2, 98])

    if p98 <= p2:
        return data

    resultat = (data - p2) / (p98 - p2)

    return np.clip(resultat, 0, 1)


# ============================================================
# TRAITEMENT PRINCIPAL
# ============================================================

ndvi_files = sorted(NDVI_DIR.glob("*.tif"))

if not ndvi_files:
    raise FileNotFoundError(
        f"Aucun fichier NDVI trouvé dans : {NDVI_DIR}"
    )

succes = 0
sans_rgb = []
sans_ndre = []
erreurs = []

print("=" * 65)
print("VISUALISATION FINALE RGB - NDVI - NDRE")
print("=" * 65)

for i, ndvi_path in enumerate(ndvi_files, 1):

    try:

        # Numéro de scène
        scene = ndvi_path.stem.split("_")[0]

        print(f"\n[{i}/{len(ndvi_files)}] SCENE {scene}")

        # Recherche NDRE
        ndre_candidates = [
            NDRE_DIR / f"{scene}_NDRE_V2.TIF",
            NDRE_DIR / f"{scene}_NDRE_V2.tif"
        ]

        ndre_path = next(
            (p for p in ndre_candidates if p.exists()),
            None
        )

        if ndre_path is None:
            sans_ndre.append(scene)
            print("  NDRE absent")
            continue

        # Recherche RGB
        rgb_path = trouver_rgb(scene)

        if rgb_path is None:
            sans_rgb.append(scene)
            print("  RGB absent")
            continue

        # Lecture des trois images
        rgb = lire_rgb(rgb_path)
        ndvi = lire_indice(ndvi_path)
        ndre = lire_indice(ndre_path)

        # Vérification des dimensions des indices
        if ndvi.shape != ndre.shape:
            raise ValueError(
                "Dimensions NDVI et NDRE différentes"
            )

        # Contraste adaptatif NDRE
        ndre_affichage = contraste_adaptatif(ndre)

        # Création de la figure
        fig, axes = plt.subplots(
            1, 3,
            figsize=(18, 6)
        )

        # RGB
        axes[0].imshow(rgb)
        axes[0].set_title(
            "IMAGE RGB",
            fontsize=15,
            fontweight="bold"
        )
        axes[0].axis("off")

        # NDVI
        axes[1].imshow(
            ndvi,
            cmap="RdYlGn",
            vmin=-1,
            vmax=1
        )
        axes[1].set_title(
            "NDVI V2",
            fontsize=15,
            fontweight="bold"
        )
        axes[1].axis("off")

        # NDRE
        axes[2].imshow(
            ndre_affichage,
            cmap="RdYlGn",
            vmin=0,
            vmax=1
        )
        axes[2].set_title(
            "NDRE V2 - CONTRASTE ADAPTATIF",
            fontsize=15,
            fontweight="bold"
        )
        axes[2].axis("off")

        # Titre général
        fig.suptitle(
            f"COMPARAISON MULTISPECTRALE - SCENE {scene}",
            fontsize=18,
            fontweight="bold"
        )

        plt.tight_layout()

        # Sauvegarde
        output_path = (
            OUTPUT_DIR /
            f"scene_{scene}_COMPARAISON_FINALE.png"
        )

        plt.savefig(
            output_path,
            dpi=200,
            bbox_inches="tight",
            facecolor="white"
        )

        plt.close(fig)

        succes += 1

        print("  RGB : OK")
        print("  NDVI : OK")
        print("  NDRE : OK")
        print("  COMPARAISON : ENREGISTREE")

    except Exception as e:

        erreurs.append((ndvi_path.name, str(e)))
        print(f"  ERREUR : {e}")


# ============================================================
# RAPPORT FINAL
# ============================================================

rapport = OUTPUT_DIR / "rapport_visualisation.txt"

with open(rapport, "w", encoding="utf-8") as f:

    f.write("RAPPORT DE VISUALISATION FINALE\n")
    f.write("=" * 55 + "\n\n")

    f.write(f"Total NDVI : {len(ndvi_files)}\n")
    f.write(f"Planches générées : {succes}\n")
    f.write(f"Scènes sans RGB : {len(sans_rgb)}\n")
    f.write(f"Scènes sans NDRE : {len(sans_ndre)}\n")
    f.write(f"Erreurs : {len(erreurs)}\n")

    f.write("\nSCENES SANS RGB\n")
    for scene in sans_rgb:
        f.write(scene + "\n")

    f.write("\nSCENES SANS NDRE\n")
    for scene in sans_ndre:
        f.write(scene + "\n")

    f.write("\nERREURS\n")
    for fichier, erreur in erreurs:
        f.write(f"{fichier} : {erreur}\n")


# ============================================================
# BILAN
# ============================================================

print("\n" + "=" * 65)
print("TRAITEMENT TERMINE")
print("=" * 65)

print(f"Total scènes NDVI : {len(ndvi_files)}")
print(f"Planches générées : {succes}")
print(f"Scènes sans RGB : {len(sans_rgb)}")
print(f"Scènes sans NDRE : {len(sans_ndre)}")
print(f"Erreurs : {len(erreurs)}")

print(f"\nRésultats : {OUTPUT_DIR}")

print("=" * 65)
