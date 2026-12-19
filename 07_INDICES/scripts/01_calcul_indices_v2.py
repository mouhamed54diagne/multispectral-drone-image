
from pathlib import Path
import csv
import numpy as np
import rasterio

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

ALIGN = ROOT / "06_ALIGNMENT" / "results" / "alignement_ameliore_v2"
OUT = ROOT / "07_INDICES" / "results"

OUT_NDVI = OUT / "NDVI_V2"
OUT_NDRE = OUT / "NDRE_V2"
OUT_REPORT = OUT / "rapports"

for folder in (OUT_NDVI, OUT_NDRE, OUT_REPORT):
    folder.mkdir(parents=True, exist_ok=True)

NIR_DIR = ALIGN / "NIR"
RED_DIR = ALIGN / "RED"
REG_DIR = ALIGN / "REG"

# ============================================================
# CALCUL D'UN INDICE
# ============================================================

def calculate_index(band_a, band_b):
    denominator = band_a + band_b

    result = np.full(band_a.shape, np.nan, dtype=np.float32)

    valid = (
        np.isfinite(band_a)
        & np.isfinite(band_b)
        & np.isfinite(denominator)
        & (denominator != 0)
    )

    np.divide(
        band_a - band_b,
        denominator,
        out=result,
        where=valid
    )

    # Protection contre les éventuelles erreurs numériques
    result[valid] = np.clip(result[valid], -1.0, 1.0)

    return result, valid


# ============================================================
# TRAITEMENT DES 179 SCENES
# ============================================================

scenes = sorted(
    p.stem.split("_")[0]
    for p in NIR_DIR.glob("*_NIR_ALIGNE.TIF")
)

rapport = []
erreurs = []

print("=" * 65)
print("CALCUL NDVI V2 ET NDRE V2")
print("=" * 65)
print("Scenes trouvees :", len(scenes))

for i, scene in enumerate(scenes, 1):

    print(f"\n[{i}/{len(scenes)}] Scene {scene}")

    nir_path = NIR_DIR / f"{scene}_NIR_ALIGNE.TIF"
    red_path = RED_DIR / f"{scene}_RED_ALIGNE.TIF"
    reg_path = REG_DIR / f"{scene}_REG_ALIGNE.TIF"

    try:
        for path in (nir_path, red_path, reg_path):
            if not path.exists():
                raise FileNotFoundError(f"Fichier absent : {path.name}")

        with rasterio.open(nir_path) as nir_src, \
             rasterio.open(red_path) as red_src, \
             rasterio.open(reg_path) as reg_src:

            if not (
                nir_src.shape == red_src.shape == reg_src.shape
            ):
                raise ValueError("Dimensions differentes entre bandes")

            if not (
                nir_src.transform == red_src.transform == reg_src.transform
            ):
                raise ValueError("Transformations spatiales differentes")

            nir = nir_src.read(1).astype(np.float32)
            red = red_src.read(1).astype(np.float32)
            reg = reg_src.read(1).astype(np.float32)

            profile = nir_src.profile.copy()
            profile.update(
                driver="GTiff",
                dtype="float32",
                count=1,
                nodata=np.nan,
                compress="deflate"
            )

            # NDVI = (NIR - RED) / (NIR + RED)
            ndvi, valid_ndvi = calculate_index(nir, red)

            # NDRE = (NIR - REG) / (NIR + REG)
            ndre, valid_ndre = calculate_index(nir, reg)

            ndvi_path = OUT_NDVI / f"{scene}_NDVI_V2.TIF"
            ndre_path = OUT_NDRE / f"{scene}_NDRE_V2.TIF"

            with rasterio.open(ndvi_path, "w", **profile) as dst:
                dst.write(ndvi, 1)

            with rasterio.open(ndre_path, "w", **profile) as dst:
                dst.write(ndre, 1)

            def stats(array, valid):
                values = array[valid]
                return {
                    "moyenne": float(np.mean(values)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                    "pixels_valides": int(values.size),
                    "pixels_invalides": int(valid.size - values.size)
                }

            s_ndvi = stats(ndvi, valid_ndvi)
            s_ndre = stats(ndre, valid_ndre)

            rapport.append({
                "scene": scene,
                "NDVI_moyenne": s_ndvi["moyenne"],
                "NDVI_min": s_ndvi["min"],
                "NDVI_max": s_ndvi["max"],
                "NDVI_pixels_valides": s_ndvi["pixels_valides"],
                "NDVI_pixels_invalides": s_ndvi["pixels_invalides"],
                "NDRE_moyenne": s_ndre["moyenne"],
                "NDRE_min": s_ndre["min"],
                "NDRE_max": s_ndre["max"],
                "NDRE_pixels_valides": s_ndre["pixels_valides"],
                "NDRE_pixels_invalides": s_ndre["pixels_invalides"],
                "statut": "OK"
            })

            print(
                f"  NDVI moyen : {s_ndvi['moyenne']:.4f} | "
                f"NDRE moyen : {s_ndre['moyenne']:.4f}"
            )

    except Exception as e:
        erreurs.append({
            "scene": scene,
            "erreur": str(e)
        })
        print("  ERREUR :", e)


# ============================================================
# SAUVEGARDE DES RAPPORTS
# ============================================================

rapport_path = OUT_REPORT / "rapport_indices_v2.csv"

if rapport:
    with open(rapport_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rapport[0].keys())
        writer.writeheader()
        writer.writerows(rapport)

erreurs_path = OUT_REPORT / "erreurs_indices_v2.csv"

with open(erreurs_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["scene", "erreur"]
    )
    writer.writeheader()
    writer.writerows(erreurs)

print("\n" + "=" * 65)
print("BILAN FINAL")
print("=" * 65)
print("Scenes trouvees :", len(scenes))
print("Scenes traitees :", len(rapport))
print("Erreurs         :", len(erreurs))
print("NDVI generes    :", len(list(OUT_NDVI.glob("*.TIF"))))
print("NDRE generes    :", len(list(OUT_NDRE.glob("*.TIF"))))
print("Rapport         :", rapport_path)
print("=" * 65)
