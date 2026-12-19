
import csv
import numpy as np
import rasterio
import cv2

from pathlib import Path


# ============================================================
# CORRECTION FISHEYE - TEST SUR UNE IMAGE PARROT SEQUOIA
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

METADATA_CSV = (
    ROOT / "03_CALIBRATION" / "results"
    / "parametres_calibration_716_images.csv"
)

INPUT_DIR = (
    ROOT / "04_VIGNETTING" / "results" / "corrigees"
)

OUTPUT_DIR = (
    ROOT / "05_FISHEYE" / "results" / "test"
)

SCENE = "0000"
BAND = "GRE"

# Taille physique d'un pixel du capteur Sequoia
PIXEL_SIZE_MM = 0.00375


def parse_values(value):
    return np.array(
        [float(v.strip()) for v in value.split(",")],
        dtype=np.float64
    )


def load_metadata():
    with open(METADATA_CSV, "r", encoding="utf-8-sig",
              newline="") as f:
        rows = csv.DictReader(f)

        for row in rows:
            if row["scene"] == SCENE and row["band"] == BAND:
                return row

    raise ValueError("Metadonnees introuvables.")


def main():

    print("=" * 60)
    print("TEST CORRECTION DISTORSION FISHEYE - PARROT SEQUOIA")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = load_metadata()

    filename = metadata["filename"]
    input_path = INPUT_DIR / filename

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    width = int(metadata["width"])
    height = int(metadata["height"])

    affine = parse_values(metadata["fisheye_affine"])
    polynomial = parse_values(metadata["fisheye_polynomial"])
    principal_mm = parse_values(metadata["principal_point"])

    if len(affine) != 4 or len(polynomial) != 4:
        raise ValueError("Parametres fisheye incomplets.")

    # Matrice affine symetrique :
    # les deux coefficients diagonaux donnent la focale en pixels.
    if not np.isclose(affine[0], affine[3], rtol=1e-5):
        raise ValueError("Matrice affine non symetrique : verification necessaire.")

    if not np.isclose(affine[1], 0, atol=1e-8):
        raise ValueError("Coefficient affine hors diagonale non nul.")

    if not np.isclose(affine[2], 0, atol=1e-8):
        raise ValueError("Coefficient affine hors diagonale non nul.")

    focal_px = 2.0 * affine[0] / np.pi

    # Conversion du point principal de millimetres en pixels.
    cx = principal_mm[0] / PIXEL_SIZE_MM
    cy = principal_mm[1] / PIXEL_SIZE_MM

    print("\nPARAMETRES")
    print(f"Image : {filename}")
    print(f"Dimensions : {width} x {height}")
    print(f"Focale calculee : {focal_px:.4f} pixels")
    print(f"Centre optique : ({cx:.3f}, {cy:.3f}) pixels")
    print(f"Polynome : {polynomial}")

    with rasterio.open(input_path) as src:

        if src.width != width or src.height != height:
            raise ValueError("Dimensions TIFF differentes des metadonnees.")

        image = src.read(1).astype(np.float32)
        profile = src.profile.copy()

    # Grille des pixels de l'image de sortie.
    x, y = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64)
    )

    dx = x - cx
    dy = y - cy

    radius = np.sqrt(dx ** 2 + dy ** 2)

    # Angle alpha normalise.
    alpha = (2.0 / np.pi) * np.arctan(radius / focal_px)

    # Polynome de distorsion.
    beta = (
        polynomial[0]
        + polynomial[1] * alpha
        + polynomial[2] * alpha ** 2
        + polynomial[3] * alpha ** 3
    )

    # Facteur radial inverse pour le remappage.
    scale = np.ones_like(radius)

    nonzero = radius > 1e-10

    scale[nonzero] = (
        np.pi * focal_px * np.tan(beta[nonzero])
        / (2.0 * radius[nonzero])
    )

    map_x = (cx + dx * scale).astype(np.float32)
    map_y = (cy + dy * scale).astype(np.float32)

    if not np.all(np.isfinite(map_x)) or not np.all(np.isfinite(map_y)):
        raise ValueError("Coordonnees de remappage invalides.")

    # Transformation inverse avec interpolation bilineaire.
    corrected = cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float("nan")
    )

    valid = np.isfinite(corrected)
    valid_pct = 100.0 * np.count_nonzero(valid) / corrected.size

    output_path = OUTPUT_DIR / (
        Path(filename).stem + "_FISHEYE.TIF"
    )

    profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        nodata=np.nan,
        compress="deflate",
        predictor=3
    )

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(corrected.astype(np.float32), 1)

    print("\nBILAN DU TEST")
    print(f"Pixels valides : {valid_pct:.3f} %")
    print(f"Minimum : {np.nanmin(corrected):.6f}")
    print(f"Maximum : {np.nanmax(corrected):.6f}")
    print(f"Moyenne : {np.nanmean(corrected):.6f}")
    print(f"Fichier : {output_path}")

    print("\nTEST TERMINE.")
    print("Ne pas lancer les 716 images avant validation visuelle.")


if __name__ == "__main__":
    main()
