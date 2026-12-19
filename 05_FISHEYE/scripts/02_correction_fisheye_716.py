
import csv
import gc
import numpy as np
import rasterio
import cv2

from pathlib import Path


# ============================================================
# CORRECTION FISHEYE - PARROT SEQUOIA
# TRAITEMENT DES 716 IMAGES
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
    ROOT / "05_FISHEYE" / "results" / "corrigees"
)

REPORT_PATH = (
    ROOT / "05_FISHEYE" / "results"
    / "rapport_fisheye.csv"
)

# Taille physique d'un pixel du capteur Sequoia (mm)
PIXEL_SIZE_MM = 0.00375

EXPECTED_IMAGES = 716


def parse_values(value):
    return np.array(
        [float(v.strip()) for v in value.split(",")],
        dtype=np.float64
    )


def load_metadata():

    if not METADATA_CSV.exists():
        raise FileNotFoundError(
            f"CSV introuvable : {METADATA_CSV}"
        )

    metadata = {}

    with open(
        METADATA_CSV,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row in reader:

            filename = row["filename"]

            if filename in metadata:
                raise ValueError(
                    f"Metadonnees en double : {filename}"
                )

            metadata[filename] = row

    return metadata


def build_remap(width, height, affine, polynomial, principal):

    if len(affine) != 4:
        raise ValueError("Matrice affine invalide.")

    if len(polynomial) != 4:
        raise ValueError("Polynome fisheye invalide.")

    if len(principal) != 2:
        raise ValueError("Point principal invalide.")

    # Vérification de la matrice affine.
    if not np.isclose(affine[1], 0, atol=1e-8):
        raise ValueError("Coefficient affine hors diagonale non nul.")

    if not np.isclose(affine[2], 0, atol=1e-8):
        raise ValueError("Coefficient affine hors diagonale non nul.")

    if not np.isclose(affine[0], affine[3], rtol=1e-5):
        raise ValueError("Parametres affines incoherents.")

    focal_px = 2.0 * affine[0] / np.pi

    if focal_px <= 0:
        raise ValueError("Distance focale invalide.")

    # Conversion du point principal en pixels.
    cx = principal[0] / PIXEL_SIZE_MM
    cy = principal[1] / PIXEL_SIZE_MM

    # Coordonnées des pixels de sortie.
    x, y = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64)
    )

    dx = x - cx
    dy = y - cy

    radius = np.sqrt(dx ** 2 + dy ** 2)

    # Angle normalisé.
    alpha = (
        2.0 / np.pi
    ) * np.arctan(radius / focal_px)

    # Polynôme de distorsion.
    beta = (
        polynomial[0]
        + polynomial[1] * alpha
        + polynomial[2] * alpha ** 2
        + polynomial[3] * alpha ** 3
    )

    # Calcul du remappage inverse.
    scale = np.ones_like(radius)

    nonzero = radius > 1e-10

    scale[nonzero] = (
        np.pi * focal_px * np.tan(beta[nonzero])
        / (2.0 * radius[nonzero])
    )

    map_x = (cx + dx * scale).astype(np.float32)
    map_y = (cy + dy * scale).astype(np.float32)

    if not np.all(np.isfinite(map_x)):
        raise ValueError("Carte map_x invalide.")

    if not np.all(np.isfinite(map_y)):
        raise ValueError("Carte map_y invalide.")

    return map_x, map_y, focal_px, cx, cy


def process_image(filename, metadata):

    row = metadata[filename]

    input_path = INPUT_DIR / filename

    if not input_path.exists():
        raise FileNotFoundError(
            f"Image d'entree absente : {input_path}"
        )

    width = int(row["width"])
    height = int(row["height"])

    affine = parse_values(row["fisheye_affine"])
    polynomial = parse_values(row["fisheye_polynomial"])
    principal = parse_values(row["principal_point"])

    with rasterio.open(input_path) as src:

        if src.width != width or src.height != height:
            raise ValueError(
                "Dimensions differentes des metadonnees."
            )

        image = src.read(1).astype(np.float32)
        profile = src.profile.copy()

    map_x, map_y, focal_px, cx, cy = build_remap(
        width,
        height,
        affine,
        polynomial,
        principal
    )

    corrected = cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float("nan")
    )

    valid = np.isfinite(corrected)
    valid_count = int(np.count_nonzero(valid))

    valid_pct = (
        100.0 * valid_count / corrected.size
    )

    if valid_count == 0:
        raise ValueError("Aucun pixel valide apres correction.")

    output_path = (
        OUTPUT_DIR
        / (Path(filename).stem + "_FISHEYE.TIF")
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

    stats = {
        "scene": row["scene"],
        "band": row["band"],
        "filename": filename,
        "width": width,
        "height": height,
        "focal_px": focal_px,
        "principal_x_px": cx,
        "principal_y_px": cy,
        "pixels_valides": valid_count,
        "pixels_valides_pct": valid_pct,
        "radiance_min": float(np.nanmin(corrected)),
        "radiance_max": float(np.nanmax(corrected)),
        "radiance_mean": float(np.nanmean(corrected)),
        "status": "SUCCESS",
        "output": str(output_path)
    }

    del image, corrected, map_x, map_y
    gc.collect()

    return stats


def main():

    print("=" * 65)
    print("CORRECTION FISHEYE - PARROT SEQUOIA")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = load_metadata()

    input_files = sorted(
        INPUT_DIR.glob("*.TIF")
    )

    print(f"\nImages repertoriees : {len(input_files)}")
    print(f"Metadonnees disponibles : {len(metadata)}")

    if len(input_files) != EXPECTED_IMAGES:
        raise RuntimeError(
            f"Nombre d'images inattendu : {len(input_files)}"
        )

    if len(metadata) != EXPECTED_IMAGES:
        raise RuntimeError(
            f"Nombre de lignes metadata inattendu : {len(metadata)}"
        )

    missing = [
        path.name
        for path in input_files
        if path.name not in metadata
    ]

    if missing:
        raise RuntimeError(
            f"{len(missing)} images sans metadonnees."
        )

    print("Verification des fichiers : OK")
    print("Verification des metadonnees : OK")

    report_rows = []
    errors = 0
    success = 0

    for index, path in enumerate(input_files, start=1):

        filename = path.name

        try:

            result = process_image(filename, metadata)
            report_rows.append(result)
            success += 1

        except Exception as error:

            errors += 1

            report_rows.append({
                "scene": metadata[filename]["scene"],
                "band": metadata[filename]["band"],
                "filename": filename,
                "status": "ERROR",
                "error": str(error)
            })

            print(
                f"\nERREUR : {filename} -> {error}"
            )

        if index % 20 == 0 or index == len(input_files):

            print(
                f"Progression : {index}/{len(input_files)}"
                f" | Reussies : {success}"
                f" | Erreurs : {errors}"
            )

    # Enregistrement du rapport.
    fieldnames = [
        "scene",
        "band",
        "filename",
        "width",
        "height",
        "focal_px",
        "principal_x_px",
        "principal_y_px",
        "pixels_valides",
        "pixels_valides_pct",
        "radiance_min",
        "radiance_max",
        "radiance_mean",
        "status",
        "output",
        "error"
    ]

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(report_rows)

    print("\n" + "=" * 65)
    print("BILAN DE LA CORRECTION FISHEYE")
    print("=" * 65)

    print(f"Images traitees : {success}")
    print(f"Erreurs : {errors}")
    print(f"Resultats : {OUTPUT_DIR}")
    print(f"Rapport : {REPORT_PATH}")

    if errors == 0 and success == EXPECTED_IMAGES:
        print("\nCORRECTION TERMINEE SANS ERREUR.")
    else:
        print("\nTRAITEMENT TERMINE AVEC DES ERREURS.")
        print("Consulter le rapport CSV.")


if __name__ == "__main__":
    main()
