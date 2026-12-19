
import csv
import numpy as np
import rasterio
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CSV_FILE = ROOT / "03_CALIBRATION" / "results" / "parametres_calibration_716_images.csv"

INPUT_DIR = ROOT / "03_CALIBRATION" / "results" / "radiance"

OUTPUT_DIR = ROOT / "04_VIGNETTING" / "results" / "corrigees"

REPORT_FILE = ROOT / "04_VIGNETTING" / "results" / "rapport_vignettage.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def parse_numbers(value):
    return [
        float(v.strip())
        for v in value.split(",")
        if v.strip()
    ]

def parse_order(value):
    numbers = [
        int(v.strip())
        for v in value.split(",")
        if v.strip()
    ]

    if len(numbers) % 2 != 0:
        raise ValueError("Nombre d'exposants incorrect.")

    return list(zip(numbers[::2], numbers[1::2]))

def create_vignetting_map(width, height, coefficients, orders):

    if len(coefficients) != len(orders):
        raise ValueError("Nombre de coefficients et exposants différent.")

    # Coordonnées normalisées selon la convention Pix4D
    x = np.arange(width, dtype=np.float64) / width
    y = np.arange(height, dtype=np.float64) / height

    X, Y = np.meshgrid(x, y)

    vignette = np.zeros((height, width), dtype=np.float64)

    for coefficient, (n, m) in zip(coefficients, orders):
        vignette += coefficient * (X ** n) * (Y ** m)

    return vignette

def main():

    print("=" * 60)
    print("CORRECTION DU VIGNETTAGE - PARROT SEQUOIA")
    print("=" * 60)

    with open(CSV_FILE, "r", encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))

    print(f"Images repertoriees : {len(records)}")

    # Vérification préalable de tous les fichiers
    for record in records:
        filename = record["filename"]
        input_file = INPUT_DIR / filename

        if not input_file.exists():
            raise FileNotFoundError(
                f"Image de radiance introuvable : {input_file}"
            )

        coefficients = parse_numbers(
            record["vignetting_polynomial"]
        )

        orders = parse_order(
            record["vignetting_order"]
        )

        if len(coefficients) != 15 or len(orders) != 15:
            raise ValueError(
                f"Paramètres vignettage incorrects : {filename}"
            )

    print("Verification des fichiers : OK")
    print("Verification des polynomes : OK")

    report = []
    success = 0
    errors = 0

    for index, record in enumerate(records, start=1):

        filename = record["filename"]
        input_file = INPUT_DIR / filename
        output_file = OUTPUT_DIR / filename

        try:

            coefficients = parse_numbers(
                record["vignetting_polynomial"]
            )

            orders = parse_order(
                record["vignetting_order"]
            )

            with rasterio.open(input_file) as src:

                radiance = src.read(1).astype(np.float32)

                height, width = radiance.shape

                if width != int(record["width"]):
                    raise ValueError("Largeur incoherente.")

                if height != int(record["height"]):
                    raise ValueError("Hauteur incoherente.")

                vignette = create_vignetting_map(
                    width,
                    height,
                    coefficients,
                    orders
                )

                if not np.all(np.isfinite(vignette)):
                    raise ValueError("Carte de vignettage non finie.")

                if np.min(vignette) <= 0:
                    raise ValueError("Facteur de vignettage nul ou negatif.")

                valid = np.isfinite(radiance)

                corrected = np.full(
                    radiance.shape,
                    np.nan,
                    dtype=np.float32
                )

                corrected[valid] = (
                    radiance[valid] / vignette[valid]
                ).astype(np.float32)

                profile = src.profile.copy()

                profile.update(
                    driver="GTiff",
                    dtype="float32",
                    count=1,
                    nodata=np.nan,
                    compress="deflate",
                    predictor=3
                )

                with rasterio.open(
                    output_file,
                    "w",
                    **profile
                ) as dst:

                    dst.write(corrected, 1)

                valid_values = corrected[valid]

                report.append({
                    "filename": filename,
                    "band": record["band"],
                    "vignetting_min": float(np.min(vignette)),
                    "vignetting_max": float(np.max(vignette)),
                    "radiance_mean_before": float(
                        np.mean(radiance[valid])
                    ),
                    "radiance_mean_after": float(
                        np.mean(valid_values)
                    ),
                    "pixels_valides": int(np.sum(valid)),
                    "status": "SUCCESS"
                })

                success += 1

        except Exception as e:

            errors += 1

            report.append({
                "filename": filename,
                "band": record["band"],
                "status": "ERROR",
                "error": str(e)
            })

        if index % 20 == 0 or index == len(records):
            print(
                f"Progression : {index}/{len(records)} "
                f"| Reussies : {success} "
                f"| Erreurs : {errors}"
            )

    # Rapport CSV
    fieldnames = sorted({
        key
        for row in report
        for key in row.keys()
    })

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(report)

    print("\n" + "=" * 60)
    print("BILAN DE LA CORRECTION DU VIGNETTAGE")
    print("=" * 60)

    print(f"Images traitees : {success}")
    print(f"Erreurs : {errors}")
    print(f"Resultats : {OUTPUT_DIR}")
    print(f"Rapport : {REPORT_FILE}")

    if errors == 0:
        print("\nCORRECTION TERMINEE SANS ERREUR.")
    else:
        print("\nATTENTION : certaines images ont echoue.")

if __name__ == "__main__":
    main()
