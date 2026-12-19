
import csv
from pathlib import Path

import cv2
import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "05_FISHEYE" / "results" / "corrigees"
OUTPUT_DIR = ROOT / "06_ALIGNMENT" / "results"

SCENES = ["0000", "0045", "0089", "0134", "0178"]
BANDS = ["GRE", "NIR", "RED", "REG"]

ZONE_SIZE = 320
X_POSITIONS = [0, 480, 960]
Y_POSITIONS = [0, 320, 640]

REFERENCE = "GRE"

OUTPUT_MEASUREMENTS = OUTPUT_DIR / "diagnostic_local_5_scenes.csv"
OUTPUT_AFFINE = OUTPUT_DIR / "analyse_affine_5_scenes.csv"


def find_image(scene, band):
    pattern = f"*_{scene}_{band}_FISHEYE.TIF"
    matches = list(INPUT_DIR.glob(pattern))

    if len(matches) == 1:
        return matches[0]

    if len(matches) == 0:
        raise FileNotFoundError(
            f"Image introuvable : scène {scene}, bande {band}"
        )

    raise RuntimeError(
        f"Plusieurs images trouvées : scène {scene}, bande {band}"
    )


def load_image(path):
    with rasterio.open(path) as src:
        image = src.read(1).astype(np.float32)

    if image.shape != (960, 1280):
        raise ValueError(
            f"Dimensions inattendues pour {path.name} : {image.shape}"
        )

    return image


def create_gradient(image):
    valid = np.isfinite(image)

    if np.count_nonzero(valid) < 100:
        raise ValueError("Image insuffisamment valide.")

    low, high = np.percentile(image[valid], [2, 98])

    if high <= low:
        raise ValueError("Contraste insuffisant.")

    normalized = np.zeros(image.shape, dtype=np.float32)

    normalized[valid] = np.clip(
        (image[valid] - low) / (high - low),
        0,
        1
    )

    # Les pixels invalides sont remplacés par la médiane.
    normalized[~valid] = np.median(normalized[valid])

    gx = cv2.Sobel(
        normalized, cv2.CV_32F, 1, 0, ksize=3
    )
    gy = cv2.Sobel(
        normalized, cv2.CV_32F, 0, 1, ksize=3
    )

    magnitude = cv2.magnitude(gx, gy)

    maximum = np.max(magnitude)

    if maximum <= 0:
        raise ValueError("Aucun gradient détecté.")

    return magnitude / maximum


def measure_zone(reference, moving, x, y):
    size = ZONE_SIZE

    ref_crop = reference[y:y + size, x:x + size]
    mov_crop = moving[y:y + size, x:x + size]

    if ref_crop.shape != (size, size):
        raise ValueError("Zone de référence incorrecte.")

    if mov_crop.shape != (size, size):
        raise ValueError("Zone mobile incorrecte.")

    window = cv2.createHanningWindow(
        (size, size),
        cv2.CV_32F
    )

    shift, response = cv2.phaseCorrelate(
        ref_crop.astype(np.float32),
        mov_crop.astype(np.float32),
        window
    )

    shift_x, shift_y = shift

    distance = np.sqrt(shift_x**2 + shift_y**2)

    return shift_x, shift_y, distance, response


def fit_affine(measurements):
    x = np.array([
        row["x_depart"] + ZONE_SIZE / 2
        for row in measurements
    ])

    y = np.array([
        row["y_depart"] + ZONE_SIZE / 2
        for row in measurements
    ])

    dx = np.array([row["shift_x"] for row in measurements])
    dy = np.array([row["shift_y"] for row in measurements])

    matrix = np.column_stack([
        np.ones(len(x)),
        x,
        y
    ])

    coef_x, _, _, _ = np.linalg.lstsq(
        matrix, dx, rcond=None
    )

    coef_y, _, _, _ = np.linalg.lstsq(
        matrix, dy, rcond=None
    )

    pred_x = matrix @ coef_x
    pred_y = matrix @ coef_y

    residual_x = dx - pred_x
    residual_y = dy - pred_y

    residual_distance = np.sqrt(
        residual_x**2 + residual_y**2
    )

    rmse = np.sqrt(np.mean(residual_distance**2))

    return {
        "coef_x": coef_x,
        "coef_y": coef_y,
        "pred_x": pred_x,
        "pred_y": pred_y,
        "residual_x": residual_x,
        "residual_y": residual_y,
        "residual_distance": residual_distance,
        "rmse": rmse,
        "mean_error": np.mean(residual_distance),
        "max_error": np.max(residual_distance)
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_measurements = []
    affine_results = []

    print("=" * 70)
    print("VALIDATION AFFINE SUR CINQ SCENES")
    print("=" * 70)

    for scene in SCENES:
        print(f"\nSCENE : {scene}")
        print("-" * 70)

        images = {}
        gradients = {}

        try:
            for band in BANDS:
                path = find_image(scene, band)
                images[band] = load_image(path)
                gradients[band] = create_gradient(images[band])

        except Exception as error:
            print(f"SCENE IGNORÉE : {error}")
            continue

        reference = gradients[REFERENCE]

        for band in ["NIR", "RED", "REG"]:
            print(f"\nBande : {band}")

            measurements = []

            for row_index, y in enumerate(Y_POSITIONS, start=1):
                for col_index, x in enumerate(X_POSITIONS, start=1):

                    zone = f"Z{row_index}{col_index}"

                    try:
                        sx, sy, distance, response = measure_zone(
                            reference,
                            gradients[band],
                            x,
                            y
                        )

                        record = {
                            "scene": scene,
                            "reference": REFERENCE,
                            "band": band,
                            "zone": zone,
                            "x_depart": x,
                            "y_depart": y,
                            "shift_x": sx,
                            "shift_y": sy,
                            "distance_pixels": distance,
                            "response": response,
                            "status": "SUCCESS"
                        }

                        measurements.append(record)
                        all_measurements.append(record)

                        print(
                            f"{zone} | "
                            f"X={sx:+8.3f} | "
                            f"Y={sy:+8.3f} | "
                            f"Response={response:.4f}"
                        )

                    except Exception as error:
                        print(f"{zone} | ERREUR : {error}")

            if len(measurements) < 6:
                print("Analyse affine impossible : moins de 6 zones.")
                continue

            affine = fit_affine(measurements)

            cx = affine["coef_x"]
            cy = affine["coef_y"]

            print("\nRésultat affine :")
            print(
                f"X = {cx[0]:.6f} "
                f"+ ({cx[1]:.8f} * x) "
                f"+ ({cx[2]:.8f} * y)"
            )
            print(
                f"Y = {cy[0]:.6f} "
                f"+ ({cy[1]:.8f} * x) "
                f"+ ({cy[2]:.8f} * y)"
            )

            print(f"RMSE            : {affine['rmse']:.4f} px")
            print(f"Erreur moyenne  : {affine['mean_error']:.4f} px")
            print(f"Erreur maximale : {affine['max_error']:.4f} px")

            affine_results.append({
                "scene": scene,
                "band": band,
                "number_of_zones": len(measurements),
                "coef_x_0": cx[0],
                "coef_x_x": cx[1],
                "coef_x_y": cx[2],
                "coef_y_0": cy[0],
                "coef_y_x": cy[1],
                "coef_y_y": cy[2],
                "rmse": affine["rmse"],
                "mean_error": affine["mean_error"],
                "max_error": affine["max_error"]
            })

    # Rapport des mesures locales
    if all_measurements:
        with open(
            OUTPUT_MEASUREMENTS,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=all_measurements[0].keys()
            )
            writer.writeheader()
            writer.writerows(all_measurements)

    # Rapport des transformations affines
    if affine_results:
        with open(
            OUTPUT_AFFINE,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=affine_results[0].keys()
            )
            writer.writeheader()
            writer.writerows(affine_results)

    print("\n" + "=" * 70)
    print("VALIDATION TERMINEE")
    print(f"Mesures locales : {len(all_measurements)}")
    print(f"Modèles affines : {len(affine_results)}")

    print(f"\nRapport local : {OUTPUT_MEASUREMENTS}")
    print(f"Rapport affine : {OUTPUT_AFFINE}")

    print("\nAucune image source modifiée.")
    print("=" * 70)


if __name__ == "__main__":
    main()
