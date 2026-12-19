
import csv
import re
import traceback
from pathlib import Path

import cv2
import numpy as np
import rasterio

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "05_FISHEYE" / "results" / "corrigees"
OUTPUT_DIR = ROOT / "06_ALIGNMENT" / "results"

BANDS = ["GRE", "NIR", "RED", "REG"]
REFERENCE = "GRE"

ZONE_SIZE = 320

X_POSITIONS = [0, 480, 960]
Y_POSITIONS = [0, 320, 640]

OUTPUT_LOCAL = OUTPUT_DIR / "diagnostic_local_179_scenes.csv"
OUTPUT_AFFINE = OUTPUT_DIR / "analyse_affine_179_scenes.csv"
OUTPUT_ERRORS = OUTPUT_DIR / "erreurs_validation_179_scenes.csv"

# ============================================================
# FONCTIONS
# ============================================================

def find_image(scene, band):
    pattern = f"*_{scene}_{band}_FISHEYE.TIF"
    matches = list(INPUT_DIR.glob(pattern))

    if len(matches) == 0:
        raise FileNotFoundError(
            f"Image introuvable : scène {scene}, bande {band}"
        )

    if len(matches) > 1:
        raise RuntimeError(
            f"Plusieurs images trouvées : scène {scene}, bande {band}"
        )

    return matches[0]


def load_image(path):
    with rasterio.open(path) as src:
        image = src.read(1).astype(np.float32)

    if image.shape != (960, 1280):
        raise ValueError(
            f"Dimensions incorrectes : {path.name} : {image.shape}"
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

    normalized[~valid] = np.median(normalized[valid])

    gx = cv2.Sobel(
        normalized, cv2.CV_32F, 1, 0, ksize=3
    )

    gy = cv2.Sobel(
        normalized, cv2.CV_32F, 0, 1, ksize=3
    )

    magnitude = cv2.magnitude(gx, gy)

    maximum = float(np.max(magnitude))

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

    sx, sy = shift

    if not np.isfinite(sx) or not np.isfinite(sy):
        raise ValueError("Déplacement non fini.")

    distance = float(np.hypot(sx, sy))

    return float(sx), float(sy), distance, float(response)


def fit_affine(measurements):
    x = np.array([
        r["x_depart"] + ZONE_SIZE / 2
        for r in measurements
    ], dtype=np.float64)

    y = np.array([
        r["y_depart"] + ZONE_SIZE / 2
        for r in measurements
    ], dtype=np.float64)

    dx = np.array([
        r["shift_x"] for r in measurements
    ], dtype=np.float64)

    dy = np.array([
        r["shift_y"] for r in measurements
    ], dtype=np.float64)

    matrix = np.column_stack([
        np.ones(len(x)),
        x,
        y
    ])

    coef_x, _, rank_x, _ = np.linalg.lstsq(
        matrix, dx, rcond=None
    )

    coef_y, _, rank_y, _ = np.linalg.lstsq(
        matrix, dy, rcond=None
    )

    if rank_x < 3 or rank_y < 3:
        raise ValueError("Modèle affine de rang insuffisant.")

    pred_x = matrix @ coef_x
    pred_y = matrix @ coef_y

    residual_x = dx - pred_x
    residual_y = dy - pred_y

    residual_distance = np.hypot(
        residual_x, residual_y
    )

    return {
        "coef_x": coef_x,
        "coef_y": coef_y,
        "rmse": float(np.sqrt(np.mean(residual_distance ** 2))),
        "mean_error": float(np.mean(residual_distance)),
        "max_error": float(np.max(residual_distance)),
        "residuals": residual_distance
    }


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Dossier introuvable : {INPUT_DIR}"
        )

    # Détection automatique des scènes depuis les fichiers GRE
    scene_pattern = re.compile(
        r"_(\d{4})_GRE_FISHEYE\.TIF$",
        re.IGNORECASE
    )

    scenes = []

    for path in INPUT_DIR.glob("*_GRE_FISHEYE.TIF"):
        match = scene_pattern.search(path.name)

        if match:
            scenes.append(match.group(1))

    scenes = sorted(set(scenes), key=int)

    print("=" * 75)
    print("VALIDATION AFFINE GLOBALE - 179 SCENES")
    print("=" * 75)

    print(f"Images GRE détectées : {len(scenes)}")
    print(f"Dossier source : {INPUT_DIR}")

    if len(scenes) == 0:
        raise RuntimeError("Aucune scène GRE détectée.")

    local_results = []
    affine_results = []
    errors = []

    completed_scenes = 0

    for scene_index, scene in enumerate(scenes, start=1):

        print(
            f"\n[{scene_index}/{len(scenes)}] "
            f"Traitement scène {scene}"
        )

        try:
            images = {}
            gradients = {}

            # Chargement des quatre bandes
            for band in BANDS:
                path = find_image(scene, band)
                images[band] = load_image(path)
                gradients[band] = create_gradient(images[band])

            reference = gradients[REFERENCE]

            scene_success = True

            for band in ["NIR", "RED", "REG"]:

                measurements = []

                for row_index, y in enumerate(
                    Y_POSITIONS, start=1
                ):
                    for col_index, x in enumerate(
                        X_POSITIONS, start=1
                    ):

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
                            local_results.append(record)

                        except Exception as error:
                            scene_success = False

                            errors.append({
                                "scene": scene,
                                "band": band,
                                "zone": zone,
                                "error": str(error)
                            })

                # Une affine exige les neuf mesures
                if len(measurements) != 9:
                    print(
                        f"  {band} : échec "
                        f"({len(measurements)}/9 zones)"
                    )
                    scene_success = False
                    continue

                affine = fit_affine(measurements)

                cx = affine["coef_x"]
                cy = affine["coef_y"]

                responses = [
                    r["response"] for r in measurements
                ]

                mean_response = float(np.mean(responses))
                min_response = float(np.min(responses))

                # Classification indicative, pas une validation
                # scientifique automatique.
                if affine["rmse"] <= 0.5:
                    quality = "BON"
                elif affine["rmse"] <= 1.0:
                    quality = "A_VERIFIER"
                else:
                    quality = "FAIBLE"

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
                    "max_error": affine["max_error"],
                    "mean_response": mean_response,
                    "min_response": min_response,
                    "quality_indicative": quality
                })

                print(
                    f"  {band} : "
                    f"RMSE={affine['rmse']:.4f} px | "
                    f"Max={affine['max_error']:.4f} px | "
                    f"Response={mean_response:.4f} | "
                    f"{quality}"
                )

            if scene_success:
                completed_scenes += 1

        except Exception as error:
            print(f"  SCENE EN ERREUR : {error}")

            errors.append({
                "scene": scene,
                "band": "ALL",
                "zone": "ALL",
                "error": str(error)
            })

    # ========================================================
    # SAUVEGARDE DES RAPPORTS
    # ========================================================

    def save_csv(path, data):
        if not data:
            return

        with open(
            path,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=data[0].keys()
            )
            writer.writeheader()
            writer.writerows(data)

    save_csv(OUTPUT_LOCAL, local_results)
    save_csv(OUTPUT_AFFINE, affine_results)
    save_csv(OUTPUT_ERRORS, errors)

    # ========================================================
    # BILAN GLOBAL
    # ========================================================

    print("\n" + "=" * 75)
    print("BILAN GLOBAL")
    print("=" * 75)

    print(f"Scènes détectées : {len(scenes)}")
    print(f"Scènes entièrement réussies : {completed_scenes}")
    print(f"Mesures locales réussies : {len(local_results)}")
    print(f"Modèles affines calculés : {len(affine_results)}")
    print(f"Erreurs enregistrées : {len(errors)}")

    print("\nRMSE GLOBAL PAR BANDE")
    print("-" * 60)

    for band in ["NIR", "RED", "REG"]:

        band_results = [
            r for r in affine_results
            if r["band"] == band
        ]

        if not band_results:
            print(f"{band} : aucun résultat")
            continue

        rmses = np.array([
            r["rmse"] for r in band_results
        ])

        print(
            f"{band} | "
            f"Scènes={len(band_results)} | "
            f"RMSE moyen={np.mean(rmses):.4f} px | "
            f"RMSE médian={np.median(rmses):.4f} px | "
            f"RMSE max={np.max(rmses):.4f} px"
        )

    # Scènes à examiner en priorité
    print("\nSCENES A VERIFIER")
    print("-" * 60)

    suspicious = [
        r for r in affine_results
        if r["rmse"] > 0.5 or r["min_response"] < 0.2
    ]

    if suspicious:
        for r in sorted(
            suspicious,
            key=lambda item: item["rmse"],
            reverse=True
        ):
            print(
                f"Scene {r['scene']} | {r['band']} | "
                f"RMSE={r['rmse']:.4f} px | "
                f"Réponse min={r['min_response']:.4f}"
            )
    else:
        print("Aucune scène signalée par ces seuils indicatifs.")

    print("\nRAPPORTS ENREGISTRES")
    print(f"Mesures locales : {OUTPUT_LOCAL}")
    print(f"Modèles affines : {OUTPUT_AFFINE}")
    print(f"Erreurs : {OUTPUT_ERRORS}")

    print("\nAucune image source modifiée.")
    print("=" * 75)


if __name__ == "__main__":
    main()
