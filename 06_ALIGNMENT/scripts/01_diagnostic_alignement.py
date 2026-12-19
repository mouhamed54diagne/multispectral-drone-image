
import csv
import cv2
import numpy as np
import rasterio

from pathlib import Path


# ============================================================
# DIAGNOSTIC ALIGNEMENT MULTISPECTRAL - SCENE 0000
# Aucune image n'est modifiee.
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = (
    ROOT / "05_FISHEYE" / "results" / "corrigees"
)

OUTPUT_DIR = (
    ROOT / "06_ALIGNMENT" / "results"
)

SCENE = "0000"
REFERENCE_BAND = "GRE"
BANDS = ["GRE", "NIR", "RED", "REG"]


def load_image(band):

    filename = (
        f"IMG_191106_100048_{SCENE}_{band}_FISHEYE.TIF"
    )

    path = INPUT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    with rasterio.open(path) as src:
        image = src.read(1).astype(np.float32)

    return image


def prepare_image(image):

    valid = np.isfinite(image)

    if np.count_nonzero(valid) == 0:
        raise ValueError("Image sans pixels valides.")

    median = np.median(image[valid])

    filled = np.where(valid, image, median)

    # Normalisation robuste pour le diagnostic.
    low, high = np.percentile(filled, [2, 98])

    if high <= low:
        raise ValueError("Contraste insuffisant.")

    normalized = np.clip(
        (filled - low) / (high - low),
        0,
        1
    ).astype(np.float32)

    # Gradient pour limiter les différences de luminosité
    # entre les bandes spectrales.
    gx = cv2.Sobel(
        normalized, cv2.CV_32F, 1, 0, ksize=3
    )

    gy = cv2.Sobel(
        normalized, cv2.CV_32F, 0, 1, ksize=3
    )

    gradient = cv2.magnitude(gx, gy)

    # Centrage et réduction des effets de contraste.
    gradient = gradient - np.mean(gradient)

    std = np.std(gradient)

    if std > 0:
        gradient = gradient / std

    return gradient.astype(np.float32)


def main():

    print("=" * 65)
    print("DIAGNOSTIC ALIGNEMENT MULTISPECTRAL")
    print("=" * 65)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    images = {}

    for band in BANDS:
        images[band] = load_image(band)

    reference = images[REFERENCE_BAND]

    for band, image in images.items():
        if image.shape != reference.shape:
            raise ValueError(
                f"Dimensions incompatibles : {band}"
            )

    reference_gradient = prepare_image(reference)

    height, width = reference.shape

    window = cv2.createHanningWindow(
        (width, height),
        cv2.CV_32F
    )

    results = []

    print(f"\nScene : {SCENE}")
    print(f"Reference : {REFERENCE_BAND}")
    print(f"Dimensions : {width} x {height}")

    print("\nDEPLACEMENTS MESURES")
    print("-" * 65)

    for band in BANDS:

        if band == REFERENCE_BAND:
            shift_x = 0.0
            shift_y = 0.0
            response = 1.0

        else:

            moving_gradient = prepare_image(images[band])

            shift, response = cv2.phaseCorrelate(
                reference_gradient,
                moving_gradient,
                window
            )

            shift_x = float(shift[0])
            shift_y = float(shift[1])
            response = float(response)

        displacement = np.sqrt(
            shift_x ** 2 + shift_y ** 2
        )

        results.append({
            "scene": SCENE,
            "reference": REFERENCE_BAND,
            "band": band,
            "shift_x_pixels": shift_x,
            "shift_y_pixels": shift_y,
            "deplacement_pixels": displacement,
            "response": response
        })

        print(
            f"{band:4s} | "
            f"X = {shift_x:9.3f} px | "
            f"Y = {shift_y:9.3f} px | "
            f"Distance = {displacement:8.3f} px | "
            f"Response = {response:.4f}"
        )

    report = OUTPUT_DIR / (
        f"diagnostic_alignement_scene_{SCENE}.csv"
    )

    with open(
        report,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 65)
    print("DIAGNOSTIC TERMINE")
    print(f"Rapport : {report}")
    print("Aucune image source n'a ete modifiee.")
    print("=" * 65)


if __name__ == "__main__":
    main()
