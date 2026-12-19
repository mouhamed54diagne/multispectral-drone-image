
import csv
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "05_FISHEYE" / "results" / "corrigees"
OUTPUT_DIR = (
    ROOT / "06_ALIGNMENT" / "results"
    / "comparaison_ecc_gradients_0000"
)

SCENE = "0000"
BANDS = ["NIR", "RED", "REG"]

N_FEATURES = 8000
RATIO_TEST = 0.80
RANSAC_THRESHOLD = 3.0

ECC_ITERATIONS = 300
ECC_EPSILON = 1e-7

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def read_image(band):
    path = INPUT_DIR / (
        f"IMG_191106_100048_{SCENE}_{band}_FISHEYE.TIF"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if image is None:
        raise ValueError(f"Lecture impossible : {path}")

    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return image.astype(np.float32)


def normalize_image(image):
    valid = np.isfinite(image)
    values = image[valid]

    if len(values) == 0:
        raise ValueError("Image sans pixels valides.")

    low, high = np.percentile(values, [1, 99])

    if high <= low:
        raise ValueError("Contraste insuffisant.")

    result = np.zeros(image.shape, dtype=np.uint8)

    result[valid] = np.clip(
        (image[valid] - low) * 255.0 / (high - low),
        0, 255
    ).astype(np.uint8)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(result)


def gradient_image(image):
    image_float = image.astype(np.float32) / 255.0

    gx = cv2.Sobel(
        image_float, cv2.CV_32F, 1, 0, ksize=3
    )

    gy = cv2.Sobel(
        image_float, cv2.CV_32F, 0, 1, ksize=3
    )

    magnitude = cv2.magnitude(gx, gy)

    low, high = np.percentile(magnitude, [1, 99])

    if high <= low:
        raise ValueError("Gradient sans contraste suffisant.")

    magnitude = np.clip(
        (magnitude - low) * 255.0 / (high - low),
        0, 255
    )

    return magnitude.astype(np.uint8)


def calculate_correlation(reference, moving, valid_mask):
    mask = valid_mask > 0

    mask[:4, :] = False
    mask[-4:, :] = False
    mask[:, :4] = False
    mask[:, -4:] = False

    a = reference.astype(np.float32)[mask]
    b = moving.astype(np.float32)[mask]

    if len(a) < 1000:
        return float("nan")

    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return float("nan")

    return float(np.corrcoef(a, b)[0, 1])


def get_orb_matrix(reference, moving):
    orb = cv2.ORB_create(
        nfeatures=N_FEATURES,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=15,
        fastThreshold=7
    )

    kp_ref, desc_ref = orb.detectAndCompute(reference, None)
    kp_mov, desc_mov = orb.detectAndCompute(moving, None)

    if desc_ref is None or desc_mov is None:
        raise RuntimeError("Descripteurs ORB insuffisants.")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    candidates = matcher.knnMatch(desc_ref, desc_mov, k=2)

    matches = []

    for pair in candidates:
        if len(pair) < 2:
            continue

        first, second = pair

        if first.distance < RATIO_TEST * second.distance:
            matches.append(first)

    if len(matches) < 8:
        raise RuntimeError("Pas assez de correspondances ORB.")

    source = np.float32([
        kp_mov[m.trainIdx].pt for m in matches
    ]).reshape(-1, 1, 2)

    destination = np.float32([
        kp_ref[m.queryIdx].pt for m in matches
    ]).reshape(-1, 1, 2)

    matrix, mask = cv2.estimateAffine2D(
        source,
        destination,
        method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_THRESHOLD,
        maxIters=10000,
        confidence=0.99,
        refineIters=20
    )

    if matrix is None or mask is None:
        raise RuntimeError("RANSAC impossible.")

    inliers = int(np.sum(mask))

    return matrix, len(matches), inliers


def warp_with_matrix(image, matrix, size):
    return cv2.warpAffine(
        image,
        matrix,
        size,
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )


def run_ecc(reference, moving, initial_matrix, method_name):
    height, width = reference.shape
    size = (width, height)

    matrix = initial_matrix.copy().astype(np.float32)

    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        ECC_ITERATIONS,
        ECC_EPSILON
    )

    score, matrix = cv2.findTransformECC(
        reference.astype(np.float32) / 255.0,
        moving.astype(np.float32) / 255.0,
        matrix,
        cv2.MOTION_AFFINE,
        criteria,
        None,
        5
    )

    aligned = warp_with_matrix(moving, matrix, size)

    valid = warp_with_matrix(
        np.ones((height, width), dtype=np.uint8) * 255,
        matrix,
        size
    )

    correlation = calculate_correlation(
        reference,
        aligned,
        valid
    )

    return {
        "score_ecc": float(score),
        "correlation": correlation,
        "matrix": matrix,
        "aligned": aligned,
        "valid": valid
    }


def main():
    print("=" * 70)
    print("COMPARAISON ECC INTENSITE / ECC GRADIENT")
    print("=" * 70)

    reference_raw = read_image("GRE")
    reference_u8 = normalize_image(reference_raw)
    reference_gradient = gradient_image(reference_u8)

    results = []

    for band in BANDS:
        print("\n" + "-" * 65)
        print(f"BANDE : {band}")
        print("-" * 65)

        moving_raw = read_image(band)
        moving_u8 = normalize_image(moving_raw)

        matrix_orb, matches, inliers = get_orb_matrix(
            reference_u8,
            moving_u8
        )

        height, width = reference_u8.shape
        size = (width, height)

        # ORB donne mobile -> référence.
        # ECC reçoit référence -> mobile.
        initial = cv2.invertAffineTransform(
            matrix_orb
        ).astype(np.float32)

        initial_aligned = warp_with_matrix(
            moving_u8,
            initial,
            size
        )

        initial_gradient = gradient_image(initial_aligned)

        initial_valid = warp_with_matrix(
            np.ones((height, width), dtype=np.uint8) * 255,
            initial,
            size
        )

        corr_initial = calculate_correlation(
            reference_gradient,
            initial_gradient,
            initial_valid
        )

        # ECC sur les intensités.
        try:
            intensity_result = run_ecc(
                reference_u8,
                moving_u8,
                initial,
                "INTENSITE"
            )
        except cv2.error as error:
            print("ECC intensité échoué :", error)
            intensity_result = None

        # ECC sur les gradients.
        moving_gradient = gradient_image(moving_u8)

        try:
            gradient_result = run_ecc(
                reference_gradient,
                moving_gradient,
                initial,
                "GRADIENT"
            )
        except cv2.error as error:
            print("ECC gradient échoué :", error)
            gradient_result = None

        print("Correspondances ORB :", matches)
        print("Inliers RANSAC :", inliers)
        print(f"Corrélation initiale : {corr_initial:.6f}")

        row = {
            "scene": SCENE,
            "bande": band,
            "correspondances": matches,
            "inliers": inliers,
            "correlation_initiale": corr_initial
        }

        if intensity_result is not None:
            row["score_ecc_intensite"] = (
                intensity_result["score_ecc"]
            )
            row["correlation_apres_intensite"] = (
                intensity_result["correlation"]
            )

            print(
                "ECC intensité :",
                f"{intensity_result['score_ecc']:.6f}"
            )
            print(
                "Corrélation après ECC intensité :",
                f"{intensity_result['correlation']:.6f}"
            )

            overlay = cv2.addWeighted(
                reference_u8, 0.5,
                intensity_result["aligned"], 0.5,
                0
            )

            cv2.imwrite(
                str(OUTPUT_DIR / f"{band}_overlay_intensite.png"),
                overlay
            )

        if gradient_result is not None:
            row["score_ecc_gradient"] = (
                gradient_result["score_ecc"]
            )
            row["correlation_apres_gradient"] = (
                gradient_result["correlation"]
            )

            print(
                "ECC gradient :",
                f"{gradient_result['score_ecc']:.6f}"
            )
            print(
                "Corrélation après ECC gradient :",
                f"{gradient_result['correlation']:.6f}"
            )

            overlay = cv2.addWeighted(
                reference_gradient, 0.5,
                gradient_result["aligned"], 0.5,
                0
            )

            cv2.imwrite(
                str(OUTPUT_DIR / f"{band}_overlay_gradient.png"),
                overlay
            )

        results.append(row)

    report = OUTPUT_DIR / "rapport_comparaison_ecc.csv"

    if results:
        columns = list(dict.fromkeys(
            key for row in results for key in row
        ))

        with open(
            report,
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=columns
            )
            writer.writeheader()
            writer.writerows(results)

    print("\n" + "=" * 70)
    print("BILAN COMPARATIF")
    print("=" * 70)

    for row in results:
        print("\n", row["bande"])
        print(
            "Initial :",
            f"{row['correlation_initiale']:.6f}"
        )

        if "correlation_apres_intensite" in row:
            print(
                "Après ECC intensité :",
                f"{row['correlation_apres_intensite']:.6f}"
            )

        if "correlation_apres_gradient" in row:
            print(
                "Après ECC gradient :",
                f"{row['correlation_apres_gradient']:.6f}"
            )

    print("\nRapport :", report)
    print("Dossier :", OUTPUT_DIR)
    print("Aucun TIFF source n'a été modifié.")


if __name__ == "__main__":
    main()
