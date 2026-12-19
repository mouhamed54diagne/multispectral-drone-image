
import csv
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "05_FISHEYE" / "results" / "corrigees"
OUTPUT_DIR = ROOT / "06_ALIGNMENT" / "results" / "ecc_test_scene_0000"

SCENE = "0000"
REFERENCE_BAND = "GRE"
MOVING_BANDS = ["NIR", "RED", "REG"]

N_FEATURES = 8000
RATIO_TEST = 0.80
RANSAC_THRESHOLD = 3.0

ECC_ITERATIONS = 300
ECC_EPSILON = 1e-7

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LECTURE ET NORMALISATION
# ============================================================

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

    if not np.any(valid):
        raise ValueError("Aucun pixel valide.")

    values = image[valid]
    low, high = np.percentile(values, [1, 99])

    if high <= low:
        raise ValueError("Contraste insuffisant.")

    result = np.zeros(image.shape, dtype=np.uint8)

    result[valid] = np.clip(
        (image[valid] - low) * 255.0 / (high - low),
        0,
        255
    ).astype(np.uint8)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(result)


def ecc_float(image):
    return image.astype(np.float32) / 255.0


# ============================================================
# ORB + RANSAC
# ============================================================

def estimate_orb_matrix(reference, moving, orb):

    kp_ref, desc_ref = orb.detectAndCompute(reference, None)
    kp_mov, desc_mov = orb.detectAndCompute(moving, None)

    if desc_ref is None or desc_mov is None:
        raise RuntimeError("Descripteurs ORB insuffisants.")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    candidates = matcher.knnMatch(
        desc_ref,
        desc_mov,
        k=2
    )

    matches = []

    for pair in candidates:
        if len(pair) < 2:
            continue

        first, second = pair

        if first.distance < RATIO_TEST * second.distance:
            matches.append(first)

    if len(matches) < 8:
        raise RuntimeError(
            f"Seulement {len(matches)} correspondances ORB."
        )

    # Transformation image mobile -> image de référence.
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
        raise RuntimeError("RANSAC n'a pas estimé de matrice.")

    inliers = mask.ravel().astype(bool)

    predicted = cv2.transform(source, matrix).reshape(-1, 2)

    errors = np.linalg.norm(
        predicted - destination.reshape(-1, 2),
        axis=1
    )

    rmse = float(
        np.sqrt(np.mean(errors[inliers] ** 2))
    )

    return matrix, len(matches), int(np.sum(inliers)), rmse


# ============================================================
# METRIQUES DE COMPARAISON
# ============================================================

def gradient_correlation(reference, aligned, valid_mask):

    ref = reference.astype(np.float32) / 255.0
    mov = aligned.astype(np.float32) / 255.0

    ref_x = cv2.Sobel(ref, cv2.CV_32F, 1, 0, ksize=3)
    ref_y = cv2.Sobel(ref, cv2.CV_32F, 0, 1, ksize=3)

    mov_x = cv2.Sobel(mov, cv2.CV_32F, 1, 0, ksize=3)
    mov_y = cv2.Sobel(mov, cv2.CV_32F, 0, 1, ksize=3)

    grad_ref = cv2.magnitude(ref_x, ref_y)
    grad_mov = cv2.magnitude(mov_x, mov_y)

    mask = valid_mask > 0

    # Exclure les bords et les zones sans texture.
    mask[:3, :] = False
    mask[-3:, :] = False
    mask[:, :3] = False
    mask[:, -3:] = False

    if np.sum(mask) < 1000:
        return float("nan")

    a = grad_ref[mask]
    b = grad_mov[mask]

    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return float("nan")

    return float(np.corrcoef(a, b)[0, 1])


def make_overlay(reference, moving):
    return cv2.addWeighted(
        reference,
        0.5,
        moving,
        0.5,
        0
    )


# ============================================================
# TEST ECC POUR UNE BANDE
# ============================================================

def test_band(reference_raw, reference_u8, band, orb):

    print("\n" + "=" * 65)
    print(f"ECC : {band} -> GRE")
    print("=" * 65)

    moving_raw = read_image(band)

    if moving_raw.shape != reference_raw.shape:
        raise RuntimeError("Dimensions différentes.")

    moving_u8 = normalize_image(moving_raw)

    # 1. Transformation ORB + RANSAC.
    matrix_orb, matches, inliers, rmse_orb = (
        estimate_orb_matrix(reference_u8, moving_u8, orb)
    )

    print("\nORB + RANSAC")
    print("Correspondances :", matches)
    print("Inliers :", inliers)
    print(f"RMSE RANSAC : {rmse_orb:.4f} px")

    height, width = reference_u8.shape

    # 2. Inverser la matrice.
    # ORB : mobile -> référence.
    # ECC attend ici référence -> mobile.
    matrix_ecc_initial = cv2.invertAffineTransform(
        matrix_orb
    ).astype(np.float32)

    reference_float = ecc_float(reference_u8)
    moving_float = ecc_float(moving_u8)

    # 3. Superposition initiale.
    aligned_before = cv2.warpAffine(
        moving_u8,
        matrix_ecc_initial,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    valid_before = cv2.warpAffine(
        np.ones((height, width), dtype=np.uint8) * 255,
        matrix_ecc_initial,
        (width, height),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    correlation_before = gradient_correlation(
        reference_u8,
        aligned_before,
        valid_before.copy()
    )

    # 4. Raffinement ECC.
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        ECC_ITERATIONS,
        ECC_EPSILON
    )

    matrix_ecc = matrix_ecc_initial.copy()

    try:
        score_ecc, matrix_ecc = cv2.findTransformECC(
            reference_float,
            moving_float,
            matrix_ecc,
            cv2.MOTION_AFFINE,
            criteria,
            None,
            5
        )

    except cv2.error as error:
        print("\nECHEC ECC :", error)

        return {
            "scene": SCENE,
            "bande": band,
            "correspondances": matches,
            "inliers": inliers,
            "rmse_orb_px": rmse_orb,
            "correlation_gradient_avant": correlation_before,
            "score_ecc": float("nan"),
            "correlation_gradient_apres": float("nan"),
            "amelioration_gradient": float("nan"),
            "statut": "ECHEC_ECC"
        }

    # 5. Appliquer la transformation ECC.
    aligned_after = cv2.warpAffine(
        moving_u8,
        matrix_ecc,
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    valid_after = cv2.warpAffine(
        np.ones((height, width), dtype=np.uint8) * 255,
        matrix_ecc,
        (width, height),
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    correlation_after = gradient_correlation(
        reference_u8,
        aligned_after,
        valid_after.copy()
    )

    # 6. Calculer les changements de transformation.
    difference = np.linalg.norm(
        matrix_ecc - matrix_ecc_initial
    )

    print("\nRESULTATS ECC")
    print(f"Score ECC : {score_ecc:.6f}")
    print(
        f"Corrélation gradients avant : "
        f"{correlation_before:.6f}"
    )
    print(
        f"Corrélation gradients après : "
        f"{correlation_after:.6f}"
    )
    print(f"Variation de matrice : {difference:.6f}")

    print("\nMATRICE ECC :")
    print(matrix_ecc)

    # 7. Enregistrer les images de contrôle.
    cv2.imwrite(
        str(OUTPUT_DIR / f"{band}_avant_ECC.png"),
        make_overlay(reference_u8, aligned_before)
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{band}_apres_ECC.png"),
        make_overlay(reference_u8, aligned_after)
    )

    cv2.imwrite(
        str(OUTPUT_DIR / f"{band}_image_alignee_ECC.png"),
        aligned_after
    )

    improvement = (
        correlation_after - correlation_before
        if np.isfinite(correlation_before)
        and np.isfinite(correlation_after)
        else float("nan")
    )

    return {
        "scene": SCENE,
        "bande": band,
        "correspondances": matches,
        "inliers": inliers,
        "rmse_orb_px": rmse_orb,
        "correlation_gradient_avant": correlation_before,
        "score_ecc": float(score_ecc),
        "correlation_gradient_apres": correlation_after,
        "amelioration_gradient": improvement,
        "variation_matrice": float(difference),
        "a11": float(matrix_ecc[0, 0]),
        "a12": float(matrix_ecc[0, 1]),
        "tx": float(matrix_ecc[0, 2]),
        "a21": float(matrix_ecc[1, 0]),
        "a22": float(matrix_ecc[1, 1]),
        "ty": float(matrix_ecc[1, 2]),
        "statut": "ECC_REUSSI"
    }


# ============================================================
# EXECUTION
# ============================================================

def main():

    print("=" * 65)
    print("TEST ORB + RANSAC + ECC - SCENE 0000")
    print("=" * 65)

    reference_raw = read_image(REFERENCE_BAND)
    reference_u8 = normalize_image(reference_raw)

    orb = cv2.ORB_create(
        nfeatures=N_FEATURES,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=15,
        fastThreshold=7
    )

    results = []

    for band in MOVING_BANDS:

        try:
            result = test_band(
                reference_raw,
                reference_u8,
                band,
                orb
            )

            results.append(result)

        except Exception as error:
            print(f"\nERREUR {band} : {error}")

            results.append({
                "scene": SCENE,
                "bande": band,
                "statut": f"ERREUR : {error}"
            })

    report_path = OUTPUT_DIR / "rapport_ecc_scene_0000.csv"

    if results:
        columns = []

        for result in results:
            for key in result:
                if key not in columns:
                    columns.append(key)

        with open(
            report_path,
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

    print("\n" + "=" * 65)
    print("BILAN FINAL ECC")
    print("=" * 65)

    for result in results:

        print("\nBande :", result.get("bande"))
        print("Statut :", result.get("statut"))

        if result.get("statut") == "ECC_REUSSI":

            print(
                "Corrélation gradients avant :",
                f"{result['correlation_gradient_avant']:.6f}"
            )

            print(
                "Corrélation gradients après :",
                f"{result['correlation_gradient_apres']:.6f}"
            )

            print(
                "Score ECC :",
                f"{result['score_ecc']:.6f}"
            )

    print("\nDossier :", OUTPUT_DIR)
    print("Rapport :", report_path)
    print("\nAucune image TIFF n'a été modifiée.")


if __name__ == "__main__":
    main()
