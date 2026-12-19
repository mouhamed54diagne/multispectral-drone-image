
import csv
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "05_FISHEYE" / "results" / "corrigees"
OUTPUT_DIR = ROOT / "06_ALIGNMENT" / "results" / "orb_test_scene_0000"

SCENE = "0000"
REFERENCE_BAND = "GRE"
MOVING_BANDS = ["NIR", "RED", "REG"]

N_FEATURES = 8000
RATIO_TEST = 0.80
RANSAC_THRESHOLD = 3.0
MIN_MATCHES = 8
MIN_INLIERS = 6

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# PREPARATION DES IMAGES
# ============================================================

def image_path(band):
    return INPUT_DIR / (
        f"IMG_191106_100048_{SCENE}_{band}_FISHEYE.TIF"
    )


def read_image(band):
    path = image_path(band)

    if not path.exists():
        raise FileNotFoundError(f"Image introuvable : {path}")

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if image is None:
        raise ValueError(f"Impossible de lire : {path}")

    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return image.astype(np.float32)


def normalize_image(image):
    """Convertit une image Float32 en image 8 bits pour ORB."""

    valid = np.isfinite(image)

    if not np.any(valid):
        raise ValueError("Image sans pixels valides.")

    values = image[valid]

    low, high = np.percentile(values, [1, 99])

    if high <= low:
        raise ValueError("Contraste insuffisant.")

    normalized = np.zeros(image.shape, dtype=np.uint8)

    scaled = np.clip(
        (image[valid] - low) * 255.0 / (high - low),
        0,
        255
    )

    normalized[valid] = scaled.astype(np.uint8)

    # Amélioration locale du contraste.
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(normalized)


# ============================================================
# DETECTION ORB
# ============================================================

def detect_features(image, orb):
    keypoints, descriptors = orb.detectAndCompute(image, None)

    return keypoints, descriptors


# ============================================================
# CORRESPONDANCES DESCRIPTEURS
# ============================================================

def match_features(desc_ref, desc_mov):

    matcher = cv2.BFMatcher(
        cv2.NORM_HAMMING,
        crossCheck=False
    )

    candidates = matcher.knnMatch(
        desc_ref,
        desc_mov,
        k=2
    )

    good_matches = []

    for pair in candidates:

        if len(pair) < 2:
            continue

        first, second = pair

        if first.distance < RATIO_TEST * second.distance:
            good_matches.append(first)

    return good_matches


# ============================================================
# ANALYSE D'UNE BANDE
# ============================================================

def analyse_band(
    reference_band,
    moving_band,
    reference_image,
    moving_image,
    reference_u8,
    moving_u8,
    reference_keypoints,
    reference_descriptors,
    orb
):

    print("\n" + "=" * 65)
    print(f"ANALYSE ORB : {moving_band} -> {reference_band}")
    print("=" * 65)

    moving_keypoints, moving_descriptors = detect_features(
        moving_u8,
        orb
    )

    if reference_descriptors is None or moving_descriptors is None:
        print("ECHEC : descripteurs insuffisants.")
        return None

    matches = match_features(
        reference_descriptors,
        moving_descriptors
    )

    print("Points ORB GRE :", len(reference_keypoints))
    print(f"Points ORB {moving_band} :", len(moving_keypoints))
    print("Correspondances retenues :", len(matches))

    if len(matches) < MIN_MATCHES:
        print("ECHEC : pas assez de correspondances.")
        return None

    # Les points source appartiennent à l'image mobile.
    # Les points destination appartiennent à GRE.
    source_points = np.float32([
        moving_keypoints[m.trainIdx].pt
        for m in matches
    ]).reshape(-1, 1, 2)

    destination_points = np.float32([
        reference_keypoints[m.queryIdx].pt
        for m in matches
    ]).reshape(-1, 1, 2)

    # Estimation affine robuste avec RANSAC.
    matrix, mask = cv2.estimateAffine2D(
        source_points,
        destination_points,
        method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_THRESHOLD,
        maxIters=10000,
        confidence=0.99,
        refineIters=20
    )

    if matrix is None or mask is None:
        print("ECHEC : estimation affine impossible.")
        return None

    inliers = mask.ravel().astype(bool)

    predicted = cv2.transform(
        source_points,
        matrix
    )

    errors = np.linalg.norm(
        predicted.reshape(-1, 2)
        - destination_points.reshape(-1, 2),
        axis=1
    )

    inlier_errors = errors[inliers]

    inlier_count = int(np.sum(inliers))
    inlier_ratio = inlier_count / len(matches)

    rmse = float(
        np.sqrt(np.mean(inlier_errors ** 2))
    ) if inlier_count else float("nan")

    print("Inliers RANSAC :", inlier_count)
    print(f"Ratio inliers : {inlier_ratio:.2%}")
    print(f"RMSE inliers : {rmse:.4f} px")

    print("\nMATRICE AFFINE :")
    print(matrix)

    # --------------------------------------------------------
    # VISUALISATION DES CORRESPONDANCES
    # --------------------------------------------------------

    match_image = cv2.drawMatches(
        reference_u8,
        reference_keypoints,
        moving_u8,
        moving_keypoints,
        matches,
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(255, 0, 0),
        matchesMask=inliers.astype(np.uint8).tolist(),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    match_path = OUTPUT_DIR / (
        f"correspondances_{moving_band}_vers_GRE.png"
    )

    cv2.imwrite(str(match_path), match_image)

    # --------------------------------------------------------
    # IMAGE DE CONTROLE APRES TRANSFORMATION
    # --------------------------------------------------------

    height, width = reference_image.shape

    # Transformation estimée : image mobile -> GRE.
    warped = cv2.warpAffine(
        moving_image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float("nan")
    )

    # Normalisation indépendante pour visualiser les deux images.
    ref_display = normalize_image(reference_image)
    mov_display = normalize_image(warped)

    overlay = cv2.addWeighted(
        ref_display,
        0.5,
        mov_display,
        0.5,
        0
    )

    overlay_path = OUTPUT_DIR / (
        f"superposition_{moving_band}_GRE.png"
    )

    cv2.imwrite(str(overlay_path), overlay)

    # --------------------------------------------------------
    # RAPPORT
    # --------------------------------------------------------

    result = {
        "scene": SCENE,
        "reference": reference_band,
        "bande": moving_band,
        "points_reference": len(reference_keypoints),
        "points_mobiles": len(moving_keypoints),
        "correspondances": len(matches),
        "inliers_ransac": inlier_count,
        "ratio_inliers": inlier_ratio,
        "rmse_inliers_px": rmse,
        "ransac_threshold_px": RANSAC_THRESHOLD,
        "a11": float(matrix[0, 0]),
        "a12": float(matrix[0, 1]),
        "tx": float(matrix[0, 2]),
        "a21": float(matrix[1, 0]),
        "a22": float(matrix[1, 1]),
        "ty": float(matrix[1, 2]),
        "statut": (
            "A_EXAMINER"
            if inlier_count >= MIN_INLIERS
            else "INSUFFISANT"
        )
    }

    print("\nStatut :", result["statut"])
    print("Image correspondances :", match_path)
    print("Image superposition :", overlay_path)

    return result


# ============================================================
# EXECUTION
# ============================================================

def main():

    print("=" * 65)
    print("TEST ORB + RANSAC - ALIGNEMENT MULTISPECTRAL")
    print("=" * 65)

    orb = cv2.ORB_create(
        nfeatures=N_FEATURES,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=15,
        fastThreshold=7
    )

    reference_image = read_image(REFERENCE_BAND)
    reference_u8 = normalize_image(reference_image)

    reference_keypoints, reference_descriptors = detect_features(
        reference_u8,
        orb
    )

    print("\nREFERENCE :", REFERENCE_BAND)
    print("Dimensions :", reference_image.shape)
    print("Points ORB :", len(reference_keypoints))

    results = []

    for band in MOVING_BANDS:

        moving_image = read_image(band)

        if moving_image.shape != reference_image.shape:
            print(f"Dimensions incompatibles pour {band}")
            continue

        moving_u8 = normalize_image(moving_image)

        result = analyse_band(
            REFERENCE_BAND,
            band,
            reference_image,
            moving_image,
            reference_u8,
            moving_u8,
            reference_keypoints,
            reference_descriptors,
            orb
        )

        if result is not None:
            results.append(result)

    # Export CSV.
    report_path = OUTPUT_DIR / "rapport_orb_ransac_scene_0000.csv"

    if results:
        with open(
            report_path,
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(results[0].keys())
            )

            writer.writeheader()
            writer.writerows(results)

    print("\n" + "=" * 65)
    print("BILAN FINAL")
    print("=" * 65)

    for result in results:
        print(
            f"{result['bande']} : "
            f"{result['correspondances']} correspondances, "
            f"{result['inliers_ransac']} inliers, "
            f"RMSE = {result['rmse_inliers_px']:.4f} px"
        )

    print("\nRésultats :", OUTPUT_DIR)
    print("Rapport :", report_path)
    print("\nAucune image TIFF n'a été modifiée.")


if __name__ == "__main__":
    main()

