
import os
import csv
import glob
import cv2
import numpy as np

ROOT = r"C:\Users\diagn\Multispectral_Drone_Project_V2"
INPUT_DIR = os.path.join(ROOT, "05_FISHEYE", "results", "corrigees")
OUTPUT_DIR = os.path.join(ROOT, "06_ALIGNMENT", "results", "validation_ecc_5_scenes")

SCENES = ["0000", "0045", "0089", "0134", "0178"]
BANDS = ["NIR", "RED", "REG"]

os.makedirs(OUTPUT_DIR, exist_ok=True)

ORB_FEATURES = 8000
RATIO_TEST = 0.80
RANSAC_THRESHOLD = 3.0
ECC_ITERATIONS = 150
ECC_EPSILON = 1e-6


def lire_image(scene, band):
    pattern = os.path.join(
        INPUT_DIR, f"*_{scene}_{band}_FISHEYE.TIF"
    )
    fichiers = glob.glob(pattern)

    if len(fichiers) != 1:
        raise FileNotFoundError(
            f"Scène {scene}, bande {band} : "
            f"{len(fichiers)} fichier(s) trouvé(s)."
        )

    image = cv2.imread(fichiers[0], cv2.IMREAD_UNCHANGED)

    if image is None:
        raise ValueError(f"Lecture impossible : {fichiers[0]}")

    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return image.astype(np.float32)


def normaliser(image):
    valeurs = image[np.isfinite(image)]

    if len(valeurs) == 0:
        raise ValueError("Image sans pixels valides.")

    p1, p99 = np.percentile(valeurs, [1, 99])

    if p99 <= p1:
        raise ValueError("Contraste insuffisant.")

    resultat = np.zeros(image.shape, dtype=np.uint8)
    masque = np.isfinite(image)

    resultat[masque] = np.clip(
        (image[masque] - p1) / (p99 - p1) * 255,
        0, 255
    ).astype(np.uint8)

    return resultat


def preparer_orb(image):
    image8 = normaliser(image)
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    return clahe.apply(image8)


def gradient(image):
    image = image.astype(np.float32)
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def correlation(reference, moving):
    a = gradient(reference)
    b = gradient(moving)

    masque = np.isfinite(a) & np.isfinite(b)

    av = a[masque]
    bv = b[masque]

    if len(av) < 100 or np.std(av) == 0 or np.std(bv) == 0:
        return float("nan")

    return float(np.corrcoef(av, bv)[0, 1])


def aligner_orb(reference, moving):
    ref8 = preparer_orb(reference)
    mov8 = preparer_orb(moving)

    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)

    kp_ref, desc_ref = orb.detectAndCompute(ref8, None)
    kp_mov, desc_mov = orb.detectAndCompute(mov8, None)

    if desc_ref is None or desc_mov is None:
        raise ValueError("Descripteurs ORB insuffisants.")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = matcher.knnMatch(desc_mov, desc_ref, k=2)

    bons = [
        m for paire in matches
        if len(paire) == 2
        for m, n in [paire]
        if m.distance < RATIO_TEST * n.distance
    ]

    if len(bons) < 10:
        raise ValueError(f"Seulement {len(bons)} correspondances.")

    pts_mov = np.float32([kp_mov[m.queryIdx].pt for m in bons])
    pts_ref = np.float32([kp_ref[m.trainIdx].pt for m in bons])

    M, masque = cv2.estimateAffine2D(
        pts_mov, pts_ref,
        method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_THRESHOLD,
        maxIters=10000,
        confidence=0.99,
        refineIters=20
    )

    if M is None or masque is None:
        raise ValueError("Échec RANSAC.")

    inliers = int(np.sum(masque))

    if inliers < 10:
        raise ValueError("Inliers insuffisants.")

    h, w = reference.shape

    image_orb = cv2.warpAffine(
        moving, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    return M, image_orb, len(bons), inliers


def appliquer_ecc(reference, moving, M):
    ref8 = preparer_orb(reference)
    mov8 = preparer_orb(moving)

    warp = cv2.invertAffineTransform(M).astype(np.float32)

    critere = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        ECC_ITERATIONS,
        ECC_EPSILON
    )

    score, warp = cv2.findTransformECC(
        ref8, mov8, warp,
        cv2.MOTION_AFFINE,
        critere,
        None,
        5
    )

    h, w = reference.shape

    image_ecc = cv2.warpAffine(
        moving, warp, (w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    return image_ecc, float(score)


print("=" * 70)
print("VALIDATION ECC SUR 5 SCENES")
print("=" * 70)

resultats = []

for scene in SCENES:
    print(f"\n\nSCENE : {scene}")
    print("-" * 60)

    try:
        reference = lire_image(scene, "GRE")
    except Exception as e:
        print(f"ERREUR REFERENCE : {e}")
        continue

    dossier = os.path.join(OUTPUT_DIR, scene)
    os.makedirs(dossier, exist_ok=True)

    for band in BANDS:
        ligne = {
            "scene": scene,
            "bande": band,
            "matches_orb": 0,
            "inliers_ransac": 0,
            "correlation_initiale": np.nan,
            "correlation_orb_ransac": np.nan,
            "correlation_ecc": np.nan,
            "score_ecc": np.nan,
            "gain_ecc": np.nan,
            "statut": "ERREUR"
        }

        print(f"\nBANDE : {band}")

        try:
            moving = lire_image(scene, band)

            if moving.shape != reference.shape:
                raise ValueError("Dimensions différentes.")

            corr_initiale = correlation(reference, moving)

            M, image_orb, matches, inliers = aligner_orb(
                reference, moving
            )

            corr_orb = correlation(reference, image_orb)

            image_ecc, score_ecc = appliquer_ecc(
                reference, moving, M
            )

            corr_ecc = correlation(reference, image_ecc)
            gain = corr_ecc - corr_orb

            ligne.update({
                "matches_orb": matches,
                "inliers_ransac": inliers,
                "correlation_initiale": corr_initiale,
                "correlation_orb_ransac": corr_orb,
                "correlation_ecc": corr_ecc,
                "score_ecc": score_ecc,
                "gain_ecc": gain,
                "statut": "OK"
            })

            print(f"Correspondances ORB : {matches}")
            print(f"Inliers RANSAC : {inliers}")
            print(f"Corrélation initiale : {corr_initiale:.6f}")
            print(f"Après ORB + RANSAC : {corr_orb:.6f}")
            print(f"Score ECC : {score_ecc:.6f}")
            print(f"Après ECC : {corr_ecc:.6f}")
            print(f"Gain ECC : {gain:+.6f}")

            cv2.imwrite(
                os.path.join(dossier, f"{band}_ORB_RANSAC.png"),
                normaliser(image_orb)
            )

            cv2.imwrite(
                os.path.join(dossier, f"{band}_ECC_INTENSITE.png"),
                normaliser(image_ecc)
            )

        except Exception as e:
            ligne["statut"] = f"ERREUR: {str(e)}"
            print(f"ERREUR : {e}")

        resultats.append(ligne)


rapport = os.path.join(
    OUTPUT_DIR, "rapport_validation_ecc_5_scenes.csv"
)

colonnes = [
    "scene", "bande", "matches_orb", "inliers_ransac",
    "correlation_initiale", "correlation_orb_ransac",
    "correlation_ecc", "score_ecc", "gain_ecc", "statut"
]

with open(rapport, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=colonnes)
    writer.writeheader()
    writer.writerows(resultats)


print("\n\n" + "=" * 70)
print("BILAN FINAL")
print("=" * 70)

for band in BANDS:
    lignes = [
        r for r in resultats
        if r["bande"] == band and r["statut"] == "OK"
    ]

    print(f"\nBANDE : {band}")
    print(f"Scènes réussies : {len(lignes)}/{len(SCENES)}")

    if lignes:
        gains = np.array([r["gain_ecc"] for r in lignes])
        print(f"Gain moyen ECC : {np.mean(gains):+.6f}")
        print(f"Gain médian ECC : {np.median(gains):+.6f}")
        print(f"Scènes améliorées : {np.sum(gains > 0)}/{len(gains)}")

print("\n" + "=" * 70)
print("VALIDATION TERMINEE")
print("=" * 70)
print(f"Rapport : {rapport}")
print(f"Dossier : {OUTPUT_DIR}")
print("Aucun TIFF source n'a été modifié.")
