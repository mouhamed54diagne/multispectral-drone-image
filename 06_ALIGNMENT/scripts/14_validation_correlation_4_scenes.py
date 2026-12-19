
import os
import glob
import csv
import cv2
import numpy as np
import rasterio

ROOT = os.getcwd()

DOSSIER = os.path.join(
    ROOT, "05_FISHEYE", "results", "corrigees"
)

SORTIE = os.path.join(
    ROOT, "06_ALIGNMENT", "results",
    "validation_correlation_4_scenes"
)

os.makedirs(SORTIE, exist_ok=True)

SCENES = ["0057", "0067", "0125", "0126"]

NB_FEATURES = 8000
RATIO_TEST = 0.80
SEUIL_RANSAC = 3.0


def lire(chemin):
    with rasterio.open(chemin) as src:
        return src.read(1).astype(np.float32)


def trouver(scene, bande):
    fichiers = glob.glob(
        os.path.join(DOSSIER, f"*_{scene}_{bande}_FISHEYE.TIF")
    )
    if len(fichiers) != 1:
        raise FileNotFoundError(f"{scene} {bande}")
    return fichiers[0]


def normaliser(image):
    masque = np.isfinite(image)
    p1, p99 = np.percentile(image[masque], [1, 99])

    resultat = np.zeros(image.shape, np.uint8)

    if p99 <= p1:
        raise ValueError("Contraste insuffisant")

    resultat[masque] = (
        np.clip((image[masque] - p1) / (p99 - p1), 0, 1)
        * 255
    ).astype(np.uint8)

    return resultat


def gradient(image):
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    return mag


def correlation(a, b, masque):
    valid = masque & np.isfinite(a) & np.isfinite(b)

    if np.sum(valid) < 1000:
        return float("nan")

    x = a[valid].astype(np.float64)
    y = b[valid].astype(np.float64)

    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")

    return float(np.corrcoef(x, y)[0, 1])


def transformation_orb(nir, gre):
    orb = cv2.ORB_create(nfeatures=NB_FEATURES)

    kp1, d1 = orb.detectAndCompute(nir, None)
    kp2, d2 = orb.detectAndCompute(gre, None)

    if d1 is None or d2 is None:
        raise ValueError("Descripteurs absents")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    paires = matcher.knnMatch(d1, d2, k=2)

    bonnes = [
        m for paire in paires if len(paire) == 2
        for m, n in [paire]
        if m.distance < RATIO_TEST * n.distance
    ]

    if len(bonnes) < 12:
        raise ValueError("Correspondances insuffisantes")

    p1 = np.float32([kp1[m.queryIdx].pt for m in bonnes])
    p2 = np.float32([kp2[m.trainIdx].pt for m in bonnes])

    M, masque = cv2.estimateAffine2D(
        p1, p2,
        method=cv2.RANSAC,
        ransacReprojThreshold=SEUIL_RANSAC,
        maxIters=10000,
        confidence=0.99,
        refineIters=20
    )

    if M is None or masque is None:
        raise ValueError("RANSAC impossible")

    return M, len(bonnes), int(masque.sum())


def analyser(scene):
    gre_brut = lire(trouver(scene, "GRE"))
    nir_brut = lire(trouver(scene, "NIR"))

    gre = normaliser(gre_brut)
    nir = normaliser(nir_brut)

    M, matches, inliers = transformation_orb(nir, gre)

    h, w = gre.shape

    nir_aligne = cv2.warpAffine(
        nir, M, (w, h),
        flags=cv2.INTER_LINEAR
    )

    masque_source = (
        np.isfinite(nir_brut).astype(np.uint8) * 255
    )

    masque = cv2.warpAffine(
        masque_source, M, (w, h),
        flags=cv2.INTER_NEAREST
    ) > 0

    # Zone commune valide, en excluant les bords
    masque[:20, :] = False
    masque[-20:, :] = False
    masque[:, :20] = False
    masque[:, -20:] = False

    grad_gre = gradient(gre)
    grad_nir_avant = gradient(nir)
    grad_nir_apres = gradient(nir_aligne)

    avant = correlation(
        grad_gre, grad_nir_avant,
        np.isfinite(grad_nir_avant)
    )

    apres = correlation(
        grad_gre, grad_nir_apres,
        masque
    )

    gain = apres - avant

    return {
        "scene": scene,
        "matches": matches,
        "inliers": inliers,
        "ratio_inliers": inliers / matches,
        "correlation_avant": avant,
        "correlation_apres": apres,
        "gain": gain,
        "matrice": str(M.tolist())
    }


def main():
    resultats = []

    for scene in SCENES:
        try:
            r = analyser(scene)
            resultats.append(r)

            print("\nSCENE", scene)
            print("Matches :", r["matches"])
            print("Inliers :", r["inliers"])
            print("Correlation avant :", round(r["correlation_avant"], 5))
            print("Correlation apres :", round(r["correlation_apres"], 5))
            print("Gain :", round(r["gain"], 5))

        except Exception as e:
            print("ERREUR", scene, ":", e)

    if resultats:
        chemin = os.path.join(SORTIE, "rapport_correlation.csv")

        with open(chemin, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f, fieldnames=resultats[0].keys()
            )
            writer.writeheader()
            writer.writerows(resultats)

        print("\nRapport :", chemin)


if __name__ == "__main__":
    main()
