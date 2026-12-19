
import os
import glob
import csv
import cv2
import numpy as np
import rasterio

# ============================================================
# CONTROLE SPATIAL DES INLIERS ORB + RANSAC
# Scenes NIR : 0057, 0067, 0125, 0126
# ============================================================

ROOT = os.getcwd()

DOSSIER_IMAGES = os.path.join(
    ROOT, "05_FISHEYE", "results", "corrigees"
)

DOSSIER_SORTIE = os.path.join(
    ROOT, "06_ALIGNMENT", "results",
    "controle_spatial_inliers"
)

os.makedirs(DOSSIER_SORTIE, exist_ok=True)

SCENES = ["0057", "0067", "0125", "0126"]
BANDE = "NIR"
REFERENCE = "GRE"

NB_FEATURES = 8000
RATIO_TEST = 0.80
SEUIL_RANSAC = 3.0

# ============================================================
# LECTURE TIFF
# ============================================================

def lire_tiff(chemin):
    with rasterio.open(chemin) as src:
        image = src.read(1).astype(np.float32)

    return image


# ============================================================
# CONVERSION EN IMAGE 8 BITS POUR ORB
# ============================================================

def convertir_uint8(image):

    masque = np.isfinite(image)

    if not np.any(masque):
        raise ValueError("Image sans pixels valides")

    valeurs = image[masque]

    p1, p99 = np.percentile(valeurs, [1, 99])

    if p99 <= p1:
        raise ValueError("Contraste insuffisant")

    resultat = np.zeros(image.shape, dtype=np.uint8)

    normalisee = np.clip(
        (image[masque] - p1) / (p99 - p1),
        0, 1
    )

    resultat[masque] = (normalisee * 255).astype(np.uint8)

    return resultat


# ============================================================
# RECHERCHE AUTOMATIQUE DES IMAGES
# ============================================================

def trouver_image(scene, bande):

    motif = os.path.join(
        DOSSIER_IMAGES,
        f"*_{scene}_{bande}_FISHEYE.TIF"
    )

    fichiers = glob.glob(motif)

    if len(fichiers) != 1:
        raise FileNotFoundError(
            f"Image introuvable ou ambiguë : {motif}"
        )

    return fichiers[0]


# ============================================================
# ANALYSE D'UNE SCENE
# ============================================================

def analyser_scene(scene):

    print("\n" + "=" * 65)
    print(f"SCENE {scene} - NIR VERS GRE")
    print("=" * 65)

    chemin_ref = trouver_image(scene, REFERENCE)
    chemin_nir = trouver_image(scene, BANDE)

    image_ref = convertir_uint8(lire_tiff(chemin_ref))
    image_nir = convertir_uint8(lire_tiff(chemin_nir))

    orb = cv2.ORB_create(nfeatures=NB_FEATURES)

    kp_ref, desc_ref = orb.detectAndCompute(image_ref, None)
    kp_nir, desc_nir = orb.detectAndCompute(image_nir, None)

    if desc_ref is None or desc_nir is None:
        raise ValueError("Descripteurs ORB insuffisants")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    paires = matcher.knnMatch(desc_nir, desc_ref, k=2)

    bonnes_correspondances = []

    for paire in paires:
        if len(paire) == 2:
            m, n = paire

            if m.distance < RATIO_TEST * n.distance:
                bonnes_correspondances.append(m)

    if len(bonnes_correspondances) < 12:
        raise ValueError(
            f"Correspondances insuffisantes : "
            f"{len(bonnes_correspondances)}"
        )

    points_nir = np.float32([
        kp_nir[m.queryIdx].pt
        for m in bonnes_correspondances
    ])

    points_ref = np.float32([
        kp_ref[m.trainIdx].pt
        for m in bonnes_correspondances
    ])

    matrice, masque = cv2.estimateAffine2D(
        points_nir,
        points_ref,
        method=cv2.RANSAC,
        ransacReprojThreshold=SEUIL_RANSAC,
        maxIters=10000,
        confidence=0.99,
        refineIters=20
    )

    if matrice is None or masque is None:
        raise ValueError("Estimation RANSAC impossible")

    inliers = masque.ravel().astype(bool)

    total_matches = len(bonnes_correspondances)
    total_inliers = int(np.sum(inliers))
    ratio = total_inliers / total_matches

    # ========================================================
    # REPARTITION DANS UNE GRILLE 3 x 3
    # ========================================================

    hauteur, largeur = image_nir.shape

    grille = np.zeros((3, 3), dtype=int)

    points_inliers = points_nir[inliers]

    for x, y in points_inliers:

        colonne = min(int(x / largeur * 3), 2)
        ligne = min(int(y / hauteur * 3), 2)

        grille[ligne, colonne] += 1

    cellules_occupees = int(np.sum(grille > 0))

    # Couverture spatiale par rectangle englobant
    if total_inliers > 0:

        xmin = float(np.min(points_inliers[:, 0]))
        xmax = float(np.max(points_inliers[:, 0]))
        ymin = float(np.min(points_inliers[:, 1]))
        ymax = float(np.max(points_inliers[:, 1]))

        couverture = (
            (xmax - xmin) * (ymax - ymin)
        ) / (largeur * hauteur)

    else:
        couverture = 0.0

    # ========================================================
    # ERREUR DE REPROJECTION DES INLIERS
    # ========================================================

    points_transformes = cv2.transform(
        points_nir.reshape(-1, 1, 2),
        matrice
    ).reshape(-1, 2)

    erreurs = np.linalg.norm(
        points_transformes - points_ref,
        axis=1
    )

    rmse = float(
        np.sqrt(np.mean(erreurs[inliers] ** 2))
    ) if total_inliers else float("nan")

    # ========================================================
    # IMAGE DE DIAGNOSTIC SPATIAL
    # ========================================================

    diagnostic = cv2.cvtColor(
        image_nir, cv2.COLOR_GRAY2BGR
    )

    # Dessiner les limites de la grille
    for i in range(1, 3):
        x = int(i * largeur / 3)
        y = int(i * hauteur / 3)

        cv2.line(
            diagnostic, (x, 0), (x, hauteur - 1),
            (255, 255, 255), 1
        )

        cv2.line(
            diagnostic, (0, y), (largeur - 1, y),
            (255, 255, 255), 1
        )

    # Inliers en vert, outliers en rouge
    for point, est_inlier in zip(points_nir, inliers):

        x, y = np.round(point).astype(int)

        couleur = (0, 255, 0) if est_inlier else (0, 0, 255)

        cv2.circle(
            diagnostic, (x, y), 4, couleur, -1
        )

    cv2.putText(
        diagnostic,
        f"Scene {scene} | Inliers {total_inliers}/{total_matches}",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    chemin_image = os.path.join(
        DOSSIER_SORTIE,
        f"diagnostic_spatial_{scene}_NIR.png"
    )

    cv2.imwrite(chemin_image, diagnostic)

    # ========================================================
    # RESULTATS
    # ========================================================

    print(f"Correspondances : {total_matches}")
    print(f"Inliers         : {total_inliers}")
    print(f"Ratio           : {ratio:.4f}")
    print(f"RMSE            : {rmse:.4f} px")
    print(f"Cellules occupees : {cellules_occupees}/9")
    print(f"Couverture spatiale : {couverture * 100:.2f} %")

    print("\nREPARTITION DES INLIERS :")

    for ligne in grille:
        print(" | ".join(f"{v:3d}" for v in ligne))

    return {
        "scene": scene,
        "matches": total_matches,
        "inliers": total_inliers,
        "ratio_inliers": ratio,
        "rmse_px": rmse,
        "cellules_occupees": cellules_occupees,
        "couverture_spatiale": couverture,
        "Z11": grille[0, 0],
        "Z12": grille[0, 1],
        "Z13": grille[0, 2],
        "Z21": grille[1, 0],
        "Z22": grille[1, 1],
        "Z23": grille[1, 2],
        "Z31": grille[2, 0],
        "Z32": grille[2, 1],
        "Z33": grille[2, 2],
        "image_diagnostic": chemin_image
    }


# ============================================================
# EXECUTION
# ============================================================

def main():

    resultats = []

    for scene in SCENES:

        try:
            resultat = analyser_scene(scene)
            resultats.append(resultat)

        except Exception as erreur:
            print(f"\nERREUR SCENE {scene} : {erreur}")

    if resultats:

        chemin_csv = os.path.join(
            DOSSIER_SORTIE,
            "rapport_controle_spatial_inliers.csv"
        )

        with open(
            chemin_csv,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as fichier:

            writer = csv.DictWriter(
                fichier,
                fieldnames=resultats[0].keys()
            )

            writer.writeheader()
            writer.writerows(resultats)

        print("\n" + "=" * 65)
        print("CONTROLE TERMINE")
        print("=" * 65)
        print(f"Scenes analysees : {len(resultats)}/4")
        print(f"Rapport : {chemin_csv}")
        print(f"Diagnostics : {DOSSIER_SORTIE}")


if __name__ == "__main__":
    main()
