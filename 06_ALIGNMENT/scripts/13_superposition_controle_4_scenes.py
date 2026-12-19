
import os
import glob
import cv2
import numpy as np
import rasterio

# ============================================================
# SUPERPOSITION VISUELLE GRE / NIR
# CONTROLE DES 4 SCENES A VERIFIER
# ============================================================

ROOT = os.getcwd()

DOSSIER_IMAGES = os.path.join(
    ROOT, "05_FISHEYE", "results", "corrigees"
)

DOSSIER_SORTIE = os.path.join(
    ROOT, "06_ALIGNMENT", "results",
    "superposition_controle_4_scenes"
)

SCENES = ["0057", "0067", "0125", "0126"]

NB_FEATURES = 8000
RATIO_TEST = 0.80
SEUIL_RANSAC = 3.0

os.makedirs(DOSSIER_SORTIE, exist_ok=True)


# ============================================================
# RECHERCHE DES IMAGES
# ============================================================

def trouver_image(scene, bande):

    motif = os.path.join(
        DOSSIER_IMAGES,
        f"*_{scene}_{bande}_FISHEYE.TIF"
    )

    fichiers = glob.glob(motif)

    if len(fichiers) != 1:
        raise FileNotFoundError(
            f"Image {bande} introuvable pour scene {scene}"
        )

    return fichiers[0]


# ============================================================
# LECTURE TIFF
# ============================================================

def lire_image(chemin):

    with rasterio.open(chemin) as src:
        image = src.read(1).astype(np.float32)

    return image


# ============================================================
# NORMALISATION VISUELLE
# ============================================================

def normaliser(image):

    masque = np.isfinite(image)

    if not np.any(masque):
        raise ValueError("Aucun pixel valide")

    p1, p99 = np.percentile(image[masque], [1, 99])

    if p99 <= p1:
        raise ValueError("Contraste insuffisant")

    resultat = np.zeros(image.shape, dtype=np.uint8)

    valeurs = np.clip(
        (image[masque] - p1) / (p99 - p1),
        0, 1
    )

    resultat[masque] = (valeurs * 255).astype(np.uint8)

    return resultat


# ============================================================
# ESTIMATION ORB + RANSAC
# ============================================================

def calculer_transformation(nir, gre):

    orb = cv2.ORB_create(nfeatures=NB_FEATURES)

    kp_nir, desc_nir = orb.detectAndCompute(nir, None)
    kp_gre, desc_gre = orb.detectAndCompute(gre, None)

    if desc_nir is None or desc_gre is None:
        raise ValueError("Descripteurs ORB indisponibles")

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    paires = matcher.knnMatch(desc_nir, desc_gre, k=2)

    bonnes = []

    for paire in paires:
        if len(paire) == 2:
            m, n = paire

            if m.distance < RATIO_TEST * n.distance:
                bonnes.append(m)

    if len(bonnes) < 12:
        raise ValueError("Pas assez de correspondances")

    points_nir = np.float32([
        kp_nir[m.queryIdx].pt for m in bonnes
    ])

    points_gre = np.float32([
        kp_gre[m.trainIdx].pt for m in bonnes
    ])

    matrice, masque = cv2.estimateAffine2D(
        points_nir,
        points_gre,
        method=cv2.RANSAC,
        ransacReprojThreshold=SEUIL_RANSAC,
        maxIters=10000,
        confidence=0.99,
        refineIters=20
    )

    if matrice is None or masque is None:
        raise ValueError("Echec de la transformation RANSAC")

    return (
        matrice,
        masque.ravel().astype(bool),
        bonnes,
        kp_nir,
        kp_gre
    )


# ============================================================
# CREATION DU DAMIER
# ============================================================

def creer_damier(gre, nir, taille=160):

    hauteur, largeur = gre.shape

    resultat = np.zeros(
        (hauteur, largeur),
        dtype=np.uint8
    )

    for y in range(0, hauteur, taille):
        for x in range(0, largeur, taille):

            y2 = min(y + taille, hauteur)
            x2 = min(x + taille, largeur)

            if ((x // taille) + (y // taille)) % 2 == 0:
                resultat[y:y2, x:x2] = gre[y:y2, x:x2]
            else:
                resultat[y:y2, x:x2] = nir[y:y2, x:x2]

    return resultat


# ============================================================
# ANALYSE D'UNE SCENE
# ============================================================

def analyser_scene(scene):

    print("\n" + "=" * 65)
    print(f"SCENE {scene}")
    print("=" * 65)

    chemin_gre = trouver_image(scene, "GRE")
    chemin_nir = trouver_image(scene, "NIR")

    image_gre = lire_image(chemin_gre)
    image_nir = lire_image(chemin_nir)

    if image_gre.shape != image_nir.shape:
        raise ValueError("Dimensions GRE/NIR différentes")

    gre = normaliser(image_gre)
    nir = normaliser(image_nir)

    matrice, inliers, bonnes, kp_nir, kp_gre = (
        calculer_transformation(nir, gre)
    )

    hauteur, largeur = gre.shape

    # --------------------------------------------------------
    # TRANSFORMATION NIR VERS GRE
    # --------------------------------------------------------

    nir_aligne = cv2.warpAffine(
        nir,
        matrice,
        (largeur, hauteur),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    # Masque des pixels valides après transformation
    masque_source = (
        np.isfinite(image_nir).astype(np.uint8) * 255
    )

    masque_aligne = cv2.warpAffine(
        masque_source,
        matrice,
        (largeur, hauteur),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    masque_valide = masque_aligne > 0

    # --------------------------------------------------------
    # 1. SUPERPOSITION ROUGE / CYAN
    # --------------------------------------------------------

    superposition = np.zeros(
        (hauteur, largeur, 3),
        dtype=np.uint8
    )

    # GRE en rouge
    superposition[:, :, 2] = gre

    # NIR aligné en cyan (vert + bleu)
    superposition[:, :, 1] = nir_aligne
    superposition[:, :, 0] = nir_aligne

    # Les zones sans NIR valide restent visibles en rouge
    superposition[~masque_valide, 0] = 0
    superposition[~masque_valide, 1] = 0

    chemin_superposition = os.path.join(
        DOSSIER_SORTIE,
        f"superposition_{scene}_GRE_NIR.png"
    )

    cv2.imwrite(chemin_superposition, superposition)

    # --------------------------------------------------------
    # 2. DAMIER
    # --------------------------------------------------------

    damier = creer_damier(gre, nir_aligne)

    chemin_damier = os.path.join(
        DOSSIER_SORTIE,
        f"damier_{scene}_GRE_NIR.png"
    )

    cv2.imwrite(chemin_damier, damier)

    # --------------------------------------------------------
    # 3. CORRESPONDANCES ORB
    # --------------------------------------------------------

    dessin = cv2.drawMatches(
        nir,
        kp_nir,
        gre,
        kp_gre,
        bonnes,
        None,
        matchColor=(0, 255, 0),
        singlePointColor=(0, 0, 255),
        matchesMask=inliers.astype(np.uint8).tolist(),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    chemin_correspondances = os.path.join(
        DOSSIER_SORTIE,
        f"correspondances_{scene}_GRE_NIR.png"
    )

    cv2.imwrite(chemin_correspondances, dessin)

    # --------------------------------------------------------
    # METRIQUES
    # --------------------------------------------------------

    points_nir = np.float32([
        kp_nir[m.queryIdx].pt for m in bonnes
    ])

    points_gre = np.float32([
        kp_gre[m.trainIdx].pt for m in bonnes
    ])

    transformes = cv2.transform(
        points_nir.reshape(-1, 1, 2),
        matrice
    ).reshape(-1, 2)

    erreurs = np.linalg.norm(
        transformes - points_gre,
        axis=1
    )

    nombre_inliers = int(np.sum(inliers))
    rmse = float(
        np.sqrt(np.mean(erreurs[inliers] ** 2))
    )

    print(f"Correspondances : {len(bonnes)}")
    print(f"Inliers         : {nombre_inliers}")
    print(f"Ratio inliers    : {nombre_inliers / len(bonnes):.4f}")
    print(f"RMSE             : {rmse:.4f} px")
    print("\nMatrice de transformation :")
    print(matrice)

    print("\nFichiers produits :")
    print(chemin_superposition)
    print(chemin_damier)
    print(chemin_correspondances)


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    erreurs = 0

    for scene in SCENES:

        try:
            analyser_scene(scene)

        except Exception as erreur:
            erreurs += 1
            print(f"ERREUR SCENE {scene} : {erreur}")

    print("\n" + "=" * 65)
    print("CONTROLE VISUEL TERMINE")
    print("=" * 65)
    print(f"Scenes traitees : {len(SCENES) - erreurs}/4")
    print(f"Erreurs         : {erreurs}")
    print(f"Dossier         : {DOSSIER_SORTIE}")


if __name__ == "__main__":
    main()
