
import os
import re
import glob
import csv
import shutil
import cv2
import numpy as np
import rasterio

# ============================================================
# ALIGNEMENT MULTISPECTRAL FINAL
# ORB + RANSAC + TRANSFORMATION AFFINE
# 179 SCENES - GRE / NIR / RED / REG
# ============================================================

ROOT = r"C:\Users\diagn\Multispectral_Drone_Project_V2"

INPUT_DIR = os.path.join(
    ROOT, "05_FISHEYE", "results", "corrigees"
)

OUTPUT_DIR = os.path.join(
    ROOT, "06_ALIGNMENT", "results", "alignement_final"
)

REPORT_DIR = os.path.join(OUTPUT_DIR, "rapports")

BANDS = ["GRE", "NIR", "RED", "REG"]
MOVING_BANDS = ["NIR", "RED", "REG"]

# Parametres ORB
ORB_FEATURES = 8000
RATIO_TEST = 0.80

# Parametres RANSAC
RANSAC_THRESHOLD = 3.0
RANSAC_MAX_ITERATIONS = 10000
RANSAC_CONFIDENCE = 0.99

# Criteres minimaux de controle
MIN_MATCHES = 20
MIN_INLIERS = 12
MIN_INLIER_RATIO = 0.25
MAX_RMSE = 2.5

# Limites de securite pour detecter une transformation aberrante
MIN_SCALE = 0.80
MAX_SCALE = 1.20
MAX_TRANSLATION = 200.0

for band in BANDS:
    os.makedirs(
        os.path.join(OUTPUT_DIR, band),
        exist_ok=True
    )

os.makedirs(REPORT_DIR, exist_ok=True)


# ============================================================
# OUTILS
# ============================================================

def trouver_fichier(scene, band):

    pattern = os.path.join(
        INPUT_DIR,
        f"*_{scene}_{band}_FISHEYE.TIF"
    )

    fichiers = glob.glob(pattern)

    if len(fichiers) != 1:
        raise FileNotFoundError(
            f"{scene} {band}: {len(fichiers)} fichier(s) trouve(s)"
        )

    return fichiers[0]


def lire_image(path):

    with rasterio.open(path) as src:

        image = src.read(1).astype(np.float32)

        profile = src.profile.copy()
        tags = src.tags()
        band_tags = src.tags(1)

    if image.ndim != 2:
        raise ValueError("Image non monobande.")

    return image, profile, tags, band_tags


def normaliser(image):

    masque = np.isfinite(image)

    if np.sum(masque) < 100:
        raise ValueError("Trop peu de pixels valides.")

    valeurs = image[masque]

    p1, p99 = np.percentile(valeurs, [1, 99])

    if p99 <= p1:
        raise ValueError("Contraste insuffisant.")

    resultat = np.zeros(image.shape, dtype=np.uint8)

    resultat[masque] = np.clip(
        (image[masque] - p1) / (p99 - p1) * 255,
        0,
        255
    ).astype(np.uint8)

    return resultat


def preparer_orb(image):

    image8 = normaliser(image)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    return clahe.apply(image8)


def sauvegarder_tiff(
    path,
    image,
    profile,
    tags=None,
    band_tags=None
):

    nouveau_profile = profile.copy()

    nouveau_profile.update(
        driver="GTiff",
        dtype="float32",
        count=1,
        compress="deflate"
    )

    with rasterio.open(
        path,
        "w",
        **nouveau_profile
    ) as dst:

        dst.write(image.astype(np.float32), 1)

        if tags:
            dst.update_tags(**tags)

        if band_tags:
            dst.update_tags(1, **band_tags)


# ============================================================
# ALIGNEMENT ORB + RANSAC
# ============================================================

def aligner_orb_ransac(reference, moving):

    ref8 = preparer_orb(reference)
    mov8 = preparer_orb(moving)

    orb = cv2.ORB_create(
        nfeatures=ORB_FEATURES,
        scaleFactor=1.2,
        nlevels=8
    )

    kp_ref, desc_ref = orb.detectAndCompute(
        ref8, None
    )

    kp_mov, desc_mov = orb.detectAndCompute(
        mov8, None
    )

    if desc_ref is None or desc_mov is None:
        raise ValueError("Descripteurs ORB indisponibles.")

    matcher = cv2.BFMatcher(
        cv2.NORM_HAMMING
    )

    correspondances = matcher.knnMatch(
        desc_mov,
        desc_ref,
        k=2
    )

    bonnes = []

    for paire in correspondances:

        if len(paire) < 2:
            continue

        m, n = paire

        if m.distance < RATIO_TEST * n.distance:
            bonnes.append(m)

    nb_matches = len(bonnes)

    if nb_matches < MIN_MATCHES:
        raise ValueError(
            f"Correspondances insuffisantes: {nb_matches}"
        )

    points_mov = np.float32([
        kp_mov[m.queryIdx].pt for m in bonnes
    ])

    points_ref = np.float32([
        kp_ref[m.trainIdx].pt for m in bonnes
    ])

    M, masque = cv2.estimateAffine2D(
        points_mov,
        points_ref,
        method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_THRESHOLD,
        maxIters=RANSAC_MAX_ITERATIONS,
        confidence=RANSAC_CONFIDENCE,
        refineIters=20
    )

    if M is None or masque is None:
        raise ValueError("Estimation affine RANSAC impossible.")

    masque = masque.ravel().astype(bool)

    nb_inliers = int(np.sum(masque))

    ratio = nb_inliers / nb_matches

    if nb_inliers < MIN_INLIERS:
        raise ValueError(
            f"Inliers insuffisants: {nb_inliers}"
        )

    # Erreur de reprojection sur les inliers
    points_mov_in = points_mov[masque]
    points_ref_in = points_ref[masque]

    points_predits = cv2.transform(
        points_mov_in.reshape(-1, 1, 2),
        M
    ).reshape(-1, 2)

    erreurs = np.linalg.norm(
        points_predits - points_ref_in,
        axis=1
    )

    rmse = float(
        np.sqrt(np.mean(erreurs ** 2))
    )

    # Controle de l'echelle et de la translation
    valeurs_singulieres = np.linalg.svd(
        M[:, :2],
        compute_uv=False
    )

    scale_min = float(np.min(valeurs_singulieres))
    scale_max = float(np.max(valeurs_singulieres))

    translation_x = float(M[0, 2])
    translation_y = float(M[1, 2])

    controles = {
        "ratio_inliers": ratio,
        "rmse": rmse,
        "scale_min": scale_min,
        "scale_max": scale_max,
        "translation_x": translation_x,
        "translation_y": translation_y
    }

    # Controle de qualite
    raisons = []

    if ratio < MIN_INLIER_RATIO:
        raisons.append("RATIO_INLIERS_FAIBLE")

    if rmse > MAX_RMSE:
        raisons.append("RMSE_ELEVEE")

    if scale_min < MIN_SCALE or scale_max > MAX_SCALE:
        raisons.append("ECHELLE_ABERRANTE")

    if max(
        abs(translation_x),
        abs(translation_y)
    ) > MAX_TRANSLATION:
        raisons.append("TRANSLATION_ABERRANTE")

    statut = "A_VERIFIER" if raisons else "ACCEPTE"

    return (
        M,
        nb_matches,
        nb_inliers,
        controles,
        statut,
        ";".join(raisons)
    )


# ============================================================
# APPLICATION DE LA TRANSFORMATION
# ============================================================

def appliquer_transformation(reference, moving, M):

    hauteur, largeur = reference.shape

    # Remplacer temporairement les valeurs non finies
    # pour eviter leur propagation dans l'interpolation.
    masque_validite = np.isfinite(moving).astype(np.uint8)

    image_propre = np.where(
        np.isfinite(moving),
        moving,
        0
    ).astype(np.float32)

    image_alignee = cv2.warpAffine(
        image_propre,
        M,
        (largeur, hauteur),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    masque_aligne = cv2.warpAffine(
        masque_validite,
        M,
        (largeur, hauteur),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    image_alignee[masque_aligne == 0] = np.nan

    return image_alignee


# ============================================================
# DETECTION AUTOMATIQUE DES SCENES
# ============================================================

print("=" * 75)
print("ALIGNEMENT MULTISPECTRAL FINAL - ORB + RANSAC")
print("=" * 75)

fichiers_gre = glob.glob(
    os.path.join(INPUT_DIR, "*_GRE_FISHEYE.TIF")
)

scenes = set()

for path in fichiers_gre:

    nom = os.path.basename(path)

    match = re.search(
        r"_(\d{4})_GRE_FISHEYE\.TIF$",
        nom,
        re.IGNORECASE
    )

    if match:
        scenes.add(match.group(1))

scenes = sorted(scenes)

print(f"\nScenes detectees : {len(scenes)}")

if len(scenes) == 0:
    raise RuntimeError("Aucune scene detectee.")

# ============================================================
# TRAITEMENT
# ============================================================

rapport = []

total_acceptees = 0
total_a_verifier = 0
total_erreurs = 0

for numero, scene in enumerate(scenes, start=1):

    print("\n" + "=" * 65)
    print(f"SCENE {scene} ({numero}/{len(scenes)})")
    print("=" * 65)

    try:

        path_gre = trouver_fichier(scene, "GRE")

        reference, profile_gre, tags_gre, band_tags_gre = (
            lire_image(path_gre)
        )

        # GRE est la reference : copie sans transformation.
        nom_gre = os.path.basename(path_gre).replace(
            "_FISHEYE.TIF",
            "_ALIGNED.TIF"
        )

        sortie_gre = os.path.join(
            OUTPUT_DIR, "GRE", nom_gre
        )

        shutil.copy2(path_gre, sortie_gre)

        for band in MOVING_BANDS:

            ligne = {
                "scene": scene,
                "bande": band,
                "matches": 0,
                "inliers": 0,
                "ratio_inliers": np.nan,
                "rmse_px": np.nan,
                "scale_min": np.nan,
                "scale_max": np.nan,
                "translation_x": np.nan,
                "translation_y": np.nan,
                "statut": "ERREUR",
                "motif": ""
            }

            try:

                path_moving = trouver_fichier(
                    scene, band
                )

                moving, profile, tags, band_tags = (
                    lire_image(path_moving)
                )

                if moving.shape != reference.shape:
                    raise ValueError(
                        "Dimensions differentes."
                    )

                (
                    M,
                    matches,
                    inliers,
                    controles,
                    statut,
                    motif
                ) = aligner_orb_ransac(
                    reference,
                    moving
                )

                ligne.update({
                    "matches": matches,
                    "inliers": inliers,
                    "ratio_inliers": controles["ratio_inliers"],
                    "rmse_px": controles["rmse"],
                    "scale_min": controles["scale_min"],
                    "scale_max": controles["scale_max"],
                    "translation_x": controles["translation_x"],
                    "translation_y": controles["translation_y"],
                    "statut": statut,
                    "motif": motif
                })

                print(
                    f"{band} | matches={matches} "
                    f"| inliers={inliers} "
                    f"| ratio={controles['ratio_inliers']:.3f} "
                    f"| RMSE={controles['rmse']:.3f} "
                    f"| {statut}"
                )

                # On sauvegarde les estimations valides,
                # meme si elles sont marquees A_VERIFIER.
                # Elles restent identifiees dans le rapport.
                image_alignee = appliquer_transformation(
                    reference,
                    moving,
                    M
                )

                nom_sortie = os.path.basename(
                    path_moving
                ).replace(
                    "_FISHEYE.TIF",
                    "_ALIGNED.TIF"
                )

                sortie = os.path.join(
                    OUTPUT_DIR,
                    band,
                    nom_sortie
                )

                sauvegarder_tiff(
                    sortie,
                    image_alignee,
                    profile,
                    tags,
                    band_tags
                )

                if statut == "ACCEPTE":
                    total_acceptees += 1
                else:
                    total_a_verifier += 1

            except Exception as e:

                ligne["motif"] = str(e)

                print(
                    f"{band} | ECHEC : {e}"
                )

                total_erreurs += 1

            rapport.append(ligne)

    except Exception as e:

        print(
            f"ERREUR SCENE {scene} : {e}"
        )

        for band in MOVING_BANDS:

            rapport.append({
                "scene": scene,
                "bande": band,
                "matches": 0,
                "inliers": 0,
                "ratio_inliers": np.nan,
                "rmse_px": np.nan,
                "scale_min": np.nan,
                "scale_max": np.nan,
                "translation_x": np.nan,
                "translation_y": np.nan,
                "statut": "ERREUR_REFERENCE",
                "motif": str(e)
            })

            total_erreurs += 1


# ============================================================
# RAPPORT CSV
# ============================================================

chemin_rapport = os.path.join(
    REPORT_DIR,
    "rapport_alignement_final_179_scenes.csv"
)

colonnes = [
    "scene",
    "bande",
    "matches",
    "inliers",
    "ratio_inliers",
    "rmse_px",
    "scale_min",
    "scale_max",
    "translation_x",
    "translation_y",
    "statut",
    "motif"
]

with open(
    chemin_rapport,
    "w",
    newline="",
    encoding="utf-8-sig"
) as fichier:

    writer = csv.DictWriter(
        fichier,
        fieldnames=colonnes
    )

    writer.writeheader()
    writer.writerows(rapport)


# ============================================================
# BILAN FINAL
# ============================================================

print("\n" + "=" * 75)
print("BILAN ALIGNEMENT MULTISPECTRAL")
print("=" * 75)

print(f"Scenes detectees       : {len(scenes)}")
print(f"Alignements acceptes   : {total_acceptees}")
print(f"Alignements a verifier : {total_a_verifier}")
print(f"Erreurs                : {total_erreurs}")

print("\nBILAN PAR BANDE")

for band in MOVING_BANDS:

    lignes = [
        r for r in rapport
        if r["bande"] == band
    ]

    acceptes = sum(
        r["statut"] == "ACCEPTE"
        for r in lignes
    )

    a_verifier = sum(
        r["statut"] == "A_VERIFIER"
        for r in lignes
    )

    erreurs = sum(
        r["statut"] not in ["ACCEPTE", "A_VERIFIER"]
        for r in lignes
    )

    print(
        f"{band} : acceptes={acceptes}, "
        f"a verifier={a_verifier}, erreurs={erreurs}"
    )

print("\n" + "=" * 75)
print("TRAITEMENT TERMINE")
print("=" * 75)

print(f"Rapport : {chemin_rapport}")
print(f"Resultats : {OUTPUT_DIR}")

print("\nLes TIFF sources n'ont pas ete modifies.")
