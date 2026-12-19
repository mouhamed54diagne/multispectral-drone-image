

import os
import re
import csv
import cv2
import numpy as np
import rasterio

from pathlib import Path
from collections import defaultdict

# ============================================================
# ALIGNEMENT MULTISPECTRAL ROBUSTE - VERSION COMPATIBLE OPENCV 5
# SIFT + ORB + RANSAC
# Validation sur correspondances independantes
# ============================================================

ROOT = Path(r"C:\Users\diagn\Multispectral_Drone_Project_V2")

INPUT_DIR = ROOT / "05_FISHEYE" / "results" / "corrigees"

OUTPUT_DIR = ROOT / "06_ALIGNMENT" / "results" / "alignement_ameliore_v2"
REPORT_DIR = OUTPUT_DIR / "rapports"

BANDS = ["NIR", "RED", "REG"]
REFERENCE = "GRE"

# Parametres de detection
MAX_FEATURES = 10000
RATIO_TEST = 0.78
RANSAC_THRESHOLD = 2.5
MAX_ITERATIONS = 10000
CONFIDENCE = 0.99

# Validation independante
TEST_RATIO = 0.25
MIN_MATCHES = 30
MIN_TRAIN_MATCHES = 20
MIN_TEST_MATCHES = 8
MIN_INLIERS = 12
MIN_INLIER_RATIO = 0.25
MAX_TEST_MEDIAN = 3.0
MAX_TEST_P80 = 6.0

# Contraintes geometriques
MIN_SCALE = 0.80
MAX_SCALE = 1.20
MAX_TRANSLATION = 200

# Reproductibilite
RANDOM_SEED = 42

cv2.setRNGSeed(RANDOM_SEED)

print("=" * 72)
print("ALIGNEMENT MULTISPECTRAL ROBUSTE - VERSION 2")
print("=" * 72)
print("OpenCV :", cv2.__version__)
print("SIFT :", hasattr(cv2, "SIFT_create"))
print("ORB :", hasattr(cv2, "ORB_create"))
print("RANSAC :", hasattr(cv2, "RANSAC"))
print()


# ============================================================
# OUTILS
# ============================================================

def creer_dossiers():
    for band in [REFERENCE] + BANDS:
        (OUTPUT_DIR / band).mkdir(parents=True, exist_ok=True)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def trouver_images():
    scenes = {}

    pattern = re.compile(r"_(\d{4})_GRE_FISHEYE\.TIF$", re.IGNORECASE)

    for fichier in INPUT_DIR.glob("*_GRE_FISHEYE.TIF"):
        match = pattern.search(fichier.name)

        if match:
            scene = match.group(1)
            scenes[scene] = {"GRE": fichier}

    for scene in scenes:
        for band in BANDS:
            candidats = list(
                INPUT_DIR.glob(f"*_{scene}_{band}_FISHEYE.TIF")
            )

            if candidats:
                scenes[scene][band] = candidats[0]

    return dict(sorted(scenes.items()))


def lire_tiff(path):
    with rasterio.open(path) as src:
        image = src.read(1).astype(np.float32)
        profile = src.profile.copy()
        nodata = src.nodata

    masque = np.isfinite(image)

    if nodata is not None:
        masque &= image != nodata

    return image, masque, profile


def normaliser(image, masque):
    valeurs = image[masque]

    if valeurs.size < 100:
        raise ValueError("Pas assez de pixels valides.")

    p2, p98 = np.percentile(valeurs, [2, 98])

    if not np.isfinite(p2) or not np.isfinite(p98) or p98 <= p2:
        raise ValueError("Contraste insuffisant.")

    image8 = np.zeros(image.shape, dtype=np.uint8)

    normalisee = np.clip(
        (image - p2) / (p98 - p2) * 255,
        0,
        255
    )

    image8[masque] = normalisee[masque].astype(np.uint8)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    image8 = clahe.apply(image8)

    image8[~masque] = 0

    return image8


def detecter_descripteurs(image8, masque, methode):
    if methode == "SIFT":
        detecteur = cv2.SIFT_create(
            nfeatures=MAX_FEATURES,
            contrastThreshold=0.015,
            edgeThreshold=15
        )

    elif methode == "ORB":
        detecteur = cv2.ORB_create(
            nfeatures=MAX_FEATURES,
            scaleFactor=1.2,
            nlevels=8,
            edgeThreshold=15,
            fastThreshold=10
        )

    else:
        raise ValueError("Methode inconnue.")

    points, descripteurs = detecteur.detectAndCompute(
        image8,
        masque.astype(np.uint8) * 255
    )

    return points, descripteurs


def apparier(des_ref, des_mov, methode):
    if des_ref is None or des_mov is None:
        return []

    if len(des_ref) < 2 or len(des_mov) < 2:
        return []

    if methode == "SIFT":
        matcher = cv2.BFMatcher(cv2.NORM_L2)
    else:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    paires = matcher.knnMatch(des_mov, des_ref, k=2)

    bonnes = []

    for paire in paires:
        if len(paire) < 2:
            continue

        m, n = paire

        if m.distance < RATIO_TEST * n.distance:
            bonnes.append(m)

    return bonnes


def calculer_couverture(points, largeur, hauteur):
    if len(points) == 0:
        return 0.0

    cellules = set()

    for x, y in points:
        colonne = min(2, max(0, int(3 * x / largeur)))
        ligne = min(2, max(0, int(3 * y / hauteur)))
        cellules.add((ligne, colonne))

    return len(cellules) / 9.0


def evaluer_matrice(M):
    if M is None or M.shape != (2, 3):
        return None

    A = M[:, :2]

    valeurs = np.linalg.svd(A, compute_uv=False)

    scale_min = float(np.min(valeurs))
    scale_max = float(np.max(valeurs))

    tx = float(M[0, 2])
    ty = float(M[1, 2])
    translation = float(np.hypot(tx, ty))

    determinant = float(np.linalg.det(A))

    return {
        "scale_min": scale_min,
        "scale_max": scale_max,
        "translation": translation,
        "determinant": determinant
    }


def estimer_modele(points_mov, points_ref, partial):
    methode = cv2.RANSAC

    if partial:
        M, inliers = cv2.estimateAffinePartial2D(
            points_mov,
            points_ref,
            method=methode,
            ransacReprojThreshold=RANSAC_THRESHOLD,
            maxIters=MAX_ITERATIONS,
            confidence=CONFIDENCE,
            refineIters=20
        )
    else:
        M, inliers = cv2.estimateAffine2D(
            points_mov,
            points_ref,
            method=methode,
            ransacReprojThreshold=RANSAC_THRESHOLD,
            maxIters=MAX_ITERATIONS,
            confidence=CONFIDENCE,
            refineIters=20
        )

    return M, inliers


def erreurs_projection(M, source, cible):
    projete = cv2.transform(
        source.reshape(-1, 1, 2),
        M
    ).reshape(-1, 2)

    erreurs = np.linalg.norm(projete - cible, axis=1)

    return erreurs


# ============================================================
# ESTIMATION ET VALIDATION
# ============================================================

def tester_candidat(points_mov, points_ref, methode, partial):
    nombre = len(points_mov)

    if nombre < MIN_MATCHES:
        return None

    indices = np.arange(nombre)
    np.random.default_rng(RANDOM_SEED).shuffle(indices)

    nombre_test = max(
        MIN_TEST_MATCHES,
        int(nombre * TEST_RATIO)
    )

    indices_test = indices[:nombre_test]
    indices_train = indices[nombre_test:]

    if len(indices_train) < MIN_TRAIN_MATCHES:
        return None

    train_mov = points_mov[indices_train]
    train_ref = points_ref[indices_train]

    test_mov = points_mov[indices_test]
    test_ref = points_ref[indices_test]

    M, inliers = estimer_modele(
        train_mov,
        train_ref,
        partial
    )

    if M is None or inliers is None:
        return None

    inliers = inliers.ravel().astype(bool)
    nombre_inliers = int(np.sum(inliers))

    ratio = nombre_inliers / len(indices_train)

    if nombre_inliers < MIN_INLIERS:
        return None

    erreurs_test = erreurs_projection(
        M,
        test_mov,
        test_ref
    )

    mediane_test = float(np.median(erreurs_test))
    p80_test = float(np.percentile(erreurs_test, 80))

    geometrie = evaluer_matrice(M)

    if geometrie is None:
        return None

    if not MIN_SCALE <= geometrie["scale_min"] <= MAX_SCALE:
        return None

    if not MIN_SCALE <= geometrie["scale_max"] <= MAX_SCALE:
        return None

    if geometrie["translation"] > MAX_TRANSLATION:
        return None

    # Score independant : erreurs mesurees sur les points de test.
    score = (
        mediane_test
        + 0.25 * p80_test
        + 2.0 * (1.0 - ratio)
    )

    return {
        "M": M,
        "methode": methode,
        "modele": "PARTIEL" if partial else "AFFINE",
        "inliers": nombre_inliers,
        "ratio": ratio,
        "mediane_test": mediane_test,
        "p80_test": p80_test,
        "score": score,
        "geometrie": geometrie
    }


def aligner_une_bande(ref, mov, masque_ref, masque_mov):
    ref8 = normaliser(ref, masque_ref)
    mov8 = normaliser(mov, masque_mov)

    candidats = []

    for methode in ["SIFT", "ORB"]:
        try:
            kp_ref, des_ref = detecter_descripteurs(
                ref8, masque_ref, methode
            )

            kp_mov, des_mov = detecter_descripteurs(
                mov8, masque_mov, methode
            )

            matches = apparier(
                des_ref, des_mov, methode
            )

            if len(matches) < MIN_MATCHES:
                continue

            points_mov = np.float32([
                kp_mov[m.queryIdx].pt for m in matches
            ])

            points_ref = np.float32([
                kp_ref[m.trainIdx].pt for m in matches
            ])

            for partial in [True, False]:
                resultat = tester_candidat(
                    points_mov,
                    points_ref,
                    methode,
                    partial
                )

                if resultat is not None:
                    resultat["matches"] = len(matches)

                    resultat["couverture"] = calculer_couverture(
                        points_mov,
                        mov.shape[1],
                        mov.shape[0]
                    )

                    candidats.append(resultat)

        except Exception as e:
            print(f"    {methode} : {e}")

    if not candidats:
        return None

    candidats.sort(key=lambda x: x["score"])

    meilleur = candidats[0]

    # Re-estimation finale avec toutes les correspondances.
    methode = meilleur["methode"]

    if methode == "SIFT":
        kp_ref, des_ref = detecter_descripteurs(
            ref8, masque_ref, "SIFT"
        )
        kp_mov, des_mov = detecter_descripteurs(
            mov8, masque_mov, "SIFT"
        )
    else:
        kp_ref, des_ref = detecter_descripteurs(
            ref8, masque_ref, "ORB"
        )
        kp_mov, des_mov = detecter_descripteurs(
            mov8, masque_mov, "ORB"
        )

    matches = apparier(des_ref, des_mov, methode)

    points_mov = np.float32([
        kp_mov[m.queryIdx].pt for m in matches
    ])

    points_ref = np.float32([
        kp_ref[m.trainIdx].pt for m in matches
    ])

    M, inliers = estimer_modele(
        points_mov,
        points_ref,
        meilleur["modele"] == "PARTIEL"
    )

    if M is None or inliers is None:
        return None

    inliers = inliers.ravel().astype(bool)

    if np.sum(inliers) < MIN_INLIERS:
        return None

    erreurs = erreurs_projection(
        M,
        points_mov[inliers],
        points_ref[inliers]
    )

    rmse = float(np.sqrt(np.mean(erreurs ** 2)))

    meilleur["M"] = M
    meilleur["matches_final"] = len(matches)
    meilleur["inliers_final"] = int(np.sum(inliers))
    meilleur["ratio_final"] = float(np.mean(inliers))
    meilleur["rmse_final"] = rmse

    meilleur["couverture"] = calculer_couverture(
        points_mov[inliers],
        mov.shape[1],
        mov.shape[0]
    )

    meilleur["erreurs_test_mediane"] = meilleur["mediane_test"]
    meilleur["erreurs_test_p80"] = meilleur["p80_test"]

    # Statut prudent : la validation independante doit etre bonne.
    accepte = (
        meilleur["mediane_test"] <= MAX_TEST_MEDIAN
        and meilleur["p80_test"] <= MAX_TEST_P80
        and meilleur["ratio_final"] >= MIN_INLIER_RATIO
        and meilleur["couverture"] >= 0.30
        and rmse <= 2.5
    )

    meilleur["statut"] = (
        "ACCEPTE_PROVISOIRE"
        if accepte
        else "A_VERIFIER"
    )

    return meilleur


# ============================================================
# SAUVEGARDE TIFF
# ============================================================

def sauvegarder_tiff(
    image,
    masque,
    profile,
    M,
    destination,
    largeur_ref,
    hauteur_ref
):
    # OpenCV applique ici la matrice source -> reference.
    resultat = cv2.warpAffine(
        image.astype(np.float32),
        M,
        (largeur_ref, hauteur_ref),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    masque_aligne = cv2.warpAffine(
        masque.astype(np.uint8),
        M,
        (largeur_ref, hauteur_ref),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    ).astype(bool)

    resultat[~masque_aligne] = np.nan

    nouveau_profile = profile.copy()
    nouveau_profile.update(
        driver="GTiff",
        height=hauteur_ref,
        width=largeur_ref,
        count=1,
        dtype="float32",
        nodata=np.nan,
        compress="deflate",
        predictor=3
    )

    with rasterio.open(destination, "w", **nouveau_profile) as dst:
        dst.write(resultat.astype(np.float32), 1)


# ============================================================
# TRAITEMENT PRINCIPAL
# ============================================================

def main():
    creer_dossiers()

    scenes = trouver_images()

    print("Scenes trouvees :", len(scenes))
    print()

    lignes = []
    erreurs = []

    for numero, (scene, fichiers) in enumerate(scenes.items(), 1):
        print("=" * 68)
        print(f"[{numero}/{len(scenes)}] SCENE {scene}")
        print("=" * 68)

        if REFERENCE not in fichiers:
            print("GRE absente : scene ignoree.")
            continue

        try:
            ref, masque_ref, profile_ref = lire_tiff(
                fichiers[REFERENCE]
            )

            hauteur_ref, largeur_ref = ref.shape

            # GRE est copiee sans transformation.
            sortie_gre = OUTPUT_DIR / "GRE" / f"{scene}_GRE.TIF"

            with rasterio.open(sortie_gre, "w", **profile_ref) as dst:
                dst.write(ref.astype(np.float32), 1)

        except Exception as e:
            erreurs.append({
                "scene": scene,
                "bande": "GRE",
                "erreur": str(e)
            })
            print("Erreur GRE :", e)
            continue

        for band in BANDS:
            print(f"\n  {band} ...")

            if band not in fichiers:
                print("    Image absente.")
                lignes.append({
                    "scene": scene,
                    "bande": band,
                    "statut": "IMAGE_ABSENTE"
                })
                continue

            try:
                mov, masque_mov, profile_mov = lire_tiff(
                    fichiers[band]
                )

                if mov.shape != ref.shape:
                    raise ValueError(
                        f"Dimensions incompatibles : "
                        f"{mov.shape} / {ref.shape}"
                    )

                resultat = aligner_une_bande(
                    ref,
                    mov,
                    masque_ref,
                    masque_mov
                )

                if resultat is None:
                    print("    Aucun modele fiable.")
                    lignes.append({
                        "scene": scene,
                        "bande": band,
                        "statut": "ECHEC_ESTIMATION"
                    })
                    continue

                M = resultat["M"]

                destination = (
                    OUTPUT_DIR
                    / band
                    / f"{scene}_{band}_ALIGNE.TIF"
                )

                sauvegarder_tiff(
                    mov,
                    masque_mov,
                    profile_ref,
                    M,
                    destination,
                    largeur_ref,
                    hauteur_ref
                )

                resultat_ligne = {
                    "scene": scene,
                    "bande": band,
                    "methode": resultat["methode"],
                    "modele": resultat["modele"],
                    "matches": resultat["matches_final"],
                    "inliers": resultat["inliers_final"],
                    "ratio_inliers": resultat["ratio_final"],
                    "rmse_inliers_px": resultat["rmse_final"],
                    "erreur_test_mediane_px": resultat["mediane_test"],
                    "erreur_test_p80_px": resultat["p80_test"],
                    "couverture_spatiale": resultat["couverture"],
                    "scale_min": resultat["geometrie"]["scale_min"],
                    "scale_max": resultat["geometrie"]["scale_max"],
                    "translation_px": resultat["geometrie"]["translation"],
                    "tx": float(M[0, 2]),
                    "ty": float(M[1, 2]),
                    "a11": float(M[0, 0]),
                    "a12": float(M[0, 1]),
                    "a21": float(M[1, 0]),
                    "a22": float(M[1, 1]),
                    "statut": resultat["statut"]
                }

                lignes.append(resultat_ligne)

                print(
                    f"    Methode : {resultat['methode']} "
                    f"/ {resultat['modele']}"
                )
                print(
                    f"    Matches : {resultat['matches_final']} "
                    f"| Inliers : {resultat['inliers_final']} "
                    f"| Ratio : {resultat['ratio_final']:.3f}"
                )
                print(
                    f"    RMSE : {resultat['rmse_final']:.3f} px "
                    f"| Test median : {resultat['mediane_test']:.3f} px "
                    f"| Test P80 : {resultat['p80_test']:.3f} px"
                )
                print(
                    f"    Couverture : {resultat['couverture'] * 100:.1f}%"
                )
                print(f"    Statut : {resultat['statut']}")

            except Exception as e:
                print("    ERREUR :", e)

                erreurs.append({
                    "scene": scene,
                    "bande": band,
                    "erreur": str(e)
                })

                lignes.append({
                    "scene": scene,
                    "bande": band,
                    "statut": "ERREUR",
                    "erreur": str(e)
                })

    # Rapport principal
    rapport = REPORT_DIR / "rapport_alignement_robuste_179.csv"

    if lignes:
        champs = sorted(set().union(*(ligne.keys() for ligne in lignes)))

        with open(rapport, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=champs,
                delimiter=";"
            )
            writer.writeheader()
            writer.writerows(lignes)

    # Rapport des erreurs techniques
    rapport_erreurs = REPORT_DIR / "erreurs_alignement.csv"

    with open(
        rapport_erreurs,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        champs = ["scene", "bande", "erreur"]
        writer = csv.DictWriter(
            f,
            fieldnames=champs,
            delimiter=";"
        )
        writer.writeheader()
        writer.writerows(erreurs)

    # Synthese
    statuts = defaultdict(int)

    for ligne in lignes:
        statuts[ligne.get("statut", "INCONNU")] += 1

    print("\n" + "=" * 72)
    print("SYNTHESE FINALE")
    print("=" * 72)
    print("Scenes :", len(scenes))
    print("Alignements traites :", len(lignes))
    print("Erreurs techniques :", len(erreurs))

    for statut, nombre in sorted(statuts.items()):
        print(f"{statut} : {nombre}")

    print("\nRapport :", rapport)
    print("Dossier de sortie :", OUTPUT_DIR)
    print("\nATTENTION : ACCEPTE_PROVISOIRE ne signifie pas validation")
    print("geometrique independante. Les resultats doivent etre controles.")


if __name__ == "__main__":
    main()


