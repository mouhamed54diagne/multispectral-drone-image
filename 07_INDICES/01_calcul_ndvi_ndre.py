
import os
import re
import csv
import numpy as np
import rasterio

# ============================================================
# PHASE 07 : CALCUL NDVI ET NDRE
# 179 SCENES MULTISPECTRALES
# ============================================================

ROOT = os.getcwd()

DOSSIER_ALIGNEMENT = os.path.join(
    ROOT, "06_ALIGNMENT", "results", "alignement_final"
)

DOSSIER_NDVI = os.path.join(ROOT, "07_INDICES", "NDVI")
DOSSIER_NDRE = os.path.join(ROOT, "07_INDICES", "NDRE")
DOSSIER_RAPPORT = os.path.join(ROOT, "07_INDICES", "results")

for dossier in [DOSSIER_NDVI, DOSSIER_NDRE, DOSSIER_RAPPORT]:
    os.makedirs(dossier, exist_ok=True)

BANDES = ["GRE", "NIR", "RED", "REG"]

EPSILON = 1e-10

# Format attendu : ..._0057_NIR_...
REGEX = re.compile(
    r"_(\d{4})_(GRE|NIR|RED|REG)(?:_|\.|$)",
    re.IGNORECASE
)


# ============================================================
# DECOUVERTE DES IMAGES ALIGNEES
# ============================================================

def decouvrir_images():

    images = {}

    for bande in BANDES:

        dossier = os.path.join(DOSSIER_ALIGNEMENT, bande)

        if not os.path.isdir(dossier):
            raise FileNotFoundError(
                f"Dossier introuvable : {dossier}"
            )

        for nom in os.listdir(dossier):

            if not nom.lower().endswith((".tif", ".tiff")):
                continue

            correspondance = REGEX.search(nom)

            if not correspondance:
                continue

            scene = correspondance.group(1)
            bande_nom = correspondance.group(2).upper()

            if bande_nom != bande:
                continue

            if scene not in images:
                images[scene] = {}

            if bande in images[scene]:
                raise ValueError(
                    f"Plusieurs images {bande} pour la scene {scene}"
                )

            images[scene][bande] = os.path.join(
                dossier, nom
            )

    return images


# ============================================================
# LECTURE DES BANDES
# ============================================================

def lire_bande(chemin):

    with rasterio.open(chemin) as src:

        image = src.read(1).astype(np.float32)

        profil = src.profile.copy()

        dimensions = (src.height, src.width)

        crs = src.crs
        transform = src.transform

    return image, profil, dimensions, crs, transform


# ============================================================
# CALCUL D'UN INDICE
# ============================================================

def calculer_indice(bande_nir, bande_comparaison):

    denominateur = bande_nir + bande_comparaison

    masque_valide = (
        np.isfinite(bande_nir)
        & np.isfinite(bande_comparaison)
        & (bande_nir >= 0)
        & (bande_comparaison >= 0)
        & np.isfinite(denominateur)
        & (np.abs(denominateur) > EPSILON)
    )

    indice = np.full(
        bande_nir.shape,
        np.nan,
        dtype=np.float32
    )

    indice[masque_valide] = (
        (bande_nir[masque_valide]
         - bande_comparaison[masque_valide])
        / denominateur[masque_valide]
    )

    return indice, masque_valide


# ============================================================
# ENREGISTREMENT TIFF FLOAT32
# ============================================================

def enregistrer_indice(chemin, indice, profil):

    profil_sortie = profil.copy()

    profil_sortie.update({
        "driver": "GTiff",
        "dtype": "float32",
        "count": 1,
        "nodata": np.nan,
        "compress": "deflate",
        "predictor": 3
    })

    with rasterio.open(
        chemin, "w", **profil_sortie
    ) as dst:

        dst.write(indice.astype(np.float32), 1)


# ============================================================
# TRAITEMENT D'UNE SCENE
# ============================================================

def traiter_scene(scene, chemins):

    print("\n" + "=" * 65)
    print(f"SCENE {scene}")
    print("=" * 65)

    # Lecture des bandes utiles
    nir, profil, dimensions, crs, transform = lire_bande(
        chemins["NIR"]
    )

    red, _, dim_red, crs_red, transform_red = lire_bande(
        chemins["RED"]
    )

    reg, _, dim_reg, crs_reg, transform_reg = lire_bande(
        chemins["REG"]
    )

    # Vérification géométrique
    if dimensions != dim_red or dimensions != dim_reg:
        raise ValueError("Dimensions différentes entre les bandes")

    if transform != transform_red or transform != transform_reg:
        raise ValueError("Transformations spatiales différentes")

    if crs != crs_red or crs != crs_reg:
        raise ValueError("CRS différents entre les bandes")

    # --------------------------------------------------------
    # NDVI = (NIR - RED) / (NIR + RED)
    # --------------------------------------------------------

    ndvi, masque_ndvi = calculer_indice(nir, red)

    # --------------------------------------------------------
    # NDRE = (NIR - REG) / (NIR + REG)
    # --------------------------------------------------------

    ndre, masque_ndre = calculer_indice(nir, reg)

    # --------------------------------------------------------
    # ENREGISTREMENT
    # --------------------------------------------------------

    chemin_ndvi = os.path.join(
        DOSSIER_NDVI,
        f"NDVI_{scene}.TIF"
    )

    chemin_ndre = os.path.join(
        DOSSIER_NDRE,
        f"NDRE_{scene}.TIF"
    )

    enregistrer_indice(chemin_ndvi, ndvi, profil)
    enregistrer_indice(chemin_ndre, ndre, profil)

    # --------------------------------------------------------
    # STATISTIQUES
    # --------------------------------------------------------

    pixels_total = nir.size

    valeurs_ndvi = ndvi[masque_ndvi]
    valeurs_ndre = ndre[masque_ndre]

    stats = {
        "scene": scene,
        "pixels_total": pixels_total,

        "pixels_valides_NDVI": len(valeurs_ndvi),
        "validite_NDVI_pct": (
            len(valeurs_ndvi) / pixels_total * 100
        ),

        "NDVI_min": float(np.min(valeurs_ndvi)),
        "NDVI_max": float(np.max(valeurs_ndvi)),
        "NDVI_moyenne": float(np.mean(valeurs_ndvi)),
        "NDVI_mediane": float(np.median(valeurs_ndvi)),

        "pixels_valides_NDRE": len(valeurs_ndre),
        "validite_NDRE_pct": (
            len(valeurs_ndre) / pixels_total * 100
        ),

        "NDRE_min": float(np.min(valeurs_ndre)),
        "NDRE_max": float(np.max(valeurs_ndre)),
        "NDRE_moyenne": float(np.mean(valeurs_ndre)),
        "NDRE_mediane": float(np.median(valeurs_ndre)),

        "NDVI_hors_intervalle": int(
            np.sum((valeurs_ndvi < -1) | (valeurs_ndvi > 1))
        ),

        "NDRE_hors_intervalle": int(
            np.sum((valeurs_ndre < -1) | (valeurs_ndre > 1))
        ),

        "statut": "OK"
    }

    print(f"Pixels : {pixels_total}")
    print(
        f"NDVI : min={stats['NDVI_min']:.4f} | "
        f"max={stats['NDVI_max']:.4f} | "
        f"moyenne={stats['NDVI_moyenne']:.4f}"
    )
    print(
        f"NDRE : min={stats['NDRE_min']:.4f} | "
        f"max={stats['NDRE_max']:.4f} | "
        f"moyenne={stats['NDRE_moyenne']:.4f}"
    )

    print(
        f"Validite NDVI : {stats['validite_NDVI_pct']:.2f}%"
    )
    print(
        f"Validite NDRE : {stats['validite_NDRE_pct']:.2f}%"
    )

    return stats


# ============================================================
# PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 65)
    print("PHASE 07 - CALCUL NDVI ET NDRE")
    print("=" * 65)

    images = decouvrir_images()

    scenes = sorted(images.keys())

    print(f"\nScenes detectees : {len(scenes)}")

    if len(scenes) != 179:
        print(
            "ATTENTION : le nombre de scenes detectees "
            "est different de 179."
        )

    resultats = []
    erreurs = []

    for scene in scenes:

        bandes_manquantes = [
            bande for bande in BANDES
            if bande not in images[scene]
        ]

        if bandes_manquantes:
            erreurs.append({
                "scene": scene,
                "erreur": (
                    "Bandes manquantes : "
                    + ", ".join(bandes_manquantes)
                )
            })
            print(
                f"\nSCENE {scene} : bandes manquantes "
                f"{bandes_manquantes}"
            )
            continue

        try:
            resultat = traiter_scene(scene, images[scene])
            resultats.append(resultat)

        except Exception as erreur:
            erreurs.append({
                "scene": scene,
                "erreur": str(erreur)
            })
            print(f"ERREUR SCENE {scene} : {erreur}")

    # --------------------------------------------------------
    # RAPPORT PRINCIPAL
    # --------------------------------------------------------

    if resultats:

        chemin_csv = os.path.join(
            DOSSIER_RAPPORT,
            "rapport_indices_179_scenes.csv"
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

        print(f"\nRapport principal : {chemin_csv}")

    # --------------------------------------------------------
    # RAPPORT DES ERREURS
    # --------------------------------------------------------

    if erreurs:

        chemin_erreurs = os.path.join(
            DOSSIER_RAPPORT,
            "erreurs_calcul_indices.csv"
        )

        with open(
            chemin_erreurs,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as fichier:

            writer = csv.DictWriter(
                fichier,
                fieldnames=["scene", "erreur"]
            )

            writer.writeheader()
            writer.writerows(erreurs)

        print(f"Rapport erreurs : {chemin_erreurs}")

    # --------------------------------------------------------
    # BILAN FINAL
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("BILAN FINAL PHASE 07")
    print("=" * 65)

    print(f"Scenes detectees : {len(scenes)}")
    print(f"Scenes traitees   : {len(resultats)}")
    print(f"Erreurs           : {len(erreurs)}")
    print(f"Images NDVI       : {len(resultats)}")
    print(f"Images NDRE       : {len(resultats)}")
    print(f"Total indices     : {2 * len(resultats)}")

    print("\nDossier NDVI :", DOSSIER_NDVI)
    print("Dossier NDRE :", DOSSIER_NDRE)
    print("Dossier rapports :", DOSSIER_RAPPORT)


if __name__ == "__main__":
    main()
