
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import rasterio
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

NDVI_DIR = ROOT / "07_INDICES" / "NDVI"
NDRE_DIR = ROOT / "07_INDICES" / "NDRE"

NIR_DIR = ROOT / "06_ALIGNMENT" / "results" / "alignement_final" / "NIR"
RED_DIR = ROOT / "06_ALIGNMENT" / "results" / "alignement_final" / "RED"
REG_DIR = ROOT / "06_ALIGNMENT" / "results" / "alignement_final" / "REG"

OUTPUT_DIR = ROOT / "08_QUALITY_CONTROL" / "results" / "controle_indices"
MAP_DIR = OUTPUT_DIR / "cartes"
GRAPH_DIR = OUTPUT_DIR / "graphiques"

for folder in (OUTPUT_DIR, MAP_DIR, GRAPH_DIR):
    folder.mkdir(parents=True, exist_ok=True)

TOLERANCE = 1e-4
SEUIL_DENOMINATEUR = 1e-10
SEUIL_VALIDITE_FAIBLE = 95.0

SCENES_VISUALISATION = [
    "0000", "0057", "0067", "0125", "0126", "0178"
]


# ============================================================
# OUTILS
# ============================================================

def trouver_fichier(dossier, scene, bande):
    """Trouve le TIFF correspondant à une scène et une bande."""

    if not dossier.exists():
        return None

    candidats = list(dossier.glob("*.tif")) + list(dossier.glob("*.TIF"))

    correspondances = [
        f for f in candidats
        if re.search(
            rf"_{re.escape(scene)}_{re.escape(bande)}(?:_|\.|$)",
            f.name,
            re.IGNORECASE
        )
    ]

    if not correspondances:
        correspondances = [
            f for f in candidats
            if scene in f.stem and bande.lower() in f.stem.lower()
        ]

    if not correspondances:
        return None

    if len(correspondances) > 1:
        correspondances.sort(key=lambda f: (len(f.name), f.name))

    return correspondances[0]


def lire_tiff(path):
    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32)
        profil = {
            "width": src.width,
            "height": src.height,
            "transform": src.transform,
            "crs": src.crs,
            "nodata": src.nodata,
            "dtype": src.dtypes[0]
        }
    return data, profil


def meme_geometrie(profil_a, profil_b):
    transform_ok = np.allclose(
        tuple(profil_a["transform"]),
        tuple(profil_b["transform"]),
        atol=1e-9
    )

    return (
        profil_a["width"] == profil_b["width"]
        and profil_a["height"] == profil_b["height"]
        and transform_ok
        and profil_a["crs"] == profil_b["crs"]
    )


def statistiques(data):
    valeurs = data[np.isfinite(data)]

    if valeurs.size == 0:
        return {
            "pixels_valides": 0,
            "minimum": np.nan,
            "maximum": np.nan,
            "moyenne": np.nan,
            "mediane": np.nan,
            "p02": np.nan,
            "p98": np.nan
        }

    return {
        "pixels_valides": int(valeurs.size),
        "minimum": float(np.min(valeurs)),
        "maximum": float(np.max(valeurs)),
        "moyenne": float(np.mean(valeurs)),
        "mediane": float(np.median(valeurs)),
        "p02": float(np.percentile(valeurs, 2)),
        "p98": float(np.percentile(valeurs, 98))
    }


def ajouter_probleme(liste, message):
    if message not in liste:
        liste.append(message)


# ============================================================
# DÉTECTION DES SCÈNES
# ============================================================

print("=" * 70)
print("CONTRÔLE QUALITÉ DES INDICES NDVI ET NDRE")
print("=" * 70)

if not NDVI_DIR.exists() or not NDRE_DIR.exists():
    raise FileNotFoundError(
        "Dossier NDVI ou NDRE introuvable dans 07_INDICES."
    )

scenes_ndvi = {
    p.stem.replace("NDVI_", "")
    for p in NDVI_DIR.glob("*.TIF")
    if p.stem.upper().startswith("NDVI_")
}

scenes_ndre = {
    p.stem.replace("NDRE_", "")
    for p in NDRE_DIR.glob("*.TIF")
    if p.stem.upper().startswith("NDRE_")
}

scenes = sorted(
    scenes_ndvi.intersection(scenes_ndre),
    key=lambda x: int(x) if x.isdigit() else x
)

print(f"Scènes NDVI détectées : {len(scenes_ndvi)}")
print(f"Scènes NDRE détectées : {len(scenes_ndre)}")
print(f"Scènes communes       : {len(scenes)}")

if not scenes:
    raise RuntimeError("Aucune scène NDVI/NDRE commune détectée.")


# ============================================================
# CONTRÔLE SCÈNE PAR SCÈNE
# ============================================================

rapports = []
echantillons = {"NDVI": [], "NDRE": []}
cartes = {}

for numero, scene in enumerate(scenes, start=1):

    print(f"\n[{numero}/{len(scenes)}] Scène {scene}")

    problemes = []

    fichier_ndvi = NDVI_DIR / f"NDVI_{scene}.TIF"
    fichier_ndre = NDRE_DIR / f"NDRE_{scene}.TIF"

    fichier_nir = trouver_fichier(NIR_DIR, scene, "NIR")
    fichier_red = trouver_fichier(RED_DIR, scene, "RED")
    fichier_reg = trouver_fichier(REG_DIR, scene, "REG")

    fichiers_manquants = []

    for nom, fichier in [
        ("NIR", fichier_nir),
        ("RED", fichier_red),
        ("REG", fichier_reg)
    ]:
        if fichier is None:
            fichiers_manquants.append(nom)

    if fichiers_manquants:
        rapports.append({
            "scene": scene,
            "statut": "ERREUR",
            "problemes": "Bandes sources manquantes : "
                         + ", ".join(fichiers_manquants)
        })
        print("  ERREUR : bandes sources manquantes.")
        continue

    if not fichier_ndvi.exists() or not fichier_ndre.exists():
        rapports.append({
            "scene": scene,
            "statut": "ERREUR",
            "problemes": "Fichier NDVI ou NDRE manquant"
        })
        print("  ERREUR : indice manquant.")
        continue

    try:
        ndvi, profil_ndvi = lire_tiff(fichier_ndvi)
        ndre, profil_ndre = lire_tiff(fichier_ndre)

        nir, profil_nir = lire_tiff(fichier_nir)
        red, profil_red = lire_tiff(fichier_red)
        reg, profil_reg = lire_tiff(fichier_reg)

        # ----------------------------------------------------
        # 1. COHÉRENCE DES DIMENSIONS ET GÉOMÉTRIES
        # ----------------------------------------------------

        geometries = [
            ("NDVI/NIR", profil_ndvi, profil_nir),
            ("NDVI/RED", profil_ndvi, profil_red),
            ("NDRE/NIR", profil_ndre, profil_nir),
            ("NDRE/REG", profil_ndre, profil_reg),
            ("NIR/RED", profil_nir, profil_red),
            ("NIR/REG", profil_nir, profil_reg)
        ]

        for nom, a, b in geometries:
            if not meme_geometrie(a, b):
                ajouter_probleme(
                    problemes,
                    f"Géométrie incohérente : {nom}"
                )

        # ----------------------------------------------------
        # 2. MASQUES DE VALIDITÉ ATTENDUS
        # ----------------------------------------------------

        masque_ndvi_attendu = (
            np.isfinite(nir)
            & np.isfinite(red)
            & (nir >= 0)
            & (red >= 0)
            & np.isfinite(nir + red)
            & (np.abs(nir + red) > SEUIL_DENOMINATEUR)
        )

        masque_ndre_attendu = (
            np.isfinite(nir)
            & np.isfinite(reg)
            & (nir >= 0)
            & (reg >= 0)
            & np.isfinite(nir + reg)
            & (np.abs(nir + reg) > SEUIL_DENOMINATEUR)
        )

        # Pixels réellement présents dans les indices
        masque_ndvi_reel = np.isfinite(ndvi)
        masque_ndre_reel = np.isfinite(ndre)

        # ----------------------------------------------------
        # 3. COMPARAISON DES MASQUES
        # ----------------------------------------------------

        if masque_ndvi_reel.shape == masque_ndvi_attendu.shape:
            ecart_masque_ndvi = int(np.count_nonzero(
                masque_ndvi_reel != masque_ndvi_attendu
            ))
        else:
            ecart_masque_ndvi = -1

        if masque_ndre_reel.shape == masque_ndre_attendu.shape:
            ecart_masque_ndre = int(np.count_nonzero(
                masque_ndre_reel != masque_ndre_attendu
            ))
        else:
            ecart_masque_ndre = -1

        if ecart_masque_ndvi > 0:
            ajouter_probleme(
                problemes,
                "Masque NDVI différent des bandes sources"
            )

        if ecart_masque_ndre > 0:
            ajouter_probleme(
                problemes,
                "Masque NDRE différent des bandes sources"
            )

        # ----------------------------------------------------
        # 4. CONTRÔLE DES VALEURS ET DES STATISTIQUES
        # ----------------------------------------------------

        stats_ndvi = statistiques(ndvi)
        stats_ndre = statistiques(ndre)

        total_pixels_ndvi = ndvi.size
        total_pixels_ndre = ndre.size

        validite_ndvi = (
            100 * stats_ndvi["pixels_valides"] / total_pixels_ndvi
            if total_pixels_ndvi else 0
        )

        validite_ndre = (
            100 * stats_ndre["pixels_valides"] / total_pixels_ndre
            if total_pixels_ndre else 0
        )

        nan_ndvi = int(np.count_nonzero(np.isnan(ndvi)))
        nan_ndre = int(np.count_nonzero(np.isnan(ndre)))

        inf_ndvi = int(np.count_nonzero(np.isinf(ndvi)))
        inf_ndre = int(np.count_nonzero(np.isinf(ndre)))

        hors_ndvi = int(np.count_nonzero(
            np.isfinite(ndvi) & ((ndvi < -1) | (ndvi > 1))
        ))

        hors_ndre = int(np.count_nonzero(
            np.isfinite(ndre) & ((ndre < -1) | (ndre > 1))
        ))

        if hors_ndvi:
            ajouter_probleme(problemes, "NDVI hors intervalle [-1,1]")

        if hors_ndre:
            ajouter_probleme(problemes, "NDRE hors intervalle [-1,1]")

        if inf_ndvi or inf_ndre:
            ajouter_probleme(problemes, "Valeurs infinies détectées")

        if validite_ndvi < SEUIL_VALIDITE_FAIBLE:
            ajouter_probleme(problemes, "Validité NDVI inférieure à 95 %")

        if validite_ndre < SEUIL_VALIDITE_FAIBLE:
            ajouter_probleme(problemes, "Validité NDRE inférieure à 95 %")

        # ----------------------------------------------------
        # 5. VÉRIFICATION NUMÉRIQUE DES FORMULES
        # ----------------------------------------------------

        calcul_ndvi = np.full(nir.shape, np.nan, dtype=np.float32)
        calcul_ndre = np.full(nir.shape, np.nan, dtype=np.float32)

        if nir.shape == red.shape:
            calcul_ndvi[masque_ndvi_attendu] = (
                (nir[masque_ndvi_attendu] - red[masque_ndvi_attendu])
                / (nir[masque_ndvi_attendu] + red[masque_ndvi_attendu])
            )

        if nir.shape == reg.shape:
            calcul_ndre[masque_ndre_attendu] = (
                (nir[masque_ndre_attendu] - reg[masque_ndre_attendu])
                / (nir[masque_ndre_attendu] + reg[masque_ndre_attendu])
            )

        if ndvi.shape == calcul_ndvi.shape:
            commun_ndvi = np.isfinite(ndvi) & np.isfinite(calcul_ndvi)
            erreur_ndvi = (
                float(np.max(np.abs(ndvi[commun_ndvi] - calcul_ndvi[commun_ndvi])))
                if np.any(commun_ndvi) else np.nan
            )
        else:
            erreur_ndvi = np.nan

        if ndre.shape == calcul_ndre.shape:
            commun_ndre = np.isfinite(ndre) & np.isfinite(calcul_ndre)
            erreur_ndre = (
                float(np.max(np.abs(ndre[commun_ndre] - calcul_ndre[commun_ndre])))
                if np.any(commun_ndre) else np.nan
            )
        else:
            erreur_ndre = np.nan

        if np.isfinite(erreur_ndvi) and erreur_ndvi > TOLERANCE:
            ajouter_probleme(problemes, "Écart numérique dans le NDVI")

        if np.isfinite(erreur_ndre) and erreur_ndre > TOLERANCE:
            ajouter_probleme(problemes, "Écart numérique dans le NDRE")

        # ----------------------------------------------------
        # 6. ENREGISTREMENT DES STATISTIQUES
        # ----------------------------------------------------

        statut = "A_VERIFIER" if problemes else "CONFORME"

        rapport = {
            "scene": scene,
            "statut": statut,
            "problemes": " ; ".join(problemes),

            "largeur": profil_ndvi["width"],
            "hauteur": profil_ndvi["height"],

            "NDVI_min": stats_ndvi["minimum"],
            "NDVI_max": stats_ndvi["maximum"],
            "NDVI_moyenne": stats_ndvi["moyenne"],
            "NDVI_mediane": stats_ndvi["mediane"],
            "NDVI_p02": stats_ndvi["p02"],
            "NDVI_p98": stats_ndvi["p98"],
            "NDVI_validite_pct": validite_ndvi,
            "NDVI_nan": nan_ndvi,
            "NDVI_inf": inf_ndvi,
            "NDVI_hors_intervalle": hors_ndvi,
            "NDVI_ecart_masque": ecart_masque_ndvi,
            "NDVI_erreur_formule_max": erreur_ndvi,

            "NDRE_min": stats_ndre["minimum"],
            "NDRE_max": stats_ndre["maximum"],
            "NDRE_moyenne": stats_ndre["moyenne"],
            "NDRE_mediane": stats_ndre["mediane"],
            "NDRE_p02": stats_ndre["p02"],
            "NDRE_p98": stats_ndre["p98"],
            "NDRE_validite_pct": validite_ndre,
            "NDRE_nan": nan_ndre,
            "NDRE_inf": inf_ndre,
            "NDRE_hors_intervalle": hors_ndre,
            "NDRE_ecart_masque": ecart_masque_ndre,
            "NDRE_erreur_formule_max": erreur_ndre
        }

        rapports.append(rapport)

        # Échantillons pour les histogrammes globaux
        for nom, data in [("NDVI", ndvi), ("NDRE", ndre)]:
            valeurs = data[np.isfinite(data)]
            if valeurs.size:
                pas = max(1, valeurs.size // 10000)
                echantillons[nom].append(valeurs[::pas][:10000])

        # Cartes des scènes demandées
        if scene in SCENES_VISUALISATION:
            cartes[scene] = {
                "NDVI": ndvi.copy(),
                "NDRE": ndre.copy()
            }

        print(
            f"  NDVI : {validite_ndvi:.2f}% valide | "
            f"moyenne {stats_ndvi['moyenne']:.4f}"
        )
        print(
            f"  NDRE : {validite_ndre:.2f}% valide | "
            f"moyenne {stats_ndre['moyenne']:.4f}"
        )
        print(f"  Statut : {statut}")

    except Exception as erreur:
        rapports.append({
            "scene": scene,
            "statut": "ERREUR",
            "problemes": str(erreur)
        })
        print(f"  ERREUR : {erreur}")


# ============================================================
# 7. RAPPORT CSV
# ============================================================

df = pd.DataFrame(rapports)

rapport_csv = OUTPUT_DIR / "rapport_controle_qualite_179_scenes.csv"
df.to_csv(rapport_csv, index=False, encoding="utf-8-sig")

print("\nRapport détaillé enregistré :", rapport_csv)


# ============================================================
# 8. DÉTECTION DES SCÈNES STATISTIQUEMENT ATYPIQUES
# ============================================================

anomalies = []

for indice in ("NDVI", "NDRE"):
    colonne = f"{indice}_moyenne"

    if colonne not in df.columns:
        continue

    valeurs = pd.to_numeric(df[colonne], errors="coerce").dropna()

    if valeurs.empty:
        continue

    q1 = valeurs.quantile(0.25)
    q3 = valeurs.quantile(0.75)
    iqr = q3 - q1

    borne_basse = q1 - 1.5 * iqr
    borne_haute = q3 + 1.5 * iqr

    mediane = valeurs.median()
    mad = np.median(np.abs(valeurs - mediane))

    for _, ligne in df.iterrows():
        valeur = ligne.get(colonne, np.nan)

        if pd.isna(valeur):
            continue

        motifs = []

        if valeur < borne_basse or valeur > borne_haute:
            motifs.append("Moyenne hors des bornes IQR")

        if mad > 0:
            score_robuste = 0.6745 * abs(valeur - mediane) / mad
            if score_robuste > 3.5:
                motifs.append("Écart robuste supérieur à 3.5")

        if motifs:
            anomalies.append({
                "scene": ligne["scene"],
                "indice": indice,
                "moyenne": valeur,
                "motif": " ; ".join(motifs)
            })

df_anomalies = pd.DataFrame(anomalies)
anomalies_csv = OUTPUT_DIR / "scenes_statistiquement_atypiques.csv"
df_anomalies.to_csv(anomalies_csv, index=False, encoding="utf-8-sig")


# ============================================================
# 9. HISTOGRAMMES GLOBAUX
# ============================================================

for indice in ("NDVI", "NDRE"):

    if not echantillons[indice]:
        continue

    valeurs = np.concatenate(echantillons[indice])

    plt.figure(figsize=(10, 6))
    plt.hist(valeurs, bins=100, edgecolor="black", linewidth=0.25)
    plt.title(f"Distribution globale {indice} - {len(scenes)} scènes")
    plt.xlabel(indice)
    plt.ylabel("Nombre de pixels échantillonnés")
    plt.xlim(-1, 1)
    plt.grid(alpha=0.2)
    plt.tight_layout()

    chemin = GRAPH_DIR / f"histogramme_global_{indice}.png"
    plt.savefig(chemin, dpi=160)
    plt.close()

    print("Histogramme créé :", chemin)


# ============================================================
# 10. CARTES NDVI ET NDRE
# ============================================================

for scene, donnees in cartes.items():

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, indice, cmap in [
        (axes[0], "NDVI", "RdYlGn"),
        (axes[1], "NDRE", "RdYlGn")
    ]:
        image = ax.imshow(
            donnees[indice],
            cmap=cmap,
            vmin=-1,
            vmax=1
        )
        ax.set_title(f"{indice} - Scène {scene}")
        ax.set_axis_off()
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"Contrôle visuel des indices - Scène {scene}")
    plt.tight_layout()

    chemin = MAP_DIR / f"cartes_indices_{scene}.png"
    plt.savefig(chemin, dpi=160)
    plt.close()

    print("Carte créée :", chemin)


# ============================================================
# 11. SYNTHÈSE GLOBALE
# ============================================================

lignes = []

lignes.append("=" * 65)
lignes.append("SYNTHÈSE DU CONTRÔLE QUALITÉ NDVI / NDRE")
lignes.append("=" * 65)
lignes.append(f"Scènes détectées : {len(scenes)}")
lignes.append(f"Scènes analysées : {len(df)}")

if "statut" in df.columns:
    lignes.append(f"Scènes conformes : {(df['statut'] == 'CONFORME').sum()}")
    lignes.append(f"Scènes à vérifier : {(df['statut'] == 'A_VERIFIER').sum()}")
    lignes.append(f"Erreurs : {(df['statut'] == 'ERREUR').sum()}")

for indice in ("NDVI", "NDRE"):

    lignes.append("")
    lignes.append(f"--- {indice} ---")

    colonne_moy = f"{indice}_moyenne"
    colonne_validite = f"{indice}_validite_pct"
    colonne_hors = f"{indice}_hors_intervalle"

    if colonne_moy in df.columns:
        moyennes = pd.to_numeric(df[colonne_moy], errors="coerce")
        lignes.append(
            f"Moyenne des moyennes : {moyennes.mean():.4f}"
        )

    if colonne_validite in df.columns:
        validites = pd.to_numeric(df[colonne_validite], errors="coerce")
        lignes.append(
            f"Validité moyenne : {validites.mean():.2f}%"
        )

    if colonne_hors in df.columns:
        hors = pd.to_numeric(df[colonne_hors], errors="coerce")
        lignes.append(
            f"Pixels hors [-1,1] : {int(hors.fillna(0).sum())}"
        )

lignes.append("")
lignes.append(f"Scènes statistiquement atypiques : {len(df_anomalies)}")
lignes.append("")
lignes.append("ATTENTION : une anomalie statistique est un signal à examiner,")
lignes.append("pas nécessairement une erreur de traitement.")
lignes.append("La validation agronomique nécessite une interprétation terrain.")

synthese = OUTPUT_DIR / "synthese_controle_qualite.txt"
synthese.write_text("\n".join(lignes), encoding="utf-8")

print("\n" + "\n".join(lignes))


# ============================================================
# 12. FIN
# ============================================================

print("\n" + "=" * 70)
print("CONTRÔLE QUALITÉ TERMINÉ")
print("=" * 70)
print("Rapport détaillé :", rapport_csv)
print("Anomalies        :", anomalies_csv)
print("Synthèse         :", synthese)
print("Histogrammes     :", GRAPH_DIR)
print("Cartes           :", MAP_DIR)
print("=" * 70)
