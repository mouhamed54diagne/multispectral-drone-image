
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio

# ============================================================
# DIAGNOSTIC COMPLET NIR / REG / NDRE - ALIGNEMENT V2
# ============================================================

ROOT = Path(r"C:\Users\diagn\Multispectral_Drone_Project_V2")

DOSSIER_NIR = ROOT / "06_ALIGNMENT/results/alignement_ameliore_v2/NIR"
DOSSIER_REG = ROOT / "06_ALIGNMENT/results/alignement_ameliore_v2/REG"

SORTIE = ROOT / "07_INDICES/results/diagnostic_complet_ndre"
SORTIE.mkdir(parents=True, exist_ok=True)

RAPPORT = SORTIE / "rapport_detaille_nir_reg_ndre.csv"
RAPPORT_GLOBAL = SORTIE / "bilan_global_ndre.txt"

MAX_ECHANTILLONS = 20000
rng = np.random.default_rng(42)

resultats = []
echantillons_ndre = []

print("=" * 75)
print("DIAGNOSTIC COMPLET NIR / REG / NDRE - V2")
print("=" * 75)

fichiers_nir = sorted(DOSSIER_NIR.glob("*_NIR_ALIGNE.TIF"))

print(f"\nScenes NIR trouvees : {len(fichiers_nir)}")

for i, fichier_nir in enumerate(fichiers_nir, 1):

    scene = fichier_nir.name.split("_")[0]
    fichier_reg = DOSSIER_REG / f"{scene}_REG_ALIGNE.TIF"

    if not fichier_reg.exists():
        print(f"[ERREUR] Scene {scene} : REG introuvable")
        continue

    try:
        with rasterio.open(fichier_nir) as src_nir, \
             rasterio.open(fichier_reg) as src_reg:

            nir_ma = src_nir.read(1, masked=True)
            reg_ma = src_reg.read(1, masked=True)

            nir = np.asarray(nir_ma.data, dtype=np.float64)
            reg = np.asarray(reg_ma.data, dtype=np.float64)

            masque_nir = np.ma.getmaskarray(nir_ma)
            masque_reg = np.ma.getmaskarray(reg_ma)

            if nir.shape != reg.shape:
                print(f"[ERREUR] Scene {scene} : dimensions differentes")
                continue

            if src_nir.transform != src_reg.transform:
                print(f"[ATTENTION] Scene {scene} : transforms differents")

            if src_nir.crs != src_reg.crs:
                print(f"[ATTENTION] Scene {scene} : CRS differents")

            valide = (
                ~masque_nir &
                ~masque_reg &
                np.isfinite(nir) &
                np.isfinite(reg)
            )

            denominateur = nir + reg
            valide &= np.isfinite(denominateur) & (np.abs(denominateur) > 1e-10)

            nombre_total = nir.size
            nombre_valide = int(np.count_nonzero(valide))

            if nombre_valide == 0:
                print(f"[ERREUR] Scene {scene} : aucun pixel valide")
                continue

            n = nir[valide]
            r = reg[valide]

            ndre = (n - r) / (n + r)

            def stats(valeurs, prefixe):
                return {
                    f"{prefixe}_min": float(np.min(valeurs)),
                    f"{prefixe}_p05": float(np.percentile(valeurs, 5)),
                    f"{prefixe}_p25": float(np.percentile(valeurs, 25)),
                    f"{prefixe}_mediane": float(np.median(valeurs)),
                    f"{prefixe}_moyenne": float(np.mean(valeurs)),
                    f"{prefixe}_p75": float(np.percentile(valeurs, 75)),
                    f"{prefixe}_p95": float(np.percentile(valeurs, 95)),
                    f"{prefixe}_max": float(np.max(valeurs)),
                    f"{prefixe}_ecart_type": float(np.std(valeurs))
                }

            ligne = {
                "scene": scene,
                "pixels_total": nombre_total,
                "pixels_valides": nombre_valide,
                "pourcentage_valide": 100 * nombre_valide / nombre_total,
                "pixels_ndre_negatif": int(np.sum(ndre < 0)),
                "pixels_ndre_proche_zero": int(np.sum(np.abs(ndre) < 0.05)),
                "pixels_ndre_005_010": int(np.sum((ndre >= 0.05) & (ndre < 0.10))),
                "pixels_ndre_010_020": int(np.sum((ndre >= 0.10) & (ndre < 0.20))),
                "pixels_ndre_superieur_020": int(np.sum(ndre >= 0.20)),
                "ratio_median_nir_reg": float(np.median(n / np.where(r == 0, np.nan, r))),
                "correlation_nir_reg": float(np.corrcoef(n, r)[0, 1])
                    if np.std(n) > 0 and np.std(r) > 0 else np.nan
            }

            ligne.update(stats(n, "NIR"))
            ligne.update(stats(r, "REG"))
            ligne.update(stats(ndre, "NDRE"))

            resultats.append(ligne)

            # Echantillonnage pour le bilan global
            taille = min(MAX_ECHANTILLONS, len(ndre))
            indices = rng.choice(len(ndre), size=taille, replace=False)
            echantillons_ndre.append(ndre[indices])

            print(
                f"[{i}/{len(fichiers_nir)}] Scene {scene} | "
                f"NIR={np.mean(n):.4f} | "
                f"REG={np.mean(r):.4f} | "
                f"NDRE={np.mean(ndre):.4f}"
            )

    except Exception as e:
        print(f"[ERREUR] Scene {scene} : {e}")

# ============================================================
# EXPORT DU RAPPORT PAR SCENE
# ============================================================

df = pd.DataFrame(resultats)
df.to_csv(RAPPORT, sep=";", index=False, encoding="utf-8-sig")

# ============================================================
# BILAN GLOBAL
# ============================================================

if len(df) == 0:
    print("\nAucune scene analysee.")
    raise SystemExit(1)

ndre_global = np.concatenate(echantillons_ndre)

lignes = [
    "==========================================================",
    "BILAN GLOBAL - DIAGNOSTIC NIR / REG / NDRE",
    "==========================================================",
    f"Scenes analysees : {len(df)}",
    "",
    "MOYENNES DES STATISTIQUES PAR SCENE",
    f"NIR moyen : {df['NIR_moyenne'].mean():.6f}",
    f"REG moyen : {df['REG_moyenne'].mean():.6f}",
    f"NDRE moyen : {df['NDRE_moyenne'].mean():.6f}",
    f"NDRE mediane moyenne : {df['NDRE_mediane'].mean():.6f}",
    f"Ratio median NIR/REG moyen : {df['ratio_median_nir_reg'].mean():.6f}",
    f"Correlation NIR/REG moyenne : {df['correlation_nir_reg'].mean():.6f}",
    "",
    "DISTRIBUTION NDRE - ECHANTILLONS DE PIXELS",
    f"Nombre de pixels echantillonnes : {len(ndre_global)}",
    f"Minimum : {np.min(ndre_global):.6f}",
    f"Percentile 5 : {np.percentile(ndre_global, 5):.6f}",
    f"Percentile 25 : {np.percentile(ndre_global, 25):.6f}",
    f"Mediane : {np.median(ndre_global):.6f}",
    f"Moyenne : {np.mean(ndre_global):.6f}",
    f"Percentile 75 : {np.percentile(ndre_global, 75):.6f}",
    f"Percentile 95 : {np.percentile(ndre_global, 95):.6f}",
    f"Maximum : {np.max(ndre_global):.6f}",
    "",
    "PROPORTIONS NDRE - ECHANTILLONS DE PIXELS",
    f"NDRE negatif : {100*np.mean(ndre_global < 0):.2f} %",
    f"NDRE entre -0.05 et 0.05 : {100*np.mean(np.abs(ndre_global) < 0.05):.2f} %",
    f"NDRE entre 0.05 et 0.10 : {100*np.mean((ndre_global >= 0.05) & (ndre_global < 0.10)):.2f} %",
    f"NDRE entre 0.10 et 0.20 : {100*np.mean((ndre_global >= 0.10) & (ndre_global < 0.20)):.2f} %",
    f"NDRE superieur a 0.20 : {100*np.mean(ndre_global >= 0.20):.2f} %",
    "",
    "FICHIERS",
    str(RAPPORT),
    str(RAPPORT_GLOBAL)
]

with open(RAPPORT_GLOBAL, "w", encoding="utf-8") as f:
    f.write("\n".join(lignes))

print("\n" + "\n".join(lignes))
print("\nDIAGNOSTIC TERMINE.")
