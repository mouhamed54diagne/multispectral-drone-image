
from pathlib import Path
import re
import csv
import numpy as np
import rasterio
import matplotlib.pyplot as plt

ROOT = Path(r"C:\Users\diagn\Multispectral_Drone_Project_V2")

INPUT = ROOT / "07_INDICES" / "results" / "NDRE_V2"
OUTPUT = ROOT / "09_RESULTS" / "visualisations" / "DIAGNOSTIC_FINAL_NDRE"

METADATA = ROOT / "03_CALIBRATION" / "results" / "parametres_calibration_716_images.csv"

OUTPUT.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("DIAGNOSTIC FINAL NDRE ET ECHELLE RADIOMETRIQUE")
print("=" * 65)

# --------------------------------------------------
# 1. CONTROLE DES PARAMETRES D'IRRADIANCE
# --------------------------------------------------

print("\n1. ANALYSE DES ECHELLES RADIOMETRIQUES")

if METADATA.exists():
    with open(METADATA, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    report = []

    for band in ["GRE", "RED", "REG", "NIR"]:
        selected = [r for r in rows if r.get("band") == band]

        scales = []
        sensitivities = []

        for r in selected:
            try:
                scales.append(float(r["irradiance_unit_scale"]))
                values = [
                    float(x.strip())
                    for x in r["irradiance_sensitivities"].split(",")
                ]
                sensitivities.append(values)
            except (ValueError, KeyError, AttributeError):
                continue

        if scales:
            report.append({
                "band": band,
                "images": len(selected),
                "scale_min": min(scales),
                "scale_max": max(scales),
                "scale_unique": len(set(scales)),
                "sensitivity_1": np.mean([x[0] for x in sensitivities]),
                "sensitivity_2": np.mean([x[1] for x in sensitivities])
            })

    with open(OUTPUT / "01_echelles_radiometriques.csv",
              "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)

    for r in report:
        print(
            f"{r['band']} : "
            f"scale {r['scale_min']:.6f} à {r['scale_max']:.6f} | "
            f"sensibilités moyennes "
            f"{r['sensitivity_1']:.3f}, {r['sensitivity_2']:.3f}"
        )
else:
    print("ATTENTION : fichier de métadonnées introuvable.")

# --------------------------------------------------
# 2. ANALYSE ET VISUALISATION DU NDRE
# --------------------------------------------------

print("\n2. ANALYSE VISUELLE DU NDRE")

files = sorted(INPUT.glob("*.tif"))

if not files:
    raise FileNotFoundError(f"Aucun TIFF trouvé dans {INPUT}")

stats = []
all_values = []

for index, path in enumerate(files, 1):

    with rasterio.open(path) as src:
        data = src.read(1).astype(np.float32)

    valid = np.isfinite(data) & (data >= -1) & (data <= 1)
    values = data[valid]

    if values.size == 0:
        print(f"Image ignorée : {path.name}")
        continue

    p2, p98 = np.percentile(values, [2, 98])

    if p98 <= p2:
        p2 = float(values.min())
        p98 = float(values.max())

    stats.append({
        "filename": path.name,
        "pixels_valides": int(values.size),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "moyenne": float(values.mean()),
        "mediane": float(np.median(values)),
        "percentile_2": float(p2),
        "percentile_98": float(p98)
    })

    # Echantillonnage pour statistiques globales
    if values.size > 50000:
        sample = values[::max(1, values.size // 50000)]
    else:
        sample = values

    all_values.append(sample)

    # Deux visualisations côte à côte
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].imshow(data, cmap="RdYlGn", vmin=-1, vmax=1)
    axes[0].set_title("NDRE - Echelle fixe [-1, 1]")

    axes[1].imshow(data, cmap="RdYlGn", vmin=p2, vmax=p98)
    axes[1].set_title(
        f"NDRE - Contraste adaptatif\nP2={p2:.3f} | P98={p98:.3f}"
    )

    for ax in axes:
        ax.axis("off")

    fig.suptitle(path.name)
    plt.tight_layout()

    fig.savefig(
        OUTPUT / f"{path.stem}_COMPARAISON.png",
        dpi=130,
        bbox_inches="tight"
    )
    plt.close(fig)

    print(f"[{index}/{len(files)}] {path.name}")

# --------------------------------------------------
# 3. RAPPORT STATISTIQUE GLOBAL
# --------------------------------------------------

with open(OUTPUT / "02_statistiques_par_scene.csv",
          "w", newline="", encoding="utf-8-sig") as f:

    writer = csv.DictWriter(f, fieldnames=stats[0].keys())
    writer.writeheader()
    writer.writerows(stats)

global_values = np.concatenate(all_values)

print("\n3. STATISTIQUES GLOBALES NDRE")
print("-" * 45)

for label, value in [
    ("Minimum", np.min(global_values)),
    ("Maximum", np.max(global_values)),
    ("Moyenne", np.mean(global_values)),
    ("Mediane", np.median(global_values)),
    ("P02", np.percentile(global_values, 2)),
    ("P98", np.percentile(global_values, 98)),
    ("Ecart-type", np.std(global_values))
]:
    print(f"{label:15s}: {value:.5f}")

# Histogramme global
plt.figure(figsize=(9, 5))
plt.hist(global_values, bins=100)
plt.title("Distribution globale du NDRE")
plt.xlabel("NDRE")
plt.ylabel("Frequence")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(OUTPUT / "03_distribution_globale_NDRE.png", dpi=150)
plt.close()

print("\n" + "=" * 65)
print("DIAGNOSTIC TERMINE")
print(f"Images traitees : {len(stats)}")
print(f"Resultats : {OUTPUT}")
print("=" * 65)
