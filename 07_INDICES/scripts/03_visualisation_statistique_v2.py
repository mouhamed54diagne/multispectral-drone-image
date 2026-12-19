
from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

REPORT = (
    ROOT / "07_INDICES" / "results" /
    "rapports" / "rapport_indices_v2.csv"
)

OUT_DIR = (
    ROOT / "09_RESULTS" / "visualisations" /
    "STATISTIQUES_INDICES_V2"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# LECTURE DU RAPPORT
# ============================================================

with open(REPORT, "r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

rows = [r for r in rows if r.get("statut") == "OK"]
rows.sort(key=lambda r: r["scene"])

scenes = [r["scene"] for r in rows]

ndvi = np.array(
    [float(r["NDVI_moyenne"]) for r in rows],
    dtype=np.float64
)

ndre = np.array(
    [float(r["NDRE_moyenne"]) for r in rows],
    dtype=np.float64
)

if len(rows) == 0:
    raise ValueError("Aucune scene valide dans le rapport.")

# ============================================================
# STATISTIQUES DESCRIPTIVES
# ============================================================

def statistics(values):
    return {
        "moyenne": np.mean(values),
        "mediane": np.median(values),
        "ecart_type": np.std(values),
        "minimum": np.min(values),
        "maximum": np.max(values)
    }

stats_ndvi = statistics(ndvi)
stats_ndre = statistics(ndre)

print("=" * 65)
print("STATISTIQUES DES INDICES V2")
print("=" * 65)

for name, stats in [
    ("NDVI", stats_ndvi),
    ("NDRE", stats_ndre)
]:
    print(f"\n{name}")
    for key, value in stats.items():
        print(f"  {key:12s}: {value:.5f}")

# ============================================================
# 1. DISTRIBUTION NDVI
# ============================================================

plt.figure(figsize=(10, 6))

plt.hist(
    ndvi,
    bins=25,
    edgecolor="black"
)

plt.axvline(
    stats_ndvi["moyenne"],
    linestyle="--",
    label=f"Moyenne : {stats_ndvi['moyenne']:.3f}"
)

plt.title("Distribution des valeurs moyennes NDVI - V2")
plt.xlabel("NDVI moyen par scène")
plt.ylabel("Nombre de scènes")
plt.legend()
plt.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(OUT_DIR / "01_distribution_NDVI_V2.png", dpi=300)
plt.close()

# ============================================================
# 2. DISTRIBUTION NDRE
# ============================================================

plt.figure(figsize=(10, 6))

plt.hist(
    ndre,
    bins=25,
    edgecolor="black"
)

plt.axvline(
    stats_ndre["moyenne"],
    linestyle="--",
    label=f"Moyenne : {stats_ndre['moyenne']:.3f}"
)

plt.title("Distribution des valeurs moyennes NDRE - V2")
plt.xlabel("NDRE moyen par scène")
plt.ylabel("Nombre de scènes")
plt.legend()
plt.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(OUT_DIR / "02_distribution_NDRE_V2.png", dpi=300)
plt.close()

# ============================================================
# 3. EVOLUTION NDVI / NDRE PAR SCENE
# ============================================================

positions = np.arange(len(scenes))

plt.figure(figsize=(14, 6))

plt.plot(
    positions,
    ndvi,
    label="NDVI moyen",
    marker=".",
    markersize=4
)

plt.plot(
    positions,
    ndre,
    label="NDRE moyen",
    marker=".",
    markersize=4
)

plt.title("Evolution des indices NDVI et NDRE - V2")
plt.xlabel("Scènes (ordre chronologique)")
plt.ylabel("Valeur moyenne de l'indice")
plt.xticks(
    positions[::10],
    [scenes[i] for i in positions[::10]],
    rotation=45
)
plt.legend()
plt.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(OUT_DIR / "03_evolution_NDVI_NDRE_V2.png", dpi=300)
plt.close()

# ============================================================
# 4. RELATION ENTRE NDVI ET NDRE
# ============================================================

correlation = np.corrcoef(ndvi, ndre)[0, 1]

plt.figure(figsize=(8, 7))

plt.scatter(
    ndvi,
    ndre,
    alpha=0.75
)

plt.title(
    f"Relation NDVI / NDRE - V2\n"
    f"Correlation : {correlation:.3f}"
)
plt.xlabel("NDVI moyen")
plt.ylabel("NDRE moyen")
plt.grid(alpha=0.25)

plt.tight_layout()
plt.savefig(OUT_DIR / "04_relation_NDVI_NDRE_V2.png", dpi=300)
plt.close()

# ============================================================
# 5. EXPORT DES STATISTIQUES
# ============================================================

stats_path = OUT_DIR / "statistiques_indices_v2.csv"

with open(stats_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f, delimiter=";")

    writer.writerow(["Indice", "Moyenne", "Mediane",
                     "Ecart_type", "Minimum", "Maximum"])

    for name, stats in [
        ("NDVI", stats_ndvi),
        ("NDRE", stats_ndre)
    ]:
        writer.writerow([
            name,
            stats["moyenne"],
            stats["mediane"],
            stats["ecart_type"],
            stats["minimum"],
            stats["maximum"]
        ])

# ============================================================
# BILAN
# ============================================================

print("\n" + "=" * 65)
print("BILAN FINAL")
print("=" * 65)
print("Scenes analysees :", len(rows))
print("Graphiques generes : 4")
print("Correlation NDVI/NDRE :", round(correlation, 5))
print("Dossier :", OUT_DIR)
print("Rapport :", stats_path)
print("=" * 65)
