

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

INPUT_CSV = ROOT / "06_ALIGNMENT" / "results" / "diagnostic_local_scene_0000.csv"
OUTPUT_CSV = ROOT / "06_ALIGNMENT" / "results" / "analyse_affine_scene_0000.csv"

ZONES_SIZE = 320
BANDS = ["NIR", "RED", "REG"]

print("=" * 70)
print("ANALYSE DES TRANSFORMATIONS AFFINES MULTISPECTRALES")
print("=" * 70)

# Lecture robuste du CSV
with open(INPUT_CSV, "r", newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)

    rows = []
    for original_row in reader:
        row = {
            str(key).strip().lstrip("\ufeff"): value
            for key, value in original_row.items()
            if key is not None
        }
        rows.append(row)

required = [
    "band", "zone", "x_depart", "y_depart",
    "shift_x", "shift_y", "status"
]

if not rows:
    raise ValueError("Le fichier CSV est vide.")

missing = [col for col in required if col not in rows[0]]

if missing:
    raise ValueError(f"Colonnes manquantes dans le CSV : {missing}")

results = []

for band in BANDS:

    band_rows = [
        r for r in rows
        if r["band"].strip() == band
        and r["status"].strip().upper() == "SUCCESS"
    ]

    if len(band_rows) < 6:
        print(f"\n{band} : mesures insuffisantes ({len(band_rows)}).")
        continue

    x = np.array([
        float(r["x_depart"]) + ZONES_SIZE / 2
        for r in band_rows
    ])

    y = np.array([
        float(r["y_depart"]) + ZONES_SIZE / 2
        for r in band_rows
    ])

    dx = np.array([float(r["shift_x"]) for r in band_rows])
    dy = np.array([float(r["shift_y"]) for r in band_rows])

    # Ajustement affine des déplacements
    A = np.column_stack([np.ones(len(x)), x, y])

    coef_x, _, _, _ = np.linalg.lstsq(A, dx, rcond=None)
    coef_y, _, _, _ = np.linalg.lstsq(A, dy, rcond=None)

    pred_x = A @ coef_x
    pred_y = A @ coef_y

    residual_x = dx - pred_x
    residual_y = dy - pred_y

    residual_distance = np.sqrt(residual_x**2 + residual_y**2)

    rmse = np.sqrt(np.mean(residual_distance**2))
    mean_error = np.mean(residual_distance)
    max_error = np.max(residual_distance)

    print(f"\nBANDE : {band}")
    print("-" * 60)

    print("Modèle affine des déplacements :")
    print(
        f"X = {coef_x[0]:.6f}"
        f" + ({coef_x[1]:.8f} * x)"
        f" + ({coef_x[2]:.8f} * y)"
    )
    print(
        f"Y = {coef_y[0]:.6f}"
        f" + ({coef_y[1]:.8f} * x)"
        f" + ({coef_y[2]:.8f} * y)"
    )

    print(f"\nNombre de zones : {len(band_rows)}")
    print(f"RMSE             : {rmse:.4f} px")
    print(f"Erreur moyenne   : {mean_error:.4f} px")
    print(f"Erreur maximale  : {max_error:.4f} px")

    print("\nRésidus par zone :")

    for i, row in enumerate(band_rows):

        scene = row.get("scene", "0000")

        print(
            f"{row['zone']} | "
            f"X={residual_x[i]:+.3f} px | "
            f"Y={residual_y[i]:+.3f} px | "
            f"Erreur={residual_distance[i]:.3f} px"
        )

        results.append({
            "scene": scene,
            "band": band,
            "zone": row["zone"],
            "measured_x": dx[i],
            "measured_y": dy[i],
            "predicted_x": pred_x[i],
            "predicted_y": pred_y[i],
            "residual_x": residual_x[i],
            "residual_y": residual_y[i],
            "residual_distance": residual_distance[i],
            "rmse_band": rmse,
            "max_error_band": max_error
        })

if not results:
    raise ValueError("Aucun résultat calculé.")

# Sauvegarde du rapport
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\n" + "=" * 70)
print("ANALYSE TERMINEE")
print(f"Nombre de mesures sauvegardées : {len(results)}")
print(f"Rapport : {OUTPUT_CSV}")
print("Aucune image source modifiée.")
print("=" * 70)
