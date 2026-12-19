
import csv
import re
import unicodedata
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_CSV = (
    ROOT / "06_ALIGNMENT" / "results"
    / "diagnostic_local_179_scenes.csv"
)

OUTPUT_DIR = ROOT / "06_ALIGNMENT" / "results"

THRESHOLDS = [1.0, 2.0, 3.0]

MIN_INLIERS = 5
MAX_ITERATIONS = 5000
CONFIDENCE = 0.99
REFINE_ITERATIONS = 10

# Positions des neuf zones diagnostiquées.
# Chaque zone mesure 320 x 320 pixels.
X_STARTS = [0, 480, 960]
Y_STARTS = [0, 320, 640]
ZONE_SIZE = 320

cv2.setRNGSeed(42)


# ============================================================
# OUTILS
# ============================================================

def normalize_name(name):
    name = str(name).strip().lower()

    name = unicodedata.normalize("NFKD", name)
    name = "".join(
        c for c in name
        if not unicodedata.combining(c)
    )

    return re.sub(r"[^a-z0-9]", "", name)


def find_column(fieldnames, aliases):
    normalized = {
        normalize_name(name): name
        for name in fieldnames
    }

    for alias in aliases:
        key = normalize_name(alias)

        if key in normalized:
            return normalized[key]

    return None


def get_number(row, column):
    if column is None:
        return None

    value = row.get(column, "")

    if value is None or str(value).strip() == "":
        return None

    return float(str(value).replace(",", "."))


def get_zone_center(row, x_column, y_column, zone_column):
    # Priorité aux coordonnées présentes dans le CSV.
    if x_column and y_column:
        x = get_number(row, x_column)
        y = get_number(row, y_column)

        if x is not None and y is not None:
            return x, y

    # Sinon, reconstruction à partir du nom de zone.
    zone = str(row.get(zone_column, "")).upper()

    match = re.search(r"([1-3])\s*([1-3])", zone)

    if not match:
        raise ValueError(
            f"Impossible de déterminer les coordonnées "
            f"de la zone : {zone}"
        )

    row_index = int(match.group(1)) - 1
    col_index = int(match.group(2)) - 1

    x = X_STARTS[col_index] + ZONE_SIZE / 2
    y = Y_STARTS[row_index] + ZONE_SIZE / 2

    return x, y


def calculate_rmse(errors):
    if len(errors) == 0:
        return float("nan")

    return float(np.sqrt(np.mean(np.square(errors))))


# ============================================================
# LECTURE DU CSV
# ============================================================

print("=" * 70)
print("VALIDATION AFFINE ROBUSTE AVEC RANSAC")
print("=" * 70)

if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"Fichier introuvable : {INPUT_CSV}"
    )

with open(INPUT_CSV, "r", encoding="utf-8-sig", newline="") as file:
    sample = file.read(4096)
    file.seek(0)

    try:
        dialect = csv.Sniffer().sniff(
            sample,
            delimiters=",;\t"
        )
    except csv.Error:
        dialect = csv.excel

    reader = csv.DictReader(file, dialect=dialect)

    if not reader.fieldnames:
        raise ValueError("Le CSV ne contient pas d'en-têtes.")

    fieldnames = reader.fieldnames

    print("\nCOLONNES DETECTEES :")
    for name in fieldnames:
        print(" -", name)

    scene_col = find_column(
        fieldnames,
        ["scene", "scene_id"]
    )

    band_col = find_column(
        fieldnames,
        ["bande", "band"]
    )

    zone_col = find_column(
        fieldnames,
        ["zone", "zone_id"]
    )

    dx_col = find_column(
        fieldnames,
        ["dx", "deplacement_x", "shift_x", "dx_px"]
    )

    dy_col = find_column(
        fieldnames,
        ["dy", "deplacement_y", "shift_y", "dy_px"]
    )

    response_col = find_column(
        fieldnames,
        ["response", "reponse", "correlation_response"]
    )

    x_col = find_column(
        fieldnames,
        [
            "x_center", "x_centre",
            "centre_x", "center_x",
            "x_center_px", "x_centre_px",
            "x", "x_px"
        ]
    )

    y_col = find_column(
        fieldnames,
        [
            "y_center", "y_centre",
            "centre_y", "center_y",
            "y_center_px", "y_centre_px",
            "y", "y_px"
        ]
    )

    required = {
        "scene": scene_col,
        "bande": band_col,
        "zone": zone_col,
        "dx": dx_col,
        "dy": dy_col,
        "response": response_col
    }

    missing = [
        name for name, column in required.items()
        if column is None
    ]

    if missing:
        raise ValueError(
            "Colonnes obligatoires introuvables : "
            + ", ".join(missing)
            + "\nVérifie les en-têtes affichés ci-dessus."
        )

    rows = list(reader)


# ============================================================
# PREPARATION DES MESURES
# ============================================================

groups = {}

for row in rows:
    scene = str(row[scene_col]).strip().zfill(4)
    band = str(row[band_col]).strip().upper()
    zone = str(row[zone_col]).strip()

    dx = get_number(row, dx_col)
    dy = get_number(row, dy_col)
    response = get_number(row, response_col)

    if dx is None or dy is None or response is None:
        continue

    x, y = get_zone_center(
        row,
        x_col,
        y_col,
        zone_col
    )

    key = (scene, band)

    groups.setdefault(key, []).append({
        "scene": scene,
        "band": band,
        "zone": zone,
        "x": x,
        "y": y,
        "dx": dx,
        "dy": dy,
        "distance": float(np.hypot(dx, dy)),
        "response": response
    })


print("\nMESURES CHARGEES")
print("-" * 70)
print("Nombre de lignes :", len(rows))
print("Nombre de groupes scene/bande :", len(groups))


# ============================================================
# AJUSTEMENT RANSAC
# ============================================================

summary_rows = []
detail_rows = []

for threshold in THRESHOLDS:

    print(f"\nSEUIL RANSAC : {threshold:.1f} PIXEL(S)")
    print("-" * 70)

    for (scene, band), measurements in sorted(groups.items()):

        if len(measurements) < MIN_INLIERS:
            continue

        source_points = np.array(
            [
                [m["x"], m["y"]]
                for m in measurements
            ],
            dtype=np.float32
        )

        target_points = np.array(
            [
                [m["x"] + m["dx"], m["y"] + m["dy"]]
                for m in measurements
            ],
            dtype=np.float32
        )

        source_cv = source_points.reshape(-1, 1, 2)
        target_cv = target_points.reshape(-1, 1, 2)

        matrix, inlier_mask = cv2.estimateAffine2D(
            source_cv,
            target_cv,
            method=cv2.RANSAC,
            ransacReprojThreshold=threshold,
            maxIters=MAX_ITERATIONS,
            confidence=CONFIDENCE,
            refineIters=REFINE_ITERATIONS
        )

        if matrix is None or inlier_mask is None:
            continue

        inliers = inlier_mask.ravel().astype(bool)

        predicted_points = cv2.transform(
            source_cv,
            matrix
        ).reshape(-1, 2)

        errors = np.linalg.norm(
            predicted_points - target_points,
            axis=1
        )

        inlier_errors = errors[inliers]

        inlier_count = int(np.sum(inliers))
        outlier_count = len(measurements) - inlier_count

        rmse_all = calculate_rmse(errors)
        rmse_inliers = calculate_rmse(inlier_errors)

        responses = [
            m["response"]
            for m in measurements
        ]

        summary_rows.append({
            "scene": scene,
            "bande": band,
            "seuil_px": threshold,
            "nombre_mesures": len(measurements),
            "inliers": inlier_count,
            "outliers": outlier_count,
            "pourcentage_inliers": (
                100.0 * inlier_count / len(measurements)
            ),
            "rmse_toutes_zones_px": rmse_all,
            "rmse_inliers_px": rmse_inliers,
            "response_moyenne": float(np.mean(responses)),
            "response_min": float(np.min(responses)),
            "a11": float(matrix[0, 0]),
            "a12": float(matrix[0, 1]),
            "tx": float(matrix[0, 2]),
            "a21": float(matrix[1, 0]),
            "a22": float(matrix[1, 1]),
            "ty": float(matrix[1, 2])
        })

        for index, measurement in enumerate(measurements):

            detail_rows.append({
                "scene": scene,
                "bande": band,
                "seuil_px": threshold,
                "zone": measurement["zone"],
                "x": measurement["x"],
                "y": measurement["y"],
                "dx_mesure": measurement["dx"],
                "dy_mesure": measurement["dy"],
                "distance_mesuree": measurement["distance"],
                "response": measurement["response"],
                "erreur_modele_px": float(errors[index]),
                "statut": (
                    "INLIER" if inliers[index]
                    else "OUTLIER"
                )
            })


# ============================================================
# EXPORT DES RESULTATS
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

summary_path = (
    OUTPUT_DIR / "analyse_ransac_179_scenes.csv"
)

detail_path = (
    OUTPUT_DIR / "details_ransac_179_scenes.csv"
)


def write_csv(path, data):
    if not data:
        print("Aucune donnée à écrire :", path.name)
        return

    with open(
        path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(data[0].keys())
        )

        writer.writeheader()
        writer.writerows(data)


write_csv(summary_path, summary_rows)
write_csv(detail_path, detail_rows)


# ============================================================
# BILAN
# ============================================================

print("\n" + "=" * 70)
print("BILAN RANSAC")
print("=" * 70)

for threshold in THRESHOLDS:

    selected = [
        row for row in summary_rows
        if row["seuil_px"] == threshold
    ]

    if not selected:
        continue

    total_models = len(selected)
    total_inliers = sum(
        row["inliers"] for row in selected
    )
    total_outliers = sum(
        row["outliers"] for row in selected
    )

    mean_rmse = float(np.mean([
        row["rmse_inliers_px"]
        for row in selected
        if np.isfinite(row["rmse_inliers_px"])
    ]))

    print(f"\nSeuil : {threshold:.1f} px")
    print("Modèles calculés :", total_models)
    print("Total inliers :", total_inliers)
    print("Total outliers :", total_outliers)
    print(f"RMSE moyen des inliers : {mean_rmse:.4f} px")


print("\nFICHIERS CREES")
print(summary_path)
print(detail_path)

print("\nAnalyse terminée. Aucune image n'a été modifiée.")
