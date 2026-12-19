
import csv
import cv2
import numpy as np
import rasterio

from pathlib import Path


# ============================================================
# DIAGNOSTIC LOCAL DES DECALAGES MULTISPECTRAUX
# PARROT SEQUOIA - SCENE 0000
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_DIR = ROOT / "05_FISHEYE" / "results" / "corrigees"
OUTPUT_DIR = ROOT / "06_ALIGNMENT" / "results"

SCENE = "0000"
REFERENCE = "GRE"
BANDS = ["NIR", "RED", "REG"]

WINDOW_SIZE = 320
OVERLAP = 0.50

# Ne pas modifier les images sources.


def load_band(band):

    filename = (
        f"IMG_191106_100048_{SCENE}_{band}_FISHEYE.TIF"
    )

    path = INPUT_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    with rasterio.open(path) as src:
        return src.read(1).astype(np.float32)


def prepare_gradient(image):

    valid = np.isfinite(image)

    if valid.mean() < 0.95:
        raise ValueError("Trop de pixels invalides.")

    values = image[valid]

    low, high = np.percentile(values, [2, 98])

    if high <= low:
        raise ValueError("Contraste insuffisant.")

    normalized = np.clip(
        (image - low) / (high - low),
        0,
        1
    ).astype(np.float32)

    normalized[~valid] = 0

    gx = cv2.Sobel(
        normalized, cv2.CV_32F, 1, 0, ksize=3
    )

    gy = cv2.Sobel(
        normalized, cv2.CV_32F, 0, 1, ksize=3
    )

    gradient = cv2.magnitude(gx, gy)

    return gradient.astype(np.float32)


def measure_zone(reference, moving, x, y, size):

    ref_crop = reference[y:y + size, x:x + size]
    mov_crop = moving[y:y + size, x:x + size]

    if ref_crop.shape != (size, size):
        raise ValueError("Zone de reference incomplete.")

    if mov_crop.shape != (size, size):
        raise ValueError("Zone mobile incomplete.")

    # Fenetre de Hann pour limiter les effets de bord.
    window = cv2.createHanningWindow(
        (size, size),
        cv2.CV_32F
    )

    shift, response = cv2.phaseCorrelate(
        ref_crop,
        mov_crop,
        window
    )

    dx = float(shift[0])
    dy = float(shift[1])

    distance = float(np.hypot(dx, dy))

    return dx, dy, distance, float(response)


def main():

    print("=" * 70)
    print("DIAGNOSTIC LOCAL DES DECALAGES MULTISPECTRAUX")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    images = {}

    for band in [REFERENCE] + BANDS:
        images[band] = load_band(band)

    reference_shape = images[REFERENCE].shape

    for band, image in images.items():
        if image.shape != reference_shape:
            raise ValueError(
                f"Dimensions incompatibles : {band}"
            )

    height, width = reference_shape

    if height < WINDOW_SIZE or width < WINDOW_SIZE:
        raise ValueError("Image trop petite.")

    gradients = {
        band: prepare_gradient(image)
        for band, image in images.items()
    }

    # Positions des neuf fenêtres.
    step = int(WINDOW_SIZE * (1 - OVERLAP))

    xs = [
        0,
        (width - WINDOW_SIZE) // 2,
        width - WINDOW_SIZE
    ]

    ys = [
        0,
        (height - WINDOW_SIZE) // 2,
        height - WINDOW_SIZE
    ]

    results = []

    print(f"\nScene : {SCENE}")
    print(f"Reference : {REFERENCE}")
    print(f"Taille des zones : {WINDOW_SIZE} x {WINDOW_SIZE}")
    print("\nMESURES PAR ZONE")
    print("-" * 70)

    for band in BANDS:

        print(f"\nBande : {band}")

        for row, y in enumerate(ys, start=1):

            for col, x in enumerate(xs, start=1):

                try:

                    dx, dy, distance, response = measure_zone(
                        gradients[REFERENCE],
                        gradients[band],
                        x,
                        y,
                        WINDOW_SIZE
                    )

                    status = "SUCCESS"

                except Exception as error:

                    dx = dy = distance = response = float("nan")
                    status = f"ERROR: {error}"

                results.append({
                    "scene": SCENE,
                    "reference": REFERENCE,
                    "band": band,
                    "zone": f"Z{row}{col}",
                    "x_depart": x,
                    "y_depart": y,
                    "shift_x": dx,
                    "shift_y": dy,
                    "distance_pixels": distance,
                    "response": response,
                    "status": status
                })

                print(
                    f"Z{row}{col} | "
                    f"X={dx:8.3f} px | "
                    f"Y={dy:8.3f} px | "
                    f"Distance={distance:8.3f} px | "
                    f"Response={response:.4f}"
                )

    report = (
        OUTPUT_DIR
        / f"diagnostic_local_scene_{SCENE}.csv"
    )

    with open(
        report,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 70)
    print("DIAGNOSTIC LOCAL TERMINE")
    print(f"Rapport : {report}")
    print("Aucune image source modifiee.")
    print("=" * 70)


if __name__ == "__main__":
    main()
