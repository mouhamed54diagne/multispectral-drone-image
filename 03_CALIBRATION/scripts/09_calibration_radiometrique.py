
import rasterio
import numpy as np
import xml.etree.ElementTree as ET
from pathlib import Path
import csv
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "01_DATA" / "ORIGINAL"
OUTPUT_DIR = ROOT / "03_CALIBRATION" / "results" / "radiance"
REPORT = ROOT / "03_CALIBRATION" / "results" / "rapport_calibration.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def local_name(tag):
    return tag.split("}")[-1]

def parse_float(value):
    return float(str(value).strip().strip("()"))

def read_metadata(path):
    with rasterio.open(path) as src:
        xmp = src.tags(ns="xml:XMP")["xml:XMP"]
        exif = src.tags(ns="EXIF")

    start = xmp.find("<x:xmpmeta")
    end = xmp.find("</x:xmpmeta>") + len("</x:xmpmeta>")

    if start < 0 or end < len("</x:xmpmeta>"):
        raise ValueError("Bloc XMP introuvable")

    root = ET.fromstring(xmp[start:end])

    attrs = {}
    elements = {}

    for element in root.iter():
        for key, value in element.attrib.items():
            attrs[local_name(key)] = value

        name = local_name(element.tag)
        if name in ("SensorModel", "InvalidPixel"):
            elements[name] = [
                child.text.strip()
                for child in element.iter()
                if local_name(child.tag) == "li" and child.text
            ]

    sensor_values = elements.get("SensorModel", [])
    if len(sensor_values) != 1:
        raise ValueError("SensorModel absent ou ambigu")

    coefficients = [
        float(v.strip())
        for v in sensor_values[0].split(",")
    ]

    if len(coefficients) != 3:
        raise ValueError("SensorModel ne contient pas 3 coefficients")

    A, B, C = coefficients

    exposure = parse_float(exif["EXIF_ExposureTime"])
    iso = parse_float(exif["EXIF_ISOSpeedRatings"])
    f_number = parse_float(exif["EXIF_FNumber"])

    invalid = []
    for value in elements.get("InvalidPixel", []):
        coords = [int(v.strip()) for v in value.split(",")]
        if len(coords) % 2 != 0:
            raise ValueError("Coordonnées InvalidPixel incorrectes")
        invalid.extend(zip(coords[0::2], coords[1::2]))

    if exposure <= 0 or iso <= 0 or f_number <= 0:
        raise ValueError("Paramètres EXIF invalides")

    if A <= 0 or (A * exposure * iso + C) <= 0:
        raise ValueError("Coefficients de calibration invalides")

    return A, B, C, exposure, iso, f_number, invalid

def calibrate_image(path):
    A, B, C, exposure, iso, f_number, invalid = read_metadata(path)

    with rasterio.open(path) as src:
        dn = src.read(1).astype(np.float32)
        profile = src.profile.copy()

    denominator = A * exposure * iso + C

    # Calibration radiométrique au capteur
    radiance = (f_number ** 2) * (dn - B) / denominator

    # Les pixels dont DN <= B ne donnent pas une radiance positive.
    invalid_mask = dn <= B
    radiance[invalid_mask] = np.nan

    # Exclusion des pixels invalides indiqués dans le XMP.
    height, width = radiance.shape

    for x, y in invalid:
        if 0 <= x < width and 0 <= y < height:
            radiance[y, x] = np.nan

    profile.update(
        dtype="float32",
        count=1,
        nodata=np.nan,
        compress="deflate",
        predictor=3
    )

    output_path = OUTPUT_DIR / path.name

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(radiance.astype(np.float32), 1)

    valid = np.isfinite(radiance)

    return {
        "fichier": path.name,
        "A": A,
        "B": B,
        "C": C,
        "exposition_s": exposure,
        "ISO": iso,
        "ouverture": f_number,
        "denominateur": denominator,
        "pixels_valides_pct": float(valid.mean() * 100),
        "radiance_min": float(radiance[valid].min()) if valid.any() else "",
        "radiance_max": float(radiance[valid].max()) if valid.any() else "",
        "radiance_moyenne": float(radiance[valid].mean()) if valid.any() else "",
        "sortie": str(output_path)
    }

def main():
    files = sorted(
        p for p in INPUT_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
    )

    if len(files) != 716:
        raise RuntimeError(
            f"716 TIFF attendus, {len(files)} trouvés. Arrêt."
        )

    print("=" * 55)
    print("CALIBRATION RADIOMETRIQUE PARROT SEQUOIA")
    print("=" * 55)

    results = []
    errors = []

    for i, path in enumerate(files, 1):
        try:
            results.append(calibrate_image(path))
        except Exception as error:
            errors.append((path.name, str(error)))

        if i % 50 == 0 or i == len(files):
            print(
                f"Progression : {i}/{len(files)} "
                f"| réussies : {len(results)} "
                f"| erreurs : {len(errors)}"
            )

    if results:
        with open(REPORT, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)

    print("\n" + "=" * 55)
    print("BILAN DE LA CALIBRATION")
    print("=" * 55)
    print("Images traitées :", len(results))
    print("Erreurs :", len(errors))
    print("Dossier résultats :", OUTPUT_DIR)
    print("Rapport :", REPORT)

    if errors:
        print("\nPREMIERES ERREURS :")
        for name, error in errors[:15]:
            print(name, ":", error)

    if len(results) == 716 and not errors:
        print("\nCALIBRATION TERMINEE SANS ERREUR.")
    else:
        print("\nATTENTION : calibration incomplète.")

if __name__ == "__main__":
    main()
