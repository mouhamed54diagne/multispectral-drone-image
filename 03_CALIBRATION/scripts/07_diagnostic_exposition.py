

import rasterio
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "01_DATA" / "ORIGINAL"

def local_name(tag):
    return tag.split("}")[-1]

def read_xmp(path):
    with rasterio.open(path) as src:
        raw = src.tags(ns="xml:XMP")["xml:XMP"]
        exif = src.tags(ns="EXIF")

    start = raw.find("<x:xmpmeta")
    end = raw.find("</x:xmpmeta>") + len("</x:xmpmeta>")
    root = ET.fromstring(raw[start:end])

    attrs = {}
    for element in root.iter():
        for key, value in element.attrib.items():
            attrs[local_name(key)] = value

    return attrs, exif

def main():
    files = sorted(DATA.rglob("*.TIF"))
    results = defaultdict(list)

    for i, path in enumerate(files, 1):
        attrs, exif = read_xmp(path)

        band = path.stem.split("_")[-1].upper()

        calibration = attrs.get("CalibrationMeasurement", "")
        exposure = exif.get("ExposureTime", "")
        iso = exif.get("ISOSpeedRatings", exif.get("PhotographicSensitivity", ""))
        aperture = exif.get("FNumber", "")

        results[band].append({
            "file": path.name,
            "calibration": calibration,
            "exposure": exposure,
            "iso": iso,
            "aperture": aperture
        })

        if i % 100 == 0 or i == len(files):
            print(f"Progression : {i}/{len(files)}")

    print("\n" + "=" * 55)
    print("DIAGNOSTIC CALIBRATION D'EXPOSITION")
    print("=" * 55)

    for band in sorted(results):
        entries = results[band]

        calibrations = sorted(set(e["calibration"] for e in entries))
        exposures = sorted(set(e["exposure"] for e in entries))
        isos = sorted(set(e["iso"] for e in entries))
        apertures = sorted(set(e["aperture"] for e in entries))

        print(f"\nBANDE : {band}")
        print(f"Images : {len(entries)}")
        print(f"Coefficients A,B,C différents : {len(calibrations)}")
        print(f"Expositions différentes : {len(exposures)}")
        print(f"ISO différents : {len(isos)}")
        print(f"Ouvertures différentes : {len(apertures)}")

        print("Calibration A,B,C :")
        for value in calibrations:
            print(" ", value)

        print("Exemples d'exposition :")
        for value in exposures[:10]:
            print(" ", value)

        print("ISO :", isos)
        print("Ouverture :", apertures)

    print("\nDiagnostic terminé.")

if __name__ == "__main__":
    main()
