
from pathlib import Path
import rasterio
import csv
import json
import xml.etree.ElementTree as ET
import warnings

from rasterio.errors import NotGeoreferencedWarning

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "01_DATA" / "ORIGINAL"
OUT = ROOT / "03_CALIBRATION" / "results"

OUT.mkdir(parents=True, exist_ok=True)

BANDS = ["GRE", "RED", "REG", "NIR"]

NS = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "Camera": "http://pix4d.com/camera/1.0/",
    "Platform": "http://pix4d.com/platform/1.0/",
}

def local_name(tag):
    return tag.split("}")[-1]

def extract_xmp(raw):
    """Extrait les attributs et les valeurs RDF du XMP."""
    result = {}

    if not raw:
        return result

    # Retirer les instructions xpacket autour du XML
    start = raw.find("<x:xmpmeta")
    end = raw.find("</x:xmpmeta>")

    if start == -1 or end == -1:
        return result

    xml_text = raw[start:end + len("</x:xmpmeta>")]

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return result

    # Attributs Camera et Platform
    for element in root.iter():
        for key, value in element.attrib.items():
            namespace = ""
            name = key

            if key.startswith("{"):
                namespace, name = key[1:].split("}", 1)

            if namespace in [NS["Camera"], NS["Platform"]]:
                result[name] = value.strip()

    # Valeurs contenues dans les éléments RDF Seq / li
    for element in root.iter():
        name = local_name(element.tag)

        if name in ["SensorModel", "BandName",
                    "CentralWavelength", "WavelengthFWHM",
                    "BlackCurrent", "VignettingPolynomial2D",
                    "VignettingPolynomial2DName", "InvalidPixel"]:

            values = []

            for child in element.iter():
                if local_name(child.tag) == "li" and child.text:
                    values.append(child.text.strip())

            if values:
                result[name] = values

    return result

def get_value(data, key):
    value = data.get(key, "")

    if isinstance(value, list):
        return ";".join(value)

    return value

def main():
    files = sorted([
        file for file in DATA.rglob("*")
        if file.is_file()
        and file.suffix.lower() in [".tif", ".tiff"]
    ])

    rows = []
    full_metadata = []
    errors = []

    print("\nEXTRACTION DES PARAMETRES XMP")
    print("-" * 45)
    print(f"Fichiers TIFF : {len(files)}")

    for index, file in enumerate(files, start=1):
        parts = file.stem.split("_")

        if len(parts) < 2:
            continue

        band = parts[-1].upper()
        sequence = parts[-2]

        if band not in BANDS or not sequence.isdigit():
            continue

        try:
            with rasterio.open(file) as src:
                xmp_tags = src.tags(ns="xml:XMP")
                raw_xmp = xmp_tags.get("xml:XMP", "")

                metadata = extract_xmp(raw_xmp)
                exif = src.tags(ns="EXIF")

                row = {
                    "scene": sequence,
                    "band": band,
                    "filename": file.name,
                    "width": src.width,
                    "height": src.height,
                    "dtype": src.dtypes[0],
                    "crs": str(src.crs),

                    "datetime": exif.get("EXIF_DateTimeOriginal", ""),
                    "exposure": exif.get("EXIF_ExposureTime", ""),
                    "iso": exif.get("EXIF_ISOSpeedRatings", ""),
                    "f_number": exif.get("EXIF_FNumber", ""),

                    "black_current": get_value(metadata, "BlackCurrent"),
                    "calibration_measurement": metadata.get("CalibrationMeasurement", ""),
                    "band_gain": metadata.get("BandGain", ""),
                    "sensor_temperature": metadata.get("SensorTemperature", ""),

                    "central_wavelength": get_value(metadata, "CentralWavelength"),
                    "wavelength_fwhm": get_value(metadata, "WavelengthFWHM"),

                    "fisheye_affine": metadata.get("FisheyeAffineMatrix", ""),
                    "fisheye_polynomial": metadata.get("FisheyePolynomial", ""),
                    "principal_point": metadata.get("PrincipalPoint", ""),
                    "sensor_model": get_value(metadata, "SensorModel"),

                    "vignetting_polynomial": get_value(metadata, "VignettingPolynomial2D"),
                    "vignetting_order": get_value(metadata, "VignettingPolynomial2DName"),
                    "invalid_pixels": get_value(metadata, "InvalidPixel"),

                    "irradiance_sensitivities": metadata.get("IrradianceSensitivitiesGolden", ""),
                    "irradiance_unit_scale": metadata.get("IrradianceUnitScale", ""),

                    "capture_uuid": metadata.get("CaptureUUID", ""),
                    "flight_uuid": metadata.get("FlightUUID", ""),

                    "gps_latitude": exif.get("EXIF_GPSLatitude", ""),
                    "gps_longitude": exif.get("EXIF_GPSLongitude", ""),
                    "gps_altitude": exif.get("EXIF_GPSAltitude", ""),
                }

                rows.append(row)

                full_metadata.append({
                    "scene": sequence,
                    "band": band,
                    "filename": file.name,
                    "xmp_parameters": metadata,
                    "exif_parameters": exif
                })

                if not metadata:
                    errors.append({
                        "filename": file.name,
                        "error": "XMP absent ou XML non lisible"
                    })

        except Exception as error:
            errors.append({
                "filename": file.name,
                "error": str(error)
            })

        if index % 100 == 0 or index == len(files):
            print(f"Progression : {index}/{len(files)}")

    if not rows:
        raise RuntimeError("Aucune image exploitable.")

    csv_path = OUT / "parametres_calibration_716_images.csv"
    json_path = OUT / "metadonnees_completes_716_images.json"
    error_path = OUT / "erreurs_extraction.json"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(full_metadata, f, indent=2, ensure_ascii=False)

    with open(error_path, "w", encoding="utf-8") as f:
        json.dump(errors, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 45)
    print("EXTRACTION TERMINEE")
    print("=" * 45)
    print(f"Images extraites : {len(rows)}")
    print(f"Erreurs : {len(errors)}")
    print("\nPARAMETRES TROUVES")

    fields = [
        "black_current",
        "calibration_measurement",
        "band_gain",
        "sensor_temperature",
        "central_wavelength",
        "wavelength_fwhm",
        "fisheye_affine",
        "fisheye_polynomial",
        "principal_point",
        "sensor_model",
        "vignetting_polynomial",
        "invalid_pixels",
        "irradiance_sensitivities",
        "irradiance_unit_scale",
        "capture_uuid",
        "flight_uuid"
    ]

    for field in fields:
        count = sum(1 for row in rows if row.get(field))
        print(f"{field} : {count}/{len(rows)}")

    print("\nFichiers créés :")
    print(csv_path)
    print(json_path)
    print("=" * 45)

if __name__ == "__main__":
    main()
