
import rasterio
import numpy as np
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "01_DATA" / "ORIGINAL"

CAMERA_NS = "http://pix4d.com/camera/1.0/"
RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"

def local_name(tag):
    return tag.split("}")[-1]

def read_xmp(path):
    with rasterio.open(path) as src:
        raw = src.tags(ns="xml:XMP")["xml:XMP"]

    start = raw.find("<x:xmpmeta")
    end = raw.find("</x:xmpmeta>") + len("</x:xmpmeta>")
    root = ET.fromstring(raw[start:end])

    attrs = {}
    values = {}

    for element in root.iter():
        for key, value in element.attrib.items():
            attrs[local_name(key)] = value

        name = local_name(element.tag)
        if name in ("VignettingPolynomial2D", "VignettingPolynomial2DName"):
            values[name] = [
                child.text.strip()
                for child in element.iter()
                if local_name(child.tag) == "li" and child.text
            ]

    return attrs, values

def numbers(text):
    return [float(v.strip()) for v in text.split(",") if v.strip()]

def main():
    files = sorted(DATA.rglob("*.tif"))

    selected = {}
    for path in files:
        name = path.stem.upper()
        for band in ("GRE", "RED", "REG", "NIR"):
            if band in name and band not in selected:
                selected[band] = path

    print("=" * 55)
    print("DIAGNOSTIC DU MODELE DE VIGNETTAGE")
    print("=" * 55)

    for band, path in selected.items():
        attrs, values = read_xmp(path)

        names = numbers(values["VignettingPolynomial2DName"][0])
        coeffs = numbers(values["VignettingPolynomial2D"][0])

        if len(names) != 2 * len(coeffs):
            raise ValueError(
                f"{band}: {len(names)} valeurs de puissances "
                f"pour {len(coeffs)} coefficients."
            )

        pairs = list(zip(names[0::2], names[1::2]))

        with rasterio.open(path) as src:
            height, width = src.height, src.width

        x = np.linspace(0, 1, width)
        y = np.linspace(0, 1, height)
        X, Y = np.meshgrid(x, y)

        V = np.zeros((height, width), dtype=np.float64)

        for coefficient, (n, m) in zip(coeffs, pairs):
            V += coefficient * (X ** int(n)) * (Y ** int(m))

        print(f"\nBANDE : {band}")
        print(f"Fichier : {path.name}")
        print(f"Nombre de coefficients : {len(coeffs)}")
        print(f"Nombre de couples : {len(pairs)}")
        print(f"Minimum vignettage : {V.min():.6f}")
        print(f"Maximum vignettage : {V.max():.6f}")
        print(f"Centre : {V[height//2, width//2]:.6f}")
        print(f"Coin haut gauche : {V[0, 0]:.6f}")
        print(f"Coin bas droit : {V[-1, -1]:.6f}")
        print(f"Valeurs positives : {np.mean(V > 0) * 100:.2f}%")

        if not np.all(np.isfinite(V)) or np.any(V <= 0):
            print("ATTENTION : carte invalide ou valeurs non positives.")
        else:
            print("Carte mathématiquement valide.")

    print("\nDiagnostic terminé.")

if __name__ == "__main__":
    main()
