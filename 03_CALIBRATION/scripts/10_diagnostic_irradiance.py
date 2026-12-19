

import rasterio
import xml.etree.ElementTree as ET
import base64
import struct
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMAGE = ROOT / "01_DATA" / "ORIGINAL" / "IMG_191106_100048_0000_NIR.TIF"

with rasterio.open(IMAGE) as src:
    xmp = src.tags(ns="xml:XMP")["xml:XMP"]

root = ET.fromstring(xmp)

encoded = None

for element in root.iter():
    name = element.tag.split("}")[-1].split(":")[-1]

    if name == "IrradianceList":
        encoded = element.text
        break

    for key, value in element.attrib.items():
        if key.split("}")[-1].split(":")[-1] == "IrradianceList":
            encoded = value
            break

    if encoded:
        break

if not encoded:
    raise ValueError("IrradianceList introuvable dans le XML")

encoded = re.sub(r"\s+", "", encoded.strip())
data = base64.b64decode(encoded)

print("=" * 65)
print("ANALYSE BINAIRE IRRADIANCELIST")
print("=" * 65)

print("Longueur Base64 :", len(encoded))
print("Longueur binaire :", len(data), "octets")

print("\nPremiers 96 octets HEX :")
print(data[:96].hex(" "))

print("\nPremiers 16 entiers uint32 :")
for i in range(min(16, len(data) // 4)):
    print(i, struct.unpack_from("<I", data, i * 4)[0])

print("\nPremiers 16 float32 :")
for i in range(min(16, len(data) // 4)):
    print(i, struct.unpack_from("<f", data, i * 4)[0])

print("\n" + "=" * 65)

