from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import rasterio
from PIL import Image

# ============================================================
# CONFIGURATION
# ============================================================
ROOT = Path(r"C:\Users\diagn\Multispectral_Drone_Project_V2")

PATHS = {
    "original": ROOT / "01_DATA" / "ORIGINAL",
    "working": ROOT / "01_DATA" / "WORKING",
    "processed": ROOT / "01_DATA" / "PROCESSED",
    "radiance": ROOT / "03_CALIBRATION" / "results" / "radiance",
    "vignette": ROOT / "04_VIGNETTING" / "results" / "corrigees",
    "fisheye": ROOT / "05_FISHEYE" / "results" / "corrigees",
    "alignment": ROOT / "06_ALIGNMENT" / "results" / "alignement_ameliore_v2",
    "ndvi": ROOT / "07_INDICES" / "results" / "NDVI_V2",
    "ndre": ROOT / "07_INDICES" / "results" / "NDRE_V2",
    "alignment_report": ROOT / "06_ALIGNMENT" / "results" / "alignement_ameliore_v2" / "rapports" / "rapport_alignement_robuste_179.csv",
    "index_stats": ROOT / "09_RESULTS" / "visualisations" / "STATISTIQUES_INDICES_V2" / "statistiques_indices_v2.csv",
    "calibration_report": ROOT / "03_CALIBRATION" / "results" / "rapport_calibration.csv",
    "vignette_report": ROOT / "04_VIGNETTING" / "results" / "rapport_vignettage.csv",
    "fisheye_report": ROOT / "05_FISHEYE" / "results" / "rapport_fisheye.csv",
}

BANDS = ["GRE", "RED", "REG", "NIR"]
SCENES = [f"{i:04d}" for i in range(179)]

st.set_page_config(
    page_title="Multispectral Drone Project",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# STYLE
# ============================================================
st.markdown("""
<style>
    .main {background-color: #0b1120;}
    [data-testid="stSidebar"] {background-color: #111b2e;}
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    .hero {
        padding: 1.35rem 1.5rem; border-radius: 16px;
        background: linear-gradient(120deg, #132b46, #173b42);
        border: 1px solid #29475c; margin-bottom: 1rem;
    }
    .hero h1 {margin: 0; color: #f4f8fb; font-size: 2rem;}
    .hero p {margin: .35rem 0 0 0; color: #c4d4df;}
    .small-note {color: #9fb2c2; font-size: .86rem;}
    div[data-testid="stMetric"] {
        background: #111d30; border: 1px solid #263b52;
        padding: 12px 14px; border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


def hero(title, subtitle):
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def existing_files(folder, suffixes=(".tif", ".tiff")):
    if not folder.exists():
        return []
    return [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in suffixes]


def count_tiffs(folder):
    return len(existing_files(folder))


def read_raster(path):
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    arr[~np.isfinite(arr)] = np.nan
    return arr


def percentile_stretch(arr, low=2, high=98):
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return np.zeros(arr.shape, dtype=np.float32)
    lo, hi = np.percentile(valid, [low, high])
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0, 1)


def find_scene_file(folder, scene, suffixes=(".tif", ".tiff")):
    """Find an index raster for one scene using tolerant filename matching."""
    if not folder.exists():
        return None
    candidates = existing_files(folder, suffixes)
    patterns = [
        re.compile(rf"(?<!\d){scene}(?!\d)", re.IGNORECASE),
        re.compile(rf"scene[_-]?{scene}", re.IGNORECASE),
    ]
    matches = [p for p in candidates if any(x.search(p.stem) for x in patterns)]
    if not matches:
        return None
    # Prefer a filename whose stem ends with the scene number.
    matches.sort(key=lambda p: (0 if p.stem.endswith(scene) else 1, len(p.name)))
    return matches[0]


def find_rgb(scene):
    roots = [PATHS["original"], PATHS["working"], PATHS["processed"]]
    for folder in roots:
        if not folder.exists():
            continue
        matches = []
        for p in folder.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                stem = p.stem.upper()
                if stem.endswith(f"_{scene}_RGB") or stem.endswith(f"{scene}_RGB"):
                    matches.append(p)
        if matches:
            return sorted(matches, key=lambda x: len(str(x)))[0]
    return None


def find_band_file(folder, scene, band):
    """Locate one intermediate band file; return None if the match is ambiguous."""
    if not folder.exists():
        return None
    files = existing_files(folder)
    scene_re = re.compile(rf"(?<!\d){scene}(?!\d)")
    band_re = re.compile(rf"(^|[^A-Z]){band}([^A-Z]|$)", re.IGNORECASE)
    matches = []
    for p in files:
        stem = p.stem.upper()
        if scene_re.search(stem) and band_re.search(stem):
            matches.append(p)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        # Prefer exact scene/band names, but don't silently choose among equal candidates.
        matches.sort(key=lambda p: (len(p.name), p.name))
        best = matches[0]
        if len(matches) == 1 or len(best.name) < len(matches[1].name):
            return best
    return None


def safe_index(a, b):
    denom = a + b
    out = np.full(a.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(a) & np.isfinite(b) & np.isfinite(denom) & (np.abs(denom) > 1e-8)
    out[valid] = (a[valid] - b[valid]) / denom[valid]
    return np.clip(out, -1, 1)


def show_index(arr, title, cmap="RdYlGn", fixed=False):
    fig, ax = plt.subplots(figsize=(6, 4.4))
    if fixed:
        im = ax.imshow(arr, cmap=cmap, vmin=-1, vmax=1)
    else:
        display = percentile_stretch(arr)  # display only
        im = ax.imshow(display, cmap=cmap, vmin=0, vmax=1)
    ax.set_title(title)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def show_hist(arr, title):
    vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        st.info("No valid values available to display.")
        return
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.hist(vals, bins=60)
    ax.set_title(title)
    ax.set_xlabel("Valeur de l'indice")
    ax.set_ylabel("Nombre de pixels")
    ax.grid(alpha=.2)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def load_csv(path, sep=None):
    if not path.exists():
        return None
    try:
        if sep:
            return pd.read_csv(path, sep=sep)
        # Try common delimiters.
        try:
            df = pd.read_csv(path)
            if len(df.columns) > 1:
                return df
        except Exception:
            pass
        return pd.read_csv(path, sep=";")
    except Exception:
        return None


# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("🛰️ Multispectral Project")
st.sidebar.caption("Drone image processing & vegetation indices")
page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Scene Explorer",
        "Impact of Corrections",
        "Vegetation Analysis",
        "Band Alignment",
        "Processing Pipeline",
        "Data Explorer",
    ],
)
st.sidebar.divider()
st.sidebar.caption("Diagne Mouha · 2026")
st.sidebar.caption(f"Project folder: {ROOT}")


# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================
if page == "Project Overview":
    hero("Multispectral Drone Image Processing", "Vegetation analysis using NDVI and NDRE")
    st.markdown("### Project at a glance")
    cols = st.columns(5)
    metrics = [
        ("Scenes", "179"),
        ("Multispectral TIFF", "716"),
        ("RGB images", "178"),
        ("Band alignments", "537"),
        ("Vegetation indices", "2"),
    ]
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, value)

    st.markdown("### Processing workflow")
    steps = [
        ("01", "Radiometric calibration", "Convert raw digital numbers into calibrated image values."),
        ("02", "Vignetting correction", "Compensate for peripheral brightness fall-off."),
        ("03", "Fisheye correction", "Correct lens distortion."),
        ("04", "Multispectral alignment", "Bring spectral bands into spatial correspondence."),
        ("05", "NDVI & NDRE", "Calculate vegetation indices from aligned bands."),
    ]
    for number, name, description in steps:
        with st.container(border=True):
            c1, c2 = st.columns([1, 8])
            c1.markdown(f"## {number}")
            c2.markdown(f"**{name}**  \n{description}")

    st.markdown("### Output availability")
    availability = pd.DataFrame([
        {"Output": "Radiometric calibration", "Files": count_tiffs(PATHS["radiance"])},
        {"Output": "Vignetting correction", "Files": count_tiffs(PATHS["vignette"])},
        {"Output": "Fisheye correction", "Files": count_tiffs(PATHS["fisheye"])},
        {"Output": "NDVI V2", "Files": count_tiffs(PATHS["ndvi"])},
        {"Output": "NDRE V2", "Files": count_tiffs(PATHS["ndre"])},
    ])
    st.dataframe(availability, hide_index=True, use_container_width=True)
    st.info('Project figures are taken from the processing reports. The 18 alignments marked \"TO_VERIFY\" still require inspection.')
    st.caption("Scientific note: physical radiance units have not been independently validated, and no ground-truth data are available to automatically classify land-cover types.")


# ============================================================
# PAGE 2 — SCENE EXPLORER
# ============================================================
elif page == "Scene Explorer":
    hero("Scene Explorer", "Explore one scene using its RGB image and final vegetation indices.")
    scene = st.selectbox("Select a scene", SCENES, index=0)
    rgb_path = find_rgb(scene)
    ndvi_path = find_scene_file(PATHS["ndvi"], scene)
    ndre_path = find_scene_file(PATHS["ndre"], scene)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**RGB image**")
        if rgb_path:
            st.image(Image.open(rgb_path), use_container_width=True)
            st.caption(rgb_path.name)
        else:
            st.warning("RGB image not found for this scene.")
    with c2:
        st.markdown("**NDVI V2**")
        if ndvi_path:
            ndvi = read_raster(ndvi_path)
            show_index(ndvi, f"NDVI — Scene {scene}", fixed=True)
            st.caption(ndvi_path.name)
        else:
            st.warning("NDVI raster not found.")
    with c3:
        st.markdown("**NDRE V2**")
        if ndre_path:
            ndre = read_raster(ndre_path)
            show_index(ndre, f"NDRE — Scene {scene}", fixed=False)
            st.caption("Adaptive contrast for display only; source values remain unchanged.")
        else:
            st.warning("NDRE raster not found.")

    if ndvi_path and ndre_path:
        ndvi = read_raster(ndvi_path)
        ndre = read_raster(ndre_path)
        st.markdown("### Scene statistics")
        valid_ndvi = ndvi[np.isfinite(ndvi)]
        valid_ndre = ndre[np.isfinite(ndre)]
        a, b, c, d = st.columns(4)
        a.metric("NDVI mean", f"{np.mean(valid_ndvi):.4f}" if valid_ndvi.size else "N/A")
        b.metric("NDVI median", f"{np.median(valid_ndvi):.4f}" if valid_ndvi.size else "N/A")
        c.metric("NDRE mean", f"{np.mean(valid_ndre):.4f}" if valid_ndre.size else "N/A")
        d.metric("NDRE median", f"{np.median(valid_ndre):.4f}" if valid_ndre.size else "N/A")


# ============================================================
# PAGE 3 — IMPACT OF CORRECTIONS
# ============================================================
elif page == "Impact of Corrections":
    hero("Impact of Image Corrections", "Show how preprocessing changes the spectral data and the resulting vegetation indices.")
    st.warning(
        "Before/after indices are calculated only when the corresponding intermediate bands can be identified unambiguously. "
        "A valid comparison must use the same scene, the same bands, and a common spatial area."
    )
    scene = st.selectbox("Scene to analyze", SCENES, index=0, key="impact_scene")

    stage_options = {
        "Raw original images": [PATHS["original"], PATHS["working"], PATHS["processed"]],
        "After radiometric calibration": [PATHS["radiance"]],
        "After vignetting correction": [PATHS["vignette"]],
        "After fisheye correction": [PATHS["fisheye"]],
        "After band alignment V2": [PATHS["alignment"]],
    }
    stage = st.selectbox("Processing stage", list(stage_options.keys()), index=4)
    roots = stage_options[stage]

    st.markdown("### Intermediate band availability")
    band_paths = {}
    cols = st.columns(4)
    for col, band in zip(cols, BANDS):
        found = []
        for root in roots:
            p = find_band_file(root, scene, band)
            if p:
                found.append(p)
        band_paths[band] = found[0] if len(found) == 1 else None
        with col:
            if band_paths[band]:
                st.success(f"{band}: found")
                st.caption(band_paths[band].name)
            elif len(found) > 1:
                st.warning(f"{band}: multiple matches")
            else:
                st.error(f"{band}: not found")

    if band_paths["NIR"] and band_paths["RED"] and band_paths["REG"]:
        try:
            nir = read_raster(band_paths["NIR"])
            red = read_raster(band_paths["RED"])
            reg = read_raster(band_paths["REG"])
            if nir.shape == red.shape == reg.shape:
                ndvi_stage = safe_index(nir, red)
                ndre_stage = safe_index(nir, reg)
                st.markdown(f"### Indices calculated at stage: {stage}")
                c1, c2 = st.columns(2)
                with c1:
                    show_index(ndvi_stage, f"NDVI — {scene}", fixed=True)
                    vals = ndvi_stage[np.isfinite(ndvi_stage)]
                    st.metric("NDVI mean", f"{np.mean(vals):.4f}" if vals.size else "N/A")
                with c2:
                    show_index(ndre_stage, f"NDRE — {scene}", fixed=False)
                    vals = ndre_stage[np.isfinite(ndre_stage)]
                    st.metric("NDRE mean", f"{np.mean(vals):.4f}" if vals.size else "N/A")
                st.caption("NDRE: percentile stretching is applied for visualization only. Calculations use the raster values.")
            else:
                st.error(f"Different dimensions: NIR {nir.shape}, RED {red.shape}, REG {reg.shape}. Comparison was not performed.")
        except Exception as exc:
            st.error(f"Could not calculate the indices for this stage: {exc}")
    else:
        st.info("The NIR, RED, and REG files could not all be identified reliably in this folder. No comparison has been fabricated.")
        st.markdown("**Why?** NDVI requires NIR + RED, while NDRE requires NIR + RED EDGE. To isolate the effect of a correction, both indices must be recalculated from the bands at that processing stage.")
        st.markdown("**Folders currently being searched:**")
        for root in roots:
            st.code(str(root))


# ============================================================
# PAGE 4 — VEGETATION ANALYSIS
# ============================================================
elif page == "Vegetation Analysis":
    hero("Vegetation Analysis", "Statistical exploration of NDVI and NDRE outputs.")
    stats = load_csv(PATHS["index_stats"])
    if stats is not None:
        st.markdown("### Existing project statistics")
        st.dataframe(stats, use_container_width=True, hide_index=True)
    else:
        st.info("The global statistics file was not found. Statistics will be calculated for the selected scene.")

    scene = st.selectbox("Scene", SCENES, index=0, key="vegetation_scene")
    ndvi_path = find_scene_file(PATHS["ndvi"], scene)
    ndre_path = find_scene_file(PATHS["ndre"], scene)
    if ndvi_path and ndre_path:
        ndvi, ndre = read_raster(ndvi_path), read_raster(ndre_path)
        a, b = st.columns(2)
        with a:
            show_hist(ndvi, f"NDVI distribution — {scene}")
        with b:
            show_hist(ndre, f"NDRE distribution — {scene}")
        for label, arr in [("NDVI", ndvi), ("NDRE", ndre)]:
            vals = arr[np.isfinite(arr)]
            if vals.size:
                st.markdown(f"**{label} statistics**")
                st.dataframe(pd.DataFrame([{
                    "Mean": np.mean(vals), "Median": np.median(vals),
                    "Std": np.std(vals), "Min": np.min(vals), "Max": np.max(vals),
                }]), use_container_width=True, hide_index=True)
    else:
        st.warning("The NDVI and/or NDRE files for this scene could not be found.")
    st.caption("The indices describe spectral responses. Without field measurements, thresholds should not be presented as a validated classification of vegetation types.")


# ============================================================
# PAGE 5 — ALIGNMENT
# ============================================================
elif page == "Band Alignment":
    hero("Multispectral Band Alignment", "Quality assessment of the robust V2 alignment.")
    report = load_csv(PATHS["alignment_report"], sep=";")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Scenes", "179")
    c2.metric("Alignments", "537")
    c3.metric("Accepted provisionally", "519")
    c4.metric("To verify", "18")
    c5, c6 = st.columns(2)
    c5.metric("Mean inlier ratio", "91.38%")
    c6.metric("Mean RMSE", "0.672 px")
    if report is not None:
        report = report.replace({"A_VERIFIER": "TO_VERIFY", "ACCEPTE_PROVISOIRE": "PROVISIONALLY_ACCEPTED"})
        st.markdown("### Alignment report")
        st.dataframe(report, use_container_width=True, hide_index=True)
        st.download_button(
            "Download alignment report",
            data=PATHS["alignment_report"].read_bytes(),
            file_name="rapport_alignement_robuste_179.csv",
            mime="text/csv",
        )
    else:
        st.warning("Alignment report not found. The displayed metrics come from the latest processing summary.")
    st.info("519 alignments are provisionally accepted; 18 are marked TO_VERIFY. Do not present all 537 as fully validated.")


# ============================================================
# PAGE 6 — PIPELINE
# ============================================================
elif page == "Processing Pipeline":
    hero("Processing Pipeline", "From original multispectral captures to vegetation index maps.")
    pipeline = [
        ("1", "Original multispectral images", "Four spectral bands per scene: Green, Red, Red Edge and NIR."),
        ("2", "Radiometric calibration", "Calibration of raw digital numbers using camera calibration metadata."),
        ("3", "Vignetting correction", "Compensation of spatial brightness fall-off."),
        ("4", "Fisheye correction", "Geometric correction of lens distortion."),
        ("5", "Band alignment V2", "Feature matching and robust geometric alignment between spectral bands."),
        ("6", "NDVI and NDRE calculation", "Calculation from aligned NIR/Red and NIR/Red Edge bands."),
        ("7", "Visualization and evaluation", "Scene maps, statistical distributions and quality reports."),
    ]
    for n, title, desc in pipeline:
        with st.container(border=True):
            st.markdown(f"**{n}. {title}**")
            st.write(desc)
    st.markdown("### Processing output inventory")
    inventory = pd.DataFrame([
        {"Stage": "Radiometric calibration", "Output folder": str(PATHS["radiance"]), "TIFF files": count_tiffs(PATHS["radiance"])},
        {"Stage": "Vignetting", "Output folder": str(PATHS["vignette"]), "TIFF files": count_tiffs(PATHS["vignette"])},
        {"Stage": "Fisheye", "Output folder": str(PATHS["fisheye"]), "TIFF files": count_tiffs(PATHS["fisheye"])},
        {"Stage": "NDVI V2", "Output folder": str(PATHS["ndvi"]), "TIFF files": count_tiffs(PATHS["ndvi"])},
        {"Stage": "NDRE V2", "Output folder": str(PATHS["ndre"]), "TIFF files": count_tiffs(PATHS["ndre"])},
    ])
    st.dataframe(inventory, hide_index=True, use_container_width=True)


# ============================================================
# PAGE 7 — DATA EXPLORER
# ============================================================
elif page == "Data Explorer":
    hero("Data Explorer", "Inspect project outputs and download available reports.")
    folders = [
        ("Original images", PATHS["original"]),
        ("Radiometric calibration", PATHS["radiance"]),
        ("Vignetting correction", PATHS["vignette"]),
        ("Fisheye correction", PATHS["fisheye"]),
        ("Alignment V2", PATHS["alignment"]),
        ("NDVI V2", PATHS["ndvi"]),
        ("NDRE V2", PATHS["ndre"]),
    ]
    table = []
    for name, folder in folders:
        table.append({
            "Dataset": name,
            "Folder exists": folder.exists(),
            "TIFF files": count_tiffs(folder),
            "Path": str(folder),
        })
    st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)

    st.markdown("### Available reports")
    reports = [
        ("Alignment report", PATHS["alignment_report"]),
        ("Index statistics", PATHS["index_stats"]),
        ("Calibration report", PATHS["calibration_report"]),
        ("Vignetting report", PATHS["vignette_report"]),
        ("Fisheye report", PATHS["fisheye_report"]),
    ]
    for name, path in reports:
        with st.container(border=True):
            c1, c2 = st.columns([5, 1])
            c1.write(f"**{name}**")
            c1.caption(str(path))
            if path.exists():
                c2.download_button(
                    "Download",
                    data=path.read_bytes(),
                    file_name=path.name,
                    key=f"download_{name}",
                )
            else:
                c2.caption("Not found")

st.sidebar.divider()
st.sidebar.caption("Dashboard prototype — values and visualizations are based on project outputs.")

