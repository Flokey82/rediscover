"""Medieval & Early Modern European Script Taxonomy, Paleographic Feature Extractor & Clustering Explorer.

Pulls stratified line samples across 9th–17th c. European script families from
Hugging Face `CATMuS/medieval` (individual manuscript parquet shards tagged by
Language × Century × Script Class) plus local Early Modern European (`gold20_early_modern`)
and Swiss `e-codices` scans. Extracts 14 quantitative paleographic & graphematic
descriptors, projects manuscripts into a 2D PCA Paleographic Map, runs pure-NumPy
Ward agglomerative clustering, benchmarks Kraken specialist HTR per cluster, and
identifies concrete high-ROI Research Tracks for OCR Studio (`:8090`).
"""

from __future__ import annotations

import io
import json
import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
from PIL import Image

from rediscover.ocr.eval_matrix import score_prediction_vs_gt

SCRIPT_CLASS_NAMES: dict[str, str] = {
    "Unc": "Uncialis (Majuscule Bookhand)",
    "Car": "Carolingian Minuscule",
    "Pra": "Praegothica (Protogothic)",
    "Got_Doc_Scr": "Gothic Documentary / Charter",
    "Tex": "Gothic Textualis (Bookhand)",
    "Sem": "Semihybrida (Semi-Bastarda)",
    "Hyb": "Hybrida (Bastarda)",
    "Cur": "Gothic Cursiva",
    "Hum": "Humanistica (Renaissance)",
    "EM_Sec": "Early Modern Secretary / Court",
    "EM_Curs": "Early Modern Correspondence Cursive",
    "EM_Kurrent": "German Kurrent / Kanzleischrift",
}

SCRIPT_COLORS: dict[str, str] = {
    "Unc": "#f778ba",
    "Car": "#58a6ff",
    "Pra": "#79c0ff",
    "Got_Doc_Scr": "#ff7b72",
    "Tex": "#d2a8ff",
    "Sem": "#a371f7",
    "Hyb": "#e3b341",
    "Cur": "#f0883e",
    "Hum": "#3fb950",
    "EM_Sec": "#ffa657",
    "EM_Curs": "#56d364",
    "EM_Kurrent": "#ff6e9c",
}

# Stratified, compact (`1.9–32 MB`) CATMuS/medieval manuscript shards spanning ALL 9 medieval script classes
# across 9th–16th c. and 5 European vernacular/Latin traditions (~115 MB total across 14 MSS).
STRATIFIED_CATMUS_SHARDS: list[dict[str, Any]] = [
    {
        "id": "catmus_unc_9_lat",
        "path": "test/L-Lat.C-9.S-Unc.Saint_Omer__BM_764.H-f211f.Part-0.parquet",
        "script_class": "Unc",
        "century": 9,
        "language": "Latin",
        "region": "Northern France (Saint-Omer)",
        "shelfmark": "Saint-Omer, BM 764",
    },
    {
        "id": "catmus_car_9_lat",
        "path": "dev/L-Lat.C-9.S-Car.Munich__Bayerische_Staatsbibliothek__Clm_29302.H-664f5.Part-0.parquet",
        "script_class": "Car",
        "century": 9,
        "language": "Latin",
        "region": "Bavaria / Germany (Munich)",
        "shelfmark": "Munich, BSB Clm 29302",
    },
    {
        "id": "catmus_car_12_lat",
        "path": "dev/L-Lat.C-12.S-Car.Paris__BnF__lat__12449.H-ec8fe.Part-0.parquet",
        "script_class": "Car",
        "century": 12,
        "language": "Latin",
        "region": "France (Paris)",
        "shelfmark": "Paris, BnF lat. 12449",
    },
    {
        "id": "catmus_pra_12_lat",
        "path": "dev/L-Lat.C-12.S-Pra.Archives_departementales_des_Yvelines__45H8_17.H-e6801.Part-0.parquet",
        "script_class": "Pra",
        "century": 12,
        "language": "Latin",
        "region": "Île-de-France (Yvelines)",
        "shelfmark": "AD Yvelines 45H8/17",
    },
    {
        "id": "catmus_gotdoc_12_lat",
        "path": "test/L-Lat.C-12.S-Got_Doc_Scr.Liege__Archives_de_l_Etat__T51_13.H-f60ec.Part-0.parquet",
        "script_class": "Got_Doc_Scr",
        "century": 12,
        "language": "Latin",
        "region": "Low Countries (Liège)",
        "shelfmark": "Liège, AE T51/13",
    },
    {
        "id": "catmus_gotdoc_13_lat",
        "path": "test/L-Lat.C-13.S-Got_Doc_Scr.Auxerre__Archives_departementales_de_l_Yonne___H_2404.H-73de4.Part-0.parquet",
        "script_class": "Got_Doc_Scr",
        "century": 13,
        "language": "Latin",
        "region": "Burgundy / France (Auxerre)",
        "shelfmark": "Auxerre, AD Yonne H 2404",
    },
    {
        "id": "catmus_tex_13_fre",
        "path": "test/L-Fre.C-13.S-Tex.Paris__BnF__fr__13496.H-21978.Part-0.parquet",
        "script_class": "Tex",
        "century": 13,
        "language": "Old French",
        "region": "France (Paris)",
        "shelfmark": "Paris, BnF fr. 13496",
    },
    {
        "id": "catmus_tex_14_cas",
        "path": "dev/L-Cas.C-14.S-Tex.San_Lorenzo_de_El_Escorial__RBME__Z_I_12.H-67211.Part-0.parquet",
        "script_class": "Tex",
        "century": 14,
        "language": "Castilian",
        "region": "Iberia / Castile (Escorial)",
        "shelfmark": "El Escorial, RBME Z.I.12",
    },
    {
        "id": "catmus_tex_14_occ",
        "path": "dev/L-Occ.C-14.S-Tex.London__British_Library__Harley_MS_3041.H-5be93.Part-0.parquet",
        "script_class": "Tex",
        "century": 14,
        "language": "Occitan",
        "region": "Southern France / Occitania",
        "shelfmark": "BL Harley MS 3041",
    },
    {
        "id": "catmus_sem_14_lat",
        "path": "test/L-Lat.C-14.S-Sem.Paris__BnF__lat__14137.H-2ef79.Part-0.parquet",
        "script_class": "Sem",
        "century": 14,
        "language": "Latin",
        "region": "France (Paris)",
        "shelfmark": "Paris, BnF lat. 14137",
    },
    {
        "id": "catmus_hyb_15_ita",
        "path": "dev/L-Ita.C-15.S-Hyb.Florence__BNCF__Palatino_343.H-d8469.Part-0.parquet",
        "script_class": "Hyb",
        "century": 15,
        "language": "Italian",
        "region": "Tuscany / Italy (Florence)",
        "shelfmark": "Florence, BNCF Palatino 343",
    },
    {
        "id": "catmus_cur_14_lat",
        "path": "dev/L-Lat.C-14.S-Cur.Cambridge__University_Library__MS_Ff_1_28.H-31684.Part-0.parquet",
        "script_class": "Cur",
        "century": 14,
        "language": "Latin",
        "region": "England (Cambridge)",
        "shelfmark": "Cambridge UL MS Ff.1.28",
    },
    {
        "id": "catmus_cur_15_lat",
        "path": "test/L-Lat.C-15.S-Cur.Paris__BnF__lat__14650.H-79d19.Part-0.parquet",
        "script_class": "Cur",
        "century": 15,
        "language": "Latin",
        "region": "France (Paris)",
        "shelfmark": "Paris, BnF lat. 14650",
    },
    {
        "id": "catmus_cur_16_lat",
        "path": "test/L-Lat.C-16.S-Cur.Paris__BnF__Smith_Lesouef_35.H-5afc1.Part-0.parquet",
        "script_class": "Cur",
        "century": 16,
        "language": "Latin",
        "region": "France (Paris)",
        "shelfmark": "Paris, BnF Smith-Lesouëf 35",
    },
    {
        "id": "catmus_hum_15_ita",
        "path": "test/L-Ita.C-15.S-Hum.Strasbourg__Bibliotheque_nationale_et_universitaire__Ms_1_808.H-249f1.Part-0.parquet",
        "script_class": "Hum",
        "century": 15,
        "language": "Italian",
        "region": "Italy / Alsace (Strasbourg)",
        "shelfmark": "Strasbourg, BNU Ms 1.808",
    },
    {
        "id": "catmus_hum_16_lat",
        "path": "test/L-Lat.C-16.S-Hum.Paris__BnF__Smith_Lesouef_16.H-37e5e.Part-0.parquet",
        "script_class": "Hum",
        "century": 16,
        "language": "Latin",
        "region": "France / Italy (Renaissance)",
        "shelfmark": "Paris, BnF Smith-Lesouëf 16",
    },
]

FEATURE_NAMES: list[str] = [
    "ink_density",
    "stroke_thickness_norm",
    "slant_deg",
    "verticality_ratio",
    "angularity",
    "asc_desc_ratio",
    "aspect_compress",
    "inter_glyph_gap_norm",
    "stroke_complexity",
    "abbrev_density",
    "archaic_orth_ratio",
    "upper_ratio",
    "char_entropy",
    "mean_word_len",
]

FEATURE_LABELS: dict[str, str] = {
    "ink_density": "Ink Density (Blackness)",
    "stroke_thickness_norm": "Relative Stroke Width",
    "slant_deg": "Slant Angle (°)",
    "verticality_ratio": "Vertical Picket-Fence Ratio",
    "angularity": "Stroke Angularity",
    "asc_desc_ratio": "Ascender / Descender Reach",
    "aspect_compress": "Lateral Compression",
    "inter_glyph_gap_norm": "Inter-Glyph Spacing",
    "stroke_complexity": "Loops & Flourish Complexity",
    "abbrev_density": "MUFI Abbreviation Density",
    "archaic_orth_ratio": "Archaic Orthography (ſ / ⁊)",
    "upper_ratio": "Majuscule Ratio",
    "char_entropy": "Character Entropy",
    "mean_word_len": "Mean Word Length",
}

# MUFI / medieval abbreviation & archaic symbols
_ABBREV_CHARS = set("⁊ꝑꝓꝕꝗꝙꝛꝝꝟꝫꝭꝯꝰꝱꝲꝳꝴꝵꝶꝷꝸᷤᷣᷥᷦᷧᷨᷩᷪᷫᷬᷭᷮᷯᷰᷱᷲᷳᷴ")
_ARCHAIC_CHARS = set("ſ⁊ꝫꝯꝑꝓþðȝƿ")


def atlas_dir(data_root: Path = Path("data")) -> Path:
    d = data_root / "script_atlas"
    (d / "samples").mkdir(parents=True, exist_ok=True)
    (d / "parquet_cache").mkdir(parents=True, exist_ok=True)
    return d


def atlas_index_path(data_root: Path = Path("data")) -> Path:
    return atlas_dir(data_root) / "atlas.json"


def load_script_atlas(data_root: Path = Path("data")) -> dict[str, Any]:
    fp = atlas_index_path(data_root)
    if not fp.exists():
        return {"version": 1, "manuscripts": [], "clusters": [], "research_tracks": []}
    return json.loads(fp.read_text(encoding="utf-8"))


def save_script_atlas(atlas: dict[str, Any], data_root: Path = Path("data")) -> Path:
    fp = atlas_index_path(data_root)
    atlas["updated_at"] = datetime.now(timezone.utc).isoformat()
    tmp = fp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(atlas, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(fp)
    return fp


def clean_polygon_black_mask(img_bgr: np.ndarray) -> np.ndarray:
    """Replace pure-black `[0,0,0]` CATMuS polygon-mask padding with median parchment tone so borders are never mistaken for ink."""
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    out = img_bgr.copy()
    if out.ndim == 3:
        is_black = (out[:, :, 0] <= 3) & (out[:, :, 1] <= 3) & (out[:, :, 2] <= 3)
    else:
        is_black = out <= 3
    if not np.any(is_black):
        return out
    # Only replace black pixels connected to the outer border (preserve true jet-black ink strokes inside the line!)
    mask_u8 = is_black.astype(np.uint8)
    h, w = mask_u8.shape
    flood = np.zeros((h + 2, w + 2), dtype=np.uint8)
    border_black = np.zeros_like(mask_u8)
    for x in range(w):
        if mask_u8[0, x] and not border_black[0, x]:
            cv2.floodFill(mask_u8.copy(), flood, (x, 0), 2)
        if mask_u8[h - 1, x] and not border_black[h - 1, x]:
            cv2.floodFill(mask_u8.copy(), flood, (x, h - 1), 2)
    for y in range(h):
        if mask_u8[y, 0] and not border_black[y, 0]:
            cv2.floodFill(mask_u8.copy(), flood, (0, y), 2)
        if mask_u8[y, w - 1] and not border_black[y, w - 1]:
            cv2.floodFill(mask_u8.copy(), flood, (w - 1, y), 2)
    border_mask = flood[1:-1, 1:-1] > 0
    # Fallback: if >8% of image is pure black pixels (e.g. polygon mask strips), fill all pure-black pixels
    if not np.any(border_mask) and float(is_black.mean()) > 0.05:
        border_mask = is_black
    if not np.any(border_mask):
        return out
    valid = ~is_black
    if not np.any(valid):
        return out
    # Use 75th percentile of valid pixels (parchment background tone, ignoring dark ink!)
    if out.ndim == 3:
        parch = np.percentile(out[valid], 75, axis=0).astype(np.uint8)
        out[border_mask] = parch
    else:
        parch_v = int(np.percentile(out[valid], 75))
        out[border_mask] = parch_v
    return out


def extract_visual_line_features(img_bgr: np.ndarray) -> dict[str, float]:
    """Compute 9 scale-normalized paleographic ductus descriptors from a cropped manuscript line strip."""
    if img_bgr is None or img_bgr.size == 0:
        return {k: 0.0 for k in FEATURE_NAMES[:9]}

    cleaned = clean_polygon_black_mask(img_bgr)
    gray = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY) if cleaned.ndim == 3 else cleaned.copy()
    h, w = gray.shape[:2]
    if h < 12 or w < 24:
        return {k: 0.0 for k in FEATURE_NAMES[:9]}

    # Normalize line height to 96px so all spatial descriptors are strictly scale-invariant!
    target_h = 96
    scale = float(target_h) / float(h)
    norm_w = max(32, min(2048, int(round(w * scale))))
    gray = cv2.resize(gray, (norm_w, target_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)

    # Adaptive illumination leveling + Otsu ink mask (1 = ink, 0 = parchment)
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=15.0)
    flat = cv2.normalize(gray.astype(np.float32) - bg.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, inv = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Remove 1-2px dust specks
    ink = cv2.morphologyEx(inv, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    ink_bin = (ink > 0).astype(np.uint8)
    total_ink = int(ink_bin.sum())
    if total_ink < 40:
        return {k: 0.0 for k in FEATURE_NAMES[:9]}

    # 1. Core x-height band via horizontal projection profile
    row_proj = ink_bin.sum(axis=1).astype(np.float64)
    peak = float(row_proj.max())
    core_rows = np.where(row_proj >= 0.35 * peak)[0]
    if len(core_rows) >= 6:
        y_top, y_bot = int(core_rows[0]), int(core_rows[-1])
    else:
        y_top, y_bot = int(target_h * 0.25), int(target_h * 0.75)
    x_height = max(8, y_bot - y_top + 1)

    core_band = ink_bin[y_top : y_bot + 1, :]
    ink_density = float(core_band.mean())

    # 2. Ascender / descender reach (fraction of ink outside core x-height band)
    core_ink = int(core_band.sum())
    asc_desc_ratio = float(max(0, total_ink - core_ink)) / float(max(1, total_ink))

    # 3. Relative stroke thickness (median 2*distance_transform along ink skeleton / x_height)
    dist = cv2.distanceTransform(ink_bin, cv2.DIST_L2, 3)
    dvals = dist[ink_bin > 0]
    stroke_w = float(np.percentile(dvals, 75) * 2.0) if len(dvals) else 2.0
    stroke_thickness_norm = stroke_w / float(x_height)

    # 4 & 5. Oriented Sobel gradients -> dominant slant & vertical picket-fence ratio
    gx = cv2.Sobel(flat, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(flat, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    edge_mask = (mag > np.percentile(mag, 85)) & (cv2.dilate(ink_bin, np.ones((3, 3), np.uint8)) > 0)
    if int(edge_mask.sum()) >= 20:
        # Tangent direction along stroke is perpendicular to gradient: angle in [-90, 90]
        # Vertical stroke has horizontal gradient (gy ~ 0, |gx| large) -> slant ~ 0 deg!
        ang_grad = np.degrees(np.arctan2(gy[edge_mask], gx[edge_mask]))  # -180..180
        # Map gradient angle to stroke slant from vertical: vertical stroke => gx!=0, gy=0 => slant=0
        # Right-leaning stroke (top right, bottom left) has normal pointing up-left/down-right => slant > 0
        slant_samples = ((ang_grad + 90.0) % 180.0) - 90.0  # 0 = horizontal stroke, +/-90 = vertical
        # Convert to deviation from vertical in [-45, 45]
        vert_dev = np.where(slant_samples >= 0, 90.0 - slant_samples, -90.0 - slant_samples)
        w_mag = mag[edge_mask]
        near_vert = np.abs(vert_dev) <= 42.0
        if int(near_vert.sum()) >= 10:
            slant_deg = float(np.average(vert_dev[near_vert], weights=w_mag[near_vert]))
        else:
            slant_deg = 0.0

        # Vertical vs horizontal edge energy (high in Gothic Textualis picket-fence minims!)
        v_energy = float(np.abs(gx[edge_mask]).sum())
        h_energy = float(np.abs(gy[edge_mask]).sum())
        verticality_ratio = v_energy / max(1e-5, v_energy + h_energy)
    else:
        slant_deg = 0.0
        verticality_ratio = 0.5

    # 6. Stroke angularity (Harris corner density normalized by ink area)
    corners = cv2.cornerHarris(flat.astype(np.float32), 2, 3, 0.04)
    c_thr = max(1e-6, float(corners.max()) * 0.04)
    angularity = float(((corners > c_thr) & (ink_bin > 0)).sum()) / float(max(1, total_ink))

    # 7 & 8. Connected-component aspect compression & loop/flourish complexity
    n_cc, _labels, stats, _cent = cv2.connectedComponentsWithStats(ink_bin, connectivity=8)
    aspects: list[float] = []
    complexities: list[float] = []
    for ci in range(1, n_cc):
        area = int(stats[ci, cv2.CC_STAT_AREA])
        cw = int(stats[ci, cv2.CC_STAT_WIDTH])
        ch = int(stats[ci, cv2.CC_STAT_HEIGHT])
        if area < 16 or cw < 2 or ch < 4:
            continue
        aspects.append(float(ch) / float(max(1, cw)))
        # Bounding-box sparsity (perimeter/complexity proxy): loops & sprawling ligatures have low fill & large bbox
        fill = float(area) / float(max(1, cw * ch))
        complexities.append((1.0 - fill) * math.log1p(cw * ch / max(1.0, x_height * x_height)))

    aspect_compress = float(np.median(aspects)) if aspects else 1.0
    stroke_complexity = float(np.mean(complexities)) if complexities else 0.0

    # 9. Inter-glyph horizontal gap normalized by stroke width
    col_proj = core_band.sum(axis=0) > 0
    gaps: list[int] = []
    run = 0
    started = False
    for has_ink in col_proj:
        if has_ink:
            if started and 1 <= run <= int(x_height * 1.4):
                gaps.append(run)
            started = True
            run = 0
        elif started:
            run += 1
    inter_glyph_gap_norm = (float(np.median(gaps)) / max(1.5, stroke_w)) if gaps else 0.5

    return {
        "ink_density": round(ink_density, 4),
        "stroke_thickness_norm": round(stroke_thickness_norm, 4),
        "slant_deg": round(slant_deg, 2),
        "verticality_ratio": round(verticality_ratio, 4),
        "angularity": round(angularity, 4),
        "asc_desc_ratio": round(asc_desc_ratio, 4),
        "aspect_compress": round(aspect_compress, 4),
        "inter_glyph_gap_norm": round(inter_glyph_gap_norm, 4),
        "stroke_complexity": round(stroke_complexity, 4),
    }


def extract_text_graphematic_features(lines: list[str]) -> dict[str, float]:
    """Compute 5 graphematic / abbreviation descriptors from diplomatic line transcriptions."""
    joined = " ".join(ln.strip() for ln in lines if ln and ln.strip())
    if not joined:
        return {k: 0.0 for k in FEATURE_NAMES[9:]}

    # Decompose to NFD so combining abbreviation macrons/superscripts are counted accurately
    nfd = unicodedata.normalize("NFD", joined)
    non_space = [c for c in nfd if not c.isspace()]
    n_ch = max(1, len(non_space))

    abbrev_cnt = sum(
        1 for c in non_space if c in _ABBREV_CHARS or unicodedata.category(c) == "Mn"
    )
    archaic_cnt = sum(1 for c in non_space if c in _ARCHAIC_CHARS)
    letters = [c for c in joined if c.isalpha()]
    upper_ratio = sum(1 for c in letters if c.isupper()) / float(max(1, len(letters)))

    counts = Counter(non_space)
    probs = [cnt / n_ch for cnt in counts.values()]
    entropy = -sum(p * math.log2(p) for p in probs if p > 0)

    words = [w for w in re.split(r"\s+", joined) if len(w) >= 1]
    mean_wlen = sum(len(w) for w in words) / float(max(1, len(words)))

    return {
        "abbrev_density": round(abbrev_cnt / n_ch, 4),
        "archaic_orth_ratio": round(archaic_cnt / n_ch, 4),
        "upper_ratio": round(upper_ratio, 4),
        "char_entropy": round(entropy, 4),
        "mean_word_len": round(mean_wlen, 3),
    }


def _download_catmus_shard(shard_rel: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/CATMuS/medieval/resolve/main/{shard_rel}"
    tmp = dest.with_suffix(".parquet.tmp")
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(connect=20.0, read=180.0, write=30.0, pool=20.0)) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)
    tmp.replace(dest)
    return dest


def _extract_early_modern_samples(
    data_root: Path,
    samples_dir: Path,
    max_folios: int = 4,
    lines_per_folio: int = 8,
) -> list[dict[str, Any]]:
    """Harvest Early Modern 17th-c. European hands (Secretary + Correspondence Cursive) from local gold20_early_modern."""
    pack_dir = data_root / "eval" / "packs" / "gold20_early_modern"
    mf = pack_dir / "manifest.json"
    if not mf.exists():
        return []
    manifest = json.loads(mf.read_text(encoding="utf-8"))
    items = manifest.get("items") or []

    # Pick diverse representative hands (Secretary hand, Montfaucon, Bossuet, Pascal)
    chosen: list[dict[str, Any]] = []
    seen_groups: set[str] = set()
    for it in items:
        sh = str(it.get("shelfmark") or it.get("item_id") or "")
        grp = sh.split("/")[0].lower()
        if grp in seen_groups:
            continue
        img_p = Path(it.get("image_path") or "")
        if not img_p.exists():
            continue
        seen_groups.add(grp)
        chosen.append(it)
        if len(chosen) >= max_folios:
            break

    if not chosen:
        return []

    from rediscover.ocr.adapters.kraken_daemon import transcribe_page_kraken_warm
    from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS
    from rediscover.ocr.line_arena import _crop_line_strip

    m_info = KRAKEN_MODELS["european_mccatmus"]
    out_mss: list[dict[str, Any]] = []

    for it in chosen:
        img_p = Path(it["image_path"])
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        pg = transcribe_page_kraken_warm(
            img_p,
            page_num=1,
            model_path=m_info["path"],
            script="european",
            rtl=False,
            decode_mode="greedy",
            data_root=data_root,
        )
        lines_det = pg.metadata.get("lines_detail") or []
        gt_lines = [ln.strip() for ln in str(it.get("gt_text") or "").splitlines() if len(ln.strip()) >= 6]
        ms_id = f"em17_{re.sub(r'[^a-zA-Z0-9]+', '_', str(it.get('item_id') or img_p.stem)).lower()}"
        ms_dir = samples_dir / ms_id
        ms_dir.mkdir(parents=True, exist_ok=True)

        vis_feats_list: list[dict[str, float]] = []
        sample_imgs: list[str] = []
        sample_texts: list[str] = []
        for idx, ln in enumerate(lines_det):
            if len(sample_imgs) >= lines_per_folio:
                break
            bbox = ln.get("bbox")
            txt = str(ln.get("text") or "").strip()
            if not bbox or len(txt) < 10:
                continue
            crop = _crop_line_strip(bgr, bbox, pad_x=10, pad_y=8, min_height=72)
            if crop is None:
                continue
            out_fp = ms_dir / f"line_{len(sample_imgs):02d}.png"
            cv2.imwrite(str(out_fp), crop)
            vis_feats_list.append(extract_visual_line_features(crop))
            sample_imgs.append(f"samples/{ms_id}/{out_fp.name}")
            sample_texts.append(gt_lines[idx] if idx < len(gt_lines) else txt)

        if not vis_feats_list:
            continue

        avg_vis = {k: round(float(np.mean([f[k] for f in vis_feats_list])), 4) for k in FEATURE_NAMES[:9]}
        txt_feat = extract_text_graphematic_features(gt_lines[:lines_per_folio] or sample_texts)
        sh = str(it.get("shelfmark") or it.get("item_id") or ms_id)
        is_sec = any(k in sh.lower() for k in ("james", "secretary", "chancery", "king", "bl_"))
        sc_cls = "EM_Sec" if is_sec else "EM_Curs"

        # Score stock McCATMuS directly on this folio's GT
        gt_full = str(it.get("gt_text") or "")
        htr_score = score_prediction_vs_gt(pg.text or "", gt_full, "european") if gt_full else {}
        out_mss.append(
            {
                "id": ms_id,
                "source": "CREMMA-MSS-17",
                "shelfmark": sh,
                "script_class": sc_cls,
                "script_name": SCRIPT_CLASS_NAMES.get(sc_cls, sc_cls),
                "century": 17,
                "language": str(it.get("language") or "French"),
                "region": str(it.get("region") or "Western Europe (17th c.)"),
                "sample_count": len(sample_imgs),
                "sample_images": sample_imgs[:6],
                "sample_texts": sample_texts[:6],
                "features": {**avg_vis, **txt_feat},
                "benchmark": {
                    "model": "european_mccatmus",
                    "tri_f1": round(float(htr_score.get("tri_f1", 0.0)), 4) if htr_score else None,
                    "cer": round(float(htr_score.get("cer", 0.0)), 4) if htr_score else None,
                    "mean_conf": round(float(pg.confidence or 0.0), 4),
                },
            }
        )
    return out_mss


def _pca_2d(X: np.ndarray) -> tuple[np.ndarray, list[float], list[dict[str, Any]]]:
    """Pure-NumPy SVD PCA returning 2D coordinates, explained variance ratios, and top PC loadings."""
    Xc = X - X.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(Xc, full_matrices=False)
    var = (s ** 2) / max(1, X.shape[0] - 1)
    tot = float(var.sum()) or 1.0
    evr = [round(float(v / tot), 4) for v in var[:2]]
    coords = Xc @ vt[:2].T
    # Normalize coords gently to [-1, 1] scale for crisp plotting
    mx = float(np.abs(coords).max()) or 1.0
    coords_norm = coords / mx
    loadings = []
    for pc_i in range(min(2, vt.shape[0])):
        vec = vt[pc_i]
        top_idx = np.argsort(-np.abs(vec))[:4]
        loadings.append(
            {
                "pc": f"PC{pc_i + 1}",
                "explained_var": evr[pc_i] if pc_i < len(evr) else 0.0,
                "top_features": [
                    {"feature": FEATURE_NAMES[j], "label": FEATURE_LABELS[FEATURE_NAMES[j]], "loading": round(float(vec[j]), 3)}
                    for j in top_idx
                ],
            }
        )
    return coords_norm, evr, loadings


def _ward_cluster(X: np.ndarray, k: int) -> list[int]:
    """Deterministic pure-NumPy Ward's minimum-variance agglomerative clustering."""
    n = X.shape[0]
    if n <= 1:
        return [0] * n
    k = max(1, min(k, n))
    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    while len(clusters) > k:
        keys = sorted(clusters.keys())
        best_pair = (keys[0], keys[1])
        best_cost = float("inf")
        centroids = {cid: X[idxs].mean(axis=0) for cid, idxs in clusters.items()}
        for a_i in range(len(keys)):
            ca = keys[a_i]
            na = len(clusters[ca])
            ma = centroids[ca]
            for b_i in range(a_i + 1, len(keys)):
                cb = keys[b_i]
                nb = len(clusters[cb])
                diff = ma - centroids[cb]
                # Ward merge cost: (na*nb)/(na+nb) * ||ma - mb||^2
                cost = (na * nb / float(na + nb)) * float(np.dot(diff, diff))
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (ca, cb)
        c1, c2 = best_pair
        clusters[c1] = clusters[c1] + clusters[c2]
        del clusters[c2]

    # Relabel clusters cleanly 0..k-1 ordered by mean century / first index
    ordered = sorted(clusters.values(), key=lambda idxs: min(idxs))
    labels = [0] * n
    for cid, idxs in enumerate(ordered):
        for idx in idxs:
            labels[idx] = cid
    return labels


def _silhouette_score(X: np.ndarray, labels: list[int]) -> float:
    n = X.shape[0]
    uniq = set(labels)
    if n < 3 or len(uniq) < 2 or len(uniq) >= n:
        return 0.0
    # Pairwise Euclidean distance matrix
    diff = X[:, None, :] - X[None, :, :]
    D = np.sqrt(np.sum(diff * diff, axis=-1))
    sils: list[float] = []
    for i in range(n):
        same = [j for j in range(n) if labels[j] == labels[i] and j != i]
        if not same:
            sils.append(0.0)
            continue
        a = float(np.mean(D[i, same]))
        b = min(
            float(np.mean(D[i, [j for j in range(n) if labels[j] == c]]))
            for c in uniq
            if c != labels[i]
        )
        sils.append((b - a) / max(a, b, 1e-8))
    return round(float(np.mean(sils)), 4)


def cluster_and_analyze_atlas(
    manuscripts: list[dict[str, Any]],
    *,
    n_clusters: int = 6,
) -> dict[str, Any]:
    """Standardize 14-D paleographic vectors, compute 2D PCA map, Ward clusters, and research tracks."""
    if not manuscripts:
        return {"manuscripts": [], "clusters": [], "research_tracks": [], "pca": {}}

    raw_X = np.array([[float(m["features"].get(f, 0.0)) for f in FEATURE_NAMES] for m in manuscripts], dtype=np.float64)
    mu = raw_X.mean(axis=0)
    sd = raw_X.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Z = (raw_X - mu) / sd

    coords, evr, loadings = _pca_2d(Z)
    eff_k = max(2, min(n_clusters, len(manuscripts)))
    labels = _ward_cluster(Z, eff_k)
    sil = _silhouette_score(Z, labels)

    # Nearest paleographic neighbors per manuscript (cosine similarity on Z)
    norms = np.linalg.norm(Z, axis=1, keepdims=True)
    Zn = Z / np.where(norms < 1e-8, 1.0, norms)
    sim_mat = Zn @ Zn.T

    enriched_mss: list[dict[str, Any]] = []
    for i, m in enumerate(manuscripts):
        row_sim = sim_mat[i].copy()
        row_sim[i] = -2.0
        nn_idx = np.argsort(-row_sim)[:3]
        neighbors = [
            {
                "id": manuscripts[j]["id"],
                "shelfmark": manuscripts[j]["shelfmark"],
                "script_class": manuscripts[j]["script_class"],
                "century": manuscripts[j]["century"],
                "similarity": round(float(sim_mat[i, j]), 3),
            }
            for j in nn_idx
            if sim_mat[i, j] > -1.0
        ]
        em = dict(m)
        em["cluster_id"] = int(labels[i])
        em["pca_x"] = round(float(coords[i, 0]), 4)
        em["pca_y"] = round(float(coords[i, 1]), 4)
        em["color"] = SCRIPT_COLORS.get(m["script_class"], "#58a6ff")
        em["neighbors"] = neighbors
        enriched_mss.append(em)

    # Summarize each cluster with dominant styles, century span, distinguishing z-scores, and HTR score!
    clusters_out: list[dict[str, Any]] = []
    for cid in range(eff_k):
        idxs = [i for i, lb in enumerate(labels) if lb == cid]
        members = [enriched_mss[i] for i in idxs]
        sc_counts = Counter(m["script_class"] for m in members)
        dom_sc = sc_counts.most_common(1)[0][0]
        centuries = sorted(int(m["century"]) for m in members if m.get("century"))
        c_span = f"{centuries[0]}th–{centuries[-1]}th c." if centuries and centuries[0] != centuries[-1] else (f"{centuries[0]}th c." if centuries else "unknown")

        centroid_z = Z[idxs].mean(axis=0)
        top_sig_idx = np.argsort(-np.abs(centroid_z))[:4]
        signature = [
            {
                "feature": FEATURE_NAMES[j],
                "label": FEATURE_LABELS[FEATURE_NAMES[j]],
                "z_score": round(float(centroid_z[j]), 2),
                "direction": "high" if centroid_z[j] >= 0 else "low",
            }
            for j in top_sig_idx
        ]

        f1s = [float(m["benchmark"]["tri_f1"]) for m in members if (m.get("benchmark") or {}).get("tri_f1") is not None]
        cers = [float(m["benchmark"]["cer"]) for m in members if (m.get("benchmark") or {}).get("cer") is not None]
        mean_f1 = round(float(np.mean(f1s)), 4) if f1s else None
        mean_cer = round(float(np.mean(cers)), 4) if cers else None
        mean_abbrev = round(float(np.mean([m["features"]["abbrev_density"] for m in members])), 4)

        # Recommend concrete research track based on empirical style + HTR profile
        if mean_f1 is not None and mean_f1 >= 0.80:
            track_kind = "PRODUCTION_READY_CAMPAIGN"
            track_action = "Ready for bulk untranscribed digitization (e-codices / DigiVatLib / Gallica) via Kraken CATMuS 1.6."
        elif any(sc in sc_counts for sc in ("EM_Curs", "EM_Sec", "Cur", "Hyb")):
            track_kind = "VLM_HYBRID_AND_MEDUSA_TRACK"
            track_action = "Route low-confidence cursive/bastarda lines through Qwen3.6 / Gemma-4 CTC-Guided rescue + benchmark Medusa0.1Line-9B."
        else:
            track_kind = "SPECIALIST_MODEL_OR_ABBREV_TRACK"
            track_action = "High abbreviation / archaic ductus gap — benchmark Medusa0.1Line-9B & LightOnOCR-3 or train per-style Kraken checkpoint."

        clusters_out.append(
            {
                "cluster_id": cid,
                "name": f"Cluster {cid + 1}: {SCRIPT_CLASS_NAMES.get(dom_sc, dom_sc)} ({c_span})",
                "dominant_script": dom_sc,
                "script_mix": dict(sc_counts),
                "century_span": c_span,
                "languages": sorted({str(m["language"]) for m in members}),
                "member_count": len(members),
                "member_ids": [m["id"] for m in members],
                "mean_tri_f1": mean_f1,
                "mean_cer": mean_cer,
                "mean_abbrev_density": mean_abbrev,
                "signature": signature,
                "recommended_track": track_kind,
                "recommended_action": track_action,
            }
        )

    # Order clusters chronologically by median century
    clusters_out.sort(key=lambda c: float(np.median([m["century"] for m in enriched_mss if m["cluster_id"] == c["cluster_id"]])))

    # Group into crisp top-level Research Tracks across the full taxonomy
    tracks: list[dict[str, Any]] = []
    by_track: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cl in clusters_out:
        by_track[cl["recommended_track"]].append(cl)
    track_meta = {
        "PRODUCTION_READY_CAMPAIGN": ("🚀 Track A: Production-Ready Bookhand Campaigns", "High-accuracy medieval bookhands (`tri_f1 ≥ 0.80`) ready to deploy immediately on unedited DigiVatLib, Gallica & e-codices."),
        "VLM_HYBRID_AND_MEDUSA_TRACK": ("⚡ Track B: Cursive / Bastarda / Secretary Hybrid Rescue", "Rapid vernacular & documentary cursive hands where Kraken dips and VLM CTC-Guided line rescue + Medusa0.1Line-9B unlock massive accuracy jumps."),
        "SPECIALIST_MODEL_OR_ABBREV_TRACK": ("🔬 Track C: Archaic, Charter & Heavy-Abbreviation Frontier", "Uncialis, Gothic charter hands, and dense MUFI-abbreviated Latin requiring specialist HTR checkpoints & abbreviation-aware decoding."),
    }
    for tk in ("PRODUCTION_READY_CAMPAIGN", "VLM_HYBRID_AND_MEDUSA_TRACK", "SPECIALIST_MODEL_OR_ABBREV_TRACK"):
        cls_list = by_track.get(tk) or []
        if not cls_list:
            continue
        title, desc = track_meta[tk]
        tracks.append(
            {
                "track_id": tk,
                "title": title,
                "description": desc,
                "cluster_ids": [c["cluster_id"] for c in cls_list],
                "script_classes": sorted({sc for c in cls_list for sc in c["script_mix"]}),
                "manuscript_count": sum(c["member_count"] for c in cls_list),
                "mean_tri_f1": round(
                    float(np.mean([c["mean_tri_f1"] for c in cls_list if c["mean_tri_f1"] is not None])), 4
                )
                if any(c["mean_tri_f1"] is not None for c in cls_list)
                else None,
            }
        )

    # Purity of clusters vs expert script_class
    purity_hits = sum(Counter(m["script_class"] for m in enriched_mss if m["cluster_id"] == cid).most_common(1)[0][1] for cid in range(eff_k))
    purity = round(purity_hits / max(1, len(enriched_mss)), 4)

    return {
        "manuscripts": enriched_mss,
        "clusters": clusters_out,
        "research_tracks": tracks,
        "pca": {
            "explained_variance": evr,
            "loadings": loadings,
            "silhouette": sil,
            "cluster_purity": purity,
            "n_clusters": eff_k,
        },
    }


def build_european_script_atlas(
    *,
    lines_per_ms: int = 10,
    benchmark_htr: bool = True,
    n_clusters: int = 6,
    data_root: Path = Path("data"),
) -> dict[str, Any]:
    """Pull stratified CATMuS/medieval + Early Modern samples, extract paleographic vectors, cluster, and benchmark."""
    import pyarrow.parquet as pq

    root = atlas_dir(data_root)
    samples_dir = root / "samples"
    cache_dir = root / "parquet_cache"

    from rediscover.ocr.adapters.kraken_daemon import transcribe_page_kraken_warm
    from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS

    catmus_model = KRAKEN_MODELS["latin_catmus"]["path"]
    manuscripts: list[dict[str, Any]] = []

    for shard in STRATIFIED_CATMUS_SHARDS:
        sid = shard["id"]
        pq_fp = cache_dir / f"{sid}.parquet"
        print(f"  [Atlas] Fetching {sid} ({shard['script_class']} · {shard['century']}th c. · {shard['language']})...", flush=True)
        try:
            _download_catmus_shard(shard["path"], pq_fp)
            tbl = pq.read_table(pq_fp, columns=["im", "text"])
        except Exception as exc:
            print(f"  [Atlas] WARN skipped {sid}: {exc}", flush=True)
            continue

        n_rows = tbl.num_rows
        if n_rows == 0:
            continue
        # Sample evenly across the manuscript so we capture genuine scribal texture
        step = max(1, n_rows // max(1, lines_per_ms * 2))
        indices = list(range(0, n_rows, step))

        ms_dir = samples_dir / sid
        ms_dir.mkdir(parents=True, exist_ok=True)

        vis_feats_list: list[dict[str, float]] = []
        sample_imgs: list[str] = []
        sample_texts: list[str] = []
        htr_f1s: list[float] = []
        htr_cers: list[float] = []
        htr_confs: list[float] = []

        im_col = tbl["im"]
        txt_col = tbl["text"]

        for r_idx in indices:
            if len(sample_imgs) >= lines_per_ms:
                break
            gt_line = str(txt_col[r_idx].as_py() or "").strip()
            if len(gt_line) < 12:
                continue
            im_obj = im_col[r_idx].as_py()
            raw_bytes = im_obj.get("bytes") if isinstance(im_obj, dict) else None
            if not raw_bytes:
                continue
            try:
                pil_im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            except Exception:
                continue
            bgr = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)
            if bgr.shape[0] < 16 or bgr.shape[1] < 60:
                continue
            out_fp = ms_dir / f"line_{len(sample_imgs):02d}.png"
            cv2.imwrite(str(out_fp), bgr)
            vis_feats_list.append(extract_visual_line_features(bgr))
            sample_imgs.append(f"samples/{sid}/{out_fp.name}")
            sample_texts.append(gt_line)

            # Benchmark Kraken CATMuS 1.6 on first 4 lines per MS (fast warm daemon!)
            if benchmark_htr and len(htr_f1s) < 4:
                try:
                    pg = transcribe_page_kraken_warm(
                        out_fp,
                        page_num=1,
                        model_path=catmus_model,
                        script="latin",
                        rtl=False,
                        decode_mode="greedy",
                        data_root=data_root,
                    )
                    pred = " ".join(ln.strip() for ln in (pg.text or "").splitlines() if ln.strip())
                    sc = score_prediction_vs_gt(pred, gt_line, "latin")
                    htr_f1s.append(float(sc["tri_f1"]))
                    htr_cers.append(float(sc["cer"]))
                    htr_confs.append(float(pg.confidence or 0.0))
                except Exception:
                    pass

        if not vis_feats_list:
            continue

        avg_vis = {k: round(float(np.mean([f[k] for f in vis_feats_list])), 4) for k in FEATURE_NAMES[:9]}
        txt_feat = extract_text_graphematic_features(sample_texts)

        manuscripts.append(
            {
                "id": sid,
                "source": "CATMuS/medieval",
                "shelfmark": shard["shelfmark"],
                "script_class": shard["script_class"],
                "script_name": SCRIPT_CLASS_NAMES.get(shard["script_class"], shard["script_class"]),
                "century": int(shard["century"]),
                "language": shard["language"],
                "region": shard["region"],
                "sample_count": len(sample_imgs),
                "sample_images": sample_imgs[:6],
                "sample_texts": sample_texts[:6],
                "features": {**avg_vis, **txt_feat},
                "benchmark": {
                    "model": "latin_catmus",
                    "tri_f1": round(float(np.mean(htr_f1s)), 4) if htr_f1s else None,
                    "cer": round(float(np.mean(htr_cers)), 4) if htr_cers else None,
                    "mean_conf": round(float(np.mean(htr_confs)), 4) if htr_confs else None,
                },
            }
        )

    # Append 17th-c. Early Modern European hands from local gold20_early_modern
    print("  [Atlas] Adding 17th-c. Early Modern European hands (CREMMA-MSS-17)...", flush=True)
    em_mss = _extract_early_modern_samples(data_root, samples_dir, max_folios=4, lines_per_folio=8)
    manuscripts.extend(em_mss)

    analyzed = cluster_and_analyze_atlas(manuscripts, n_clusters=n_clusters)
    atlas = {
        "version": 1,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "feature_names": FEATURE_NAMES,
        "feature_labels": FEATURE_LABELS,
        "script_names": SCRIPT_CLASS_NAMES,
        "script_colors": SCRIPT_COLORS,
        **analyzed,
    }
    save_script_atlas(atlas, data_root)
    return atlas


def recompute_and_benchmark_atlas(
    *,
    n_clusters: int = 6,
    run_medusa: bool = True,
    max_bench_lines: int = 3,
    data_root: Path = Path("data"),
) -> dict[str, Any]:
    """Re-extract clean parchment-de-masked 14-D features from cached line samples and benchmark Kraken + Medusa0.1Line-9B."""
    import os
    import tempfile

    from rediscover.ocr.adapters.kraken_daemon import transcribe_page_kraken_warm
    from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS
    from rediscover.ocr.line_arena import (
        _resolve_reachable_lemonade,
        _run_lemonade_single_line,
        lemonade_load_model,
        lemonade_unload_model,
    )

    root = atlas_dir(data_root)
    atlas = load_script_atlas(data_root)
    mss = atlas.get("manuscripts") or []
    if not mss:
        raise RuntimeError("No cached manuscripts in data/script_atlas/atlas.json")

    catmus_path = KRAKEN_MODELS["latin_catmus"]["path"]
    mccatmus_path = KRAKEN_MODELS["european_mccatmus"]["path"]

    # 1. Re-clean cached line PNGs (removes black CATMuS polygon borders!), re-extract 14-D features, and run padded Kraken
    for m in mss:
        ms_dir = root / "samples" / m["id"]
        pngs = sorted(ms_dir.glob("line_*.png"))
        vis_list: list[dict[str, float]] = []
        clean_paths: list[Path] = []
        for fp in pngs:
            bgr = cv2.imread(str(fp))
            if bgr is None:
                continue
            cleaned = clean_polygon_black_mask(bgr)
            cv2.imwrite(str(fp), cleaned)
            vis_list.append(extract_visual_line_features(cleaned))
            clean_paths.append(fp)
        if vis_list:
            avg_vis = {k: round(float(np.mean([f[k] for f in vis_list])), 4) for k in FEATURE_NAMES[:9]}
            txt_feat = extract_text_graphematic_features(m.get("sample_texts") or [])
            m["features"] = {**avg_vis, **txt_feat}

        # Benchmark Kraken on padded parchment canvas using legacy_segment=True (works reliably on single-line strips!)
        is_em = str(m.get("script_class", "")).startswith("EM_")
        model_path = mccatmus_path if is_em else catmus_path
        model_name = "european_mccatmus" if is_em else "latin_catmus"
        eval_script = "european" if is_em else "latin"

        texts = m.get("sample_texts") or []
        f1s, cers, confs = [], [], []
        for idx, fp in enumerate(clean_paths[:max_bench_lines]):
            if idx >= len(texts) or not texts[idx]:
                continue
            bgr = cv2.imread(str(fp))
            if bgr is None:
                continue
            # Pad with median parchment tone so Kraken's segmenter cleanly captures the single line!
            parch = [int(v) for v in np.percentile(bgr.reshape(-1, 3), 75, axis=0)]
            padded = cv2.copyMakeBorder(bgr, 48, 48, 48, 48, cv2.BORDER_CONSTANT, value=parch)
            fd, tname = tempfile.mkstemp(suffix=".png", prefix="atlas_pad_")
            os.close(fd)
            tp = Path(tname)
            try:
                cv2.imwrite(str(tp), padded)
                pg = transcribe_page_kraken_warm(
                    tp,
                    page_num=1,
                    model_path=model_path,
                    script=eval_script,
                    rtl=False,
                    legacy_segment=True,
                    decode_mode="greedy",
                    data_root=data_root,
                )
                pred = " ".join(ln.strip() for ln in (pg.text or "").splitlines() if ln.strip())
                sc = score_prediction_vs_gt(pred, texts[idx], eval_script)
                f1s.append(float(sc["tri_f1"]))
                cers.append(float(sc["cer"]))
                confs.append(float(pg.confidence or 0.0))
            except Exception:
                pass
            finally:
                tp.unlink(missing_ok=True)

        if f1s:
            m["benchmark"] = {
                "model": model_name,
                "tri_f1": round(float(np.mean(f1s)), 4),
                "cer": round(float(np.mean(cers)), 4),
                "mean_conf": round(float(np.mean(confs)), 4),
            }
        print(
            f"  [Rebench] {m['id']:22s} ({m['script_class']:11s} {m['century']:2d}c) -> "
            f"{model_name}: f1={m.get('benchmark',{}).get('tri_f1')} cer={m.get('benchmark',{}).get('cer')}",
            flush=True,
        )

    # 2. Optional Medusa0.1Line-9B benchmark across all 20 European manuscripts (1 GPU model load -> 2 lines/MS -> unload!)
    if run_medusa:
        lem_url = _resolve_reachable_lemonade()
        try:
            print("  [Rebench] Loading Medusa0.1Line-9B on Vulkan GPU for cross-style HTR benchmark...", flush=True)
            lemonade_load_model("Medusa0.1Line-9B", lemonade_url=lem_url)
            for m in mss:
                ms_dir = root / "samples" / m["id"]
                pngs = sorted(ms_dir.glob("line_*.png"))[:2]
                texts = m.get("sample_texts") or []
                eval_script = "european" if str(m.get("script_class", "")).startswith("EM_") else "latin"
                mf1s, mcers = [], []
                for idx, fp in enumerate(pngs):
                    if idx >= len(texts) or not texts[idx]:
                        continue
                    fake_item = {
                        "script": eval_script,
                        "region": m.get("region", ""),
                        "century": f"{m.get('century', '')}th c.",
                    }
                    pred, _sec, err = _run_lemonade_single_line(
                        fake_item,
                        fp,
                        model_id="Medusa0.1Line-9B",
                        mode="ocr_direct",
                        lemonade_url=lem_url,
                    )
                    if not err and pred:
                        sc = score_prediction_vs_gt(pred, texts[idx], eval_script)
                        mf1s.append(float(sc["tri_f1"]))
                        mcers.append(float(sc["cer"]))
                if mf1s:
                    m.setdefault("benchmark", {})["medusa_tri_f1"] = round(float(np.mean(mf1s)), 4)
                    m.setdefault("benchmark", {})["medusa_cer"] = round(float(np.mean(mcers)), 4)
                    print(
                        f"    [Medusa] {m['id']:22s} ({m['script_class']:11s} {m['century']:2d}c) -> "
                        f"f1={m['benchmark']['medusa_tri_f1']:.3f} cer={m['benchmark']['medusa_cer']:.3f}",
                        flush=True,
                    )
        finally:
            lemonade_unload_model("Medusa0.1Line-9B", lemonade_url=lem_url)

    analyzed = cluster_and_analyze_atlas(mss, n_clusters=n_clusters)
    atlas.update(analyzed)
    save_script_atlas(atlas, data_root)
    return atlas


EUROPEAN_STYLE_ROUTES: dict[str, dict[str, Any]] = {
    "medieval_bookhand": {
        "label": "Medieval Bookhand (Carolingian / Praegothica / Textualis / Humanistica)",
        "kraken_presets": ("latin_catmus",),
        "stage3e_model": "Medusa0.1Line-9B",
        "script_classes": {"Car", "Pra", "Tex", "Sem", "Hum", "Unc"},
    },
    "german_kanzlei": {
        "label": "Early New High German Kanzleischrift & Gothic Charters (13th–17th c.)",
        "kraken_presets": ("german_kanzlei_ft", "latin_catmus"),
        "stage3e_model": "Medusa0.1Line-9B",
        "script_classes": {"Got_Doc_Scr", "Hyb", "Cur"},
    },
    "western_early_modern": {
        "label": "Western European Correspondence & Secretary Hand (17th–18th c.)",
        "kraken_presets": ("european_mccatmus",),
        "stage3e_model": "LightOnOCR-3-4B",
        "script_classes": {"EM_Curs", "EM_Sec"},
    },
    "german_kurrent": {
        "label": "German Kurrent / Archival Registers (18th–20th c.)",
        "kraken_presets": ("german_kurrent_ft", "european_mccatmus"),
        "stage3e_model": "LightOnOCR-3-1B-German-Kurrent",
        "script_classes": {"EM_Kurrent"},
    },
}


def extract_page_visual_features(img_bgr: np.ndarray, max_strips: int = 5) -> dict[str, float]:
    """Sample up to `max_strips` ink-dense horizontal line bands from a full page and average their 9 visual features."""
    if img_bgr is None or img_bgr.size == 0:
        return {k: 0.0 for k in FEATURE_NAMES[:9]}
    h, w = img_bgr.shape[:2]
    # If already a single cropped line strip, run directly!
    if h <= 220 or (w / max(1.0, float(h))) >= 3.2:
        return extract_visual_line_features(img_bgr)

    # Crop central 80% to avoid scanner borders & find ink-dense horizontal bands
    y0, y1 = int(h * 0.10), int(h * 0.90)
    x0, x1 = int(w * 0.08), int(w * 0.92)
    roi = img_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=19.0)
    diff = np.clip(bg.astype(np.float32) - gray.astype(np.float32), 0, 255)
    row_energy = diff.mean(axis=1)
    band_h = max(48, min(110, roi.shape[0] // 14))

    # Pick evenly spaced high-energy bands
    strips: list[np.ndarray] = []
    step = max(band_h, (roi.shape[0] - band_h) // max(1, max_strips * 2))
    scored: list[tuple[float, int]] = []
    for by in range(0, max(1, roi.shape[0] - band_h), step):
        scored.append((float(row_energy[by : by + band_h].mean()), by))
    scored.sort(key=lambda t: -t[0])
    for _en, by in scored[:max_strips]:
        strips.append(roi[by : by + band_h, :])

    if not strips:
        return extract_visual_line_features(roi)
    feats = [extract_visual_line_features(st) for st in strips]
    return {k: round(float(np.mean([f[k] for f in feats])), 4) for k in FEATURE_NAMES[:9]}


def _ms_route_bucket(ms: dict[str, Any]) -> str:
    sc = str(ms.get("script_class") or "")
    cent = int(ms.get("century") or 14)
    if sc == "EM_Kurrent":
        return "german_kurrent" if cent >= 18 else "german_kanzlei"
    if sc in {"EM_Curs", "EM_Sec"}:
        return "western_early_modern"
    if sc in {"Got_Doc_Scr", "Hyb", "Cur"}:
        return "german_kanzlei"
    return "medieval_bookhand"


def predict_european_script_route(
    image_or_path: Path | str | np.ndarray,
    *,
    data_root: Path = Path("data"),
    atlas_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify an unseen European manuscript into its paleographic style-track and return the optimal Kraken + GPU model pair."""
    if isinstance(image_or_path, np.ndarray):
        bgr = image_or_path
    else:
        bgr = cv2.imread(str(image_or_path))
    if bgr is None or bgr.size == 0:
        raise ValueError("Could not read manuscript image for paleographic routing.")

    atlas = atlas_override if atlas_override is not None else load_script_atlas(data_root)
    mss = atlas.get("manuscripts") or []
    if not mss:
        return {
            "recommended_track": "western_early_modern",
            "label": EUROPEAN_STYLE_ROUTES["western_early_modern"]["label"],
            "kraken_preset": "european_mccatmus",
            "stage3e_model": "LightOnOCR-3-4B",
            "confidence": 0.0,
            "track_scores": {},
            "nearest_manuscripts": [],
            "visual_features": {},
        }

    vis_keys = FEATURE_NAMES[:9]
    q_feats = extract_page_visual_features(bgr)
    q_vec = np.array([float(q_feats.get(k, 0.0)) for k in vis_keys], dtype=np.float64)

    X = np.array([[float(m["features"].get(k, 0.0)) for k in vis_keys] for m in mss], dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)

    Z = (X - mu) / sd
    qz = (q_vec - mu) / sd
    qz_n = qz / max(1e-8, float(np.linalg.norm(qz)))
    Zn = Z / np.maximum(1e-8, np.linalg.norm(Z, axis=1, keepdims=True))
    sims = Zn @ qz_n

    # Nearest individual manuscripts
    top_idx = np.argsort(-sims)[:4]
    nearest = [
        {
            "id": mss[j]["id"],
            "shelfmark": mss[j]["shelfmark"],
            "script_class": mss[j]["script_class"],
            "century": mss[j]["century"],
            "track": _ms_route_bucket(mss[j]),
            "similarity": round(float(sims[j]), 3),
        }
        for j in top_idx
    ]

    # Centroid similarity per European track
    by_track: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(mss):
        by_track[_ms_route_bucket(m)].append(i)

    track_scores: dict[str, float] = {}
    for tk, idxs in by_track.items():
        cent_z = Z[idxs].mean(axis=0)
        cent_n = cent_z / max(1e-8, float(np.linalg.norm(cent_z)))
        # Blend centroid cosine + top-1 member cosine for crisp separation
        best_mem = float(max(sims[i] for i in idxs))
        track_scores[tk] = round(0.65 * float(np.dot(cent_n, qz_n)) + 0.35 * best_mem, 4)

    ranked = sorted(track_scores.items(), key=lambda kv: -kv[1])
    best_track, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    conf = round(max(0.0, min(1.0, 0.5 + (best_score - second_score) * 1.2 + max(0.0, best_score) * 0.35)), 3)

    route_cfg = EUROPEAN_STYLE_ROUTES[best_track]
    chosen_preset = route_cfg["kraken_presets"][-1]
    try:
        from rediscover.ocr.adapters.kraken_wsl import is_wsl_kraken_model_installed

        for cand in route_cfg["kraken_presets"]:
            if is_wsl_kraken_model_installed(cand):
                chosen_preset = cand
                break
    except Exception:
        chosen_preset = route_cfg["kraken_presets"][0]

    return {
        "recommended_track": best_track,
        "label": route_cfg["label"],
        "kraken_preset": chosen_preset,
        "stage3e_model": route_cfg["stage3e_model"],
        "confidence": conf,
        "track_scores": track_scores,
        "nearest_manuscripts": nearest,
        "visual_features": q_feats,
    }
