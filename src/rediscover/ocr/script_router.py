"""Fast, Minimal Multi-Script Visual + Text Model Router & Training-Data Sorter.

Pure NumPy + OpenCV (zero PyTorch/GPU/WSL2 dependencies; runs in ~5-15 ms/line on CPU).

Two lightweight stages:
  1. Visual Line/Page Router (`PaleographicRouterModel`):
     - Extracts a 43-D scale-invariant paleographic fingerprint per line strip:
       9 ductus metrics + 8-bin oriented stroke histogram + 12-bin vertical ink profile
       + 10 diacritic/dot/ligature/loop topology descriptors + 4 texture/cadence cues.
     - Automatically removes blue mats / dark scanner frames and detects 2-column layouts
       (e.g., bilingual Greek-Latin codices) so both columns are sliced and routed separately.
     - Multi-task tiny MLP (43 -> 128 -> 64 [L2 scribe embedding] -> 4 heads):
         * `route`   : 10-way specialist fine-tune / engine selector
         * `script`  : multi-label sigmoid over {hebrew, arabic, greek, latin}
                       (trained with synthetic stitched mixed-script lines!)
         * `region`  : 5-way macro-region classifier
         * `century` : continuous century estimator (-3..20)
         * `scribe`  : 64-D normalized paleographic embedding for nearest-hand / author matching
                       and strict zero-scribe-leakage dataset splitting.

  2. Micro Text Language, Code-Switching & Transliteration Sorter (`TextLanguageSorter`):
     - Unicode script composition profiler + character 2-4-gram log-odds classifier.
     - Separates same-script languages (e.g. Hebrew vs Judaeo-Arabic, Arabic vs Persian,
       Latin vs French vs Early New High German vs Modern German), flags mixed-script lines,
       inline code-switching, and allographic transliterations.
     - Combines Stage 1 + Stage 2 in `sort_training_item()` to clean and bucket incoming
       heterogeneous corpora before HTR fine-tuning.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rediscover.ocr.script_atlas import clean_polygon_black_mask

# ---------------------------------------------------------------------------
# 1. Canonical Route, Script, and Region Taxonomies
# ---------------------------------------------------------------------------

SCRIPT_FAMILIES: tuple[str, ...] = (
    "hebrew",
    "arabic",
    "greek",
    "latin",
    "syriac",
    "coptic",
    "ethiopic",
    "armenian",
    "cyrillic",
    "devanagari",
    "tibetan",
    "glagolitic",
)

REGION_CLASSES: tuple[str, ...] = (
    "egypt_levant",
    "maghreb",
    "western_europe",
    "german_swiss",
    "eastern_med_byz",
    "horn_of_africa",
    "caucasus",
    "slavic_balkans",
    "south_asia_iran",
)

ROUTER_ROUTES: dict[str, dict[str, Any]] = {
    "hebrew_genizah": {
        "label": "Cairo Genizah Hebrew / Judaeo-Arabic (Documentary & Semi-Cursive)",
        "script": "hebrew",
        "region": "egypt_levant",
        "default_century": 11.5,
        "kraken_preset": "hebrew_genizah_ppocrv6_ft",
        "commercial_preset": "hebrew_commercial_ppocrv6_ft",
        "kraken_fallback": "hebrew_genizah_ft",
        "vlm_rescue": None,
        "rtl": True,
    },
    "arabic_documentary": {
        "label": "Premodern Documentary Arabic (Eastern Egyptian / Genizah Cursive)",
        "script": "arabic",
        "region": "egypt_levant",
        "default_century": 11.5,
        "kraken_preset": "arabic_documentary_ppocrv6_ft",
        "commercial_preset": "arabic_naskh_ppocrv6_ft",
        "kraken_fallback": "arabic_documentary_ft",
        "vlm_rescue": None,
        "rtl": True,
    },
    "arabic_maghrebi": {
        "label": "Maghrebi Arabic Codices (North Africa / Andalusia, 17th-19th c.)",
        "script": "arabic",
        "region": "maghreb",
        "default_century": 18.0,
        "kraken_preset": "arabic_documentary_ppocrv6_ft",
        "commercial_preset": "arabic_naskh_ppocrv6_ft",
        "kraken_ensemble": "arabic_tarima",
        "kraken_fallback": "arabic_tarima",
        "vlm_rescue": None,
        "rtl": True,
    },
    "arabic_naskh": {
        "label": "Classical Arabic Naskh / Ruq'ah Bookhand & Letters",
        "script": "arabic",
        "region": "egypt_levant",
        "default_century": 17.0,
        "kraken_preset": "arabic_naskh_ppocrv6_ft",
        "commercial_preset": "arabic_naskh_ppocrv6_ft",
        "kraken_fallback": "arabic_muharaf",
        "vlm_rescue": "Gemma-4-26B-A4B-it-MTP-GGUF",
        "rtl": True,
    },
    "greek_papyrus": {
        "label": "Ancient Greek Papyri (Ptolemaic / Roman Cursive)",
        "script": "greek",
        "region": "egypt_levant",
        "default_century": -3.0,
        "kraken_preset": "greek_papyrus_ppocrv6_ft",
        "commercial_preset": "greek_papyrus_commercial_ppocrv6_ft",
        "kraken_fallback": "greek_papyrus_ft",
        "vlm_rescue": None,
        "rtl": False,
    },
    "greek_byzantine": {
        "label": "Byzantine & Renaissance Greek Minuscule Codices (9th-16th c.)",
        "script": "greek",
        "region": "eastern_med_byz",
        "default_century": 13.0,
        "kraken_preset": "greek_byz_ren_ppocrv6_ft",
        "commercial_preset": "greek_byz_ren_ppocrv6_ft",
        "kraken_fallback": "greek_byz_ren_commercial_ft",
        "vlm_rescue": None,
        "rtl": False,
    },
    "greek_uncial": {
        "label": "Late Antique & Early Byzantine Greek Majuscule Uncial (4th-10th c.)",
        "script": "greek",
        "region": "eastern_med_byz",
        "default_century": 6.5,
        "kraken_preset": "ppocrv6_multilingual",
        "commercial_preset": "ppocrv6_multilingual",
        "kraken_fallback": "greek_minuscule",
        "vlm_rescue": "Gemma-4-26B",
        "rtl": False,
    },
    "latin_medieval": {
        "label": "Medieval Latin & Romance Bookhands (9th-15th c., Carolingian/Gothic/Humanist)",
        "script": "latin",
        "region": "western_europe",
        "default_century": 13.0,
        "kraken_preset": "latin_gothic_mufi_ppocrv6_ft",
        "commercial_preset": "latin_gothic_mufi_ppocrv6_ft",
        "kraken_fallback": "latin_catmus",
        "vlm_rescue": "Medusa0.1Line-9B",
        "rtl": False,
    },
    "european_early_modern": {
        "label": "Early Modern European Correspondence & Secretary Hand (17th-18th c.)",
        "script": "latin",
        "region": "western_europe",
        "default_century": 17.0,
        "kraken_preset": "european_vernacular_em_ppocrv6_ft",
        "commercial_preset": "european_vernacular_em_commercial_ft",
        "kraken_fallback": "european_mccatmus",
        "vlm_rescue": "LightOnOCR-3-4B",
        "rtl": False,
    },
    "western_humanist_16c": {
        "label": "16th-c. Western Humanist Latin Correspondence (Bullinger / Gwalther)",
        "script": "latin",
        "region": "german_swiss",
        "default_century": 15.6,
        "kraken_preset": "western_humanist_16c_ppocrv6_ft",
        "commercial_preset": "western_humanist_16c_ppocrv6_ft",
        "kraken_fallback": "western_early_modern_ft",
        "vlm_rescue": "LightOnOCR-3-4B",
        "rtl": False,
    },
    "german_kanzlei": {
        "label": "Early New High German Kanzleischrift & Charters (15th-17th c.)",
        "script": "latin",
        "region": "german_swiss",
        "default_century": 16.0,
        "kraken_preset": "german_kanzlei_commercial_ppocrv6_ft",
        "commercial_preset": "german_kanzlei_commercial_ppocrv6_ft",
        "kraken_fallback": "german_kanzlei_ppocrv6_ft",
        "vlm_rescue": "Medusa0.1Line-9B",
        "rtl": False,
    },
    "german_kurrent": {
        "label": "German Kurrent / Archival Registers (18th-20th c.)",
        "script": "latin",
        "region": "german_swiss",
        "default_century": 19.0,
        "kraken_preset": "german_kurrent_ppocrv6_ft",
        "commercial_preset": "german_kurrent_ppocrv6_ft",
        "kraken_fallback": "ppocrv6_multilingual",
        "vlm_rescue": "LightOnOCR-3-1B-German-Kurrent",
        "rtl": False,
    },
    "syriac_codex": {
        "label": "Classical Syriac Manuscripts (Estrangelo / Serto / East Syriac)",
        "script": "syriac",
        "region": "egypt_levant",
        "default_century": 15.0,
        "kraken_preset": "syriac_codex_ppocrv6_ft",
        "commercial_preset": "syriac_codex_commercial_ft",
        "kraken_fallback": "syriac_sophro_mhiro",
        "vlm_rescue": None,
        "rtl": True,
        "ocr_supported": True,
    },
    "slavonic_cyrillic": {
        "label": "Old Church Slavonic / Historic Cyrillic Uncial & Semi-Uncial (11th-16th c.)",
        "script": "cyrillic",
        "region": "slavic_balkans",
        "default_century": 14.0,
        "kraken_preset": "slavonic_cyrillic",
        "commercial_preset": "slavonic_cyrillic",
        "kraken_fallback": "ppocrv6_multilingual",
        "vlm_rescue": None,
        "rtl": False,
        "ocr_supported": True,
    },
    "coptic_codex": {
        "label": "Coptic Manuscripts (Sahidic & Bohairic Uncial Codices)",
        "script": "coptic",
        "region": "egypt_levant",
        "default_century": 11.0,
        "kraken_preset": "coptic_commercial_ppocrv6_ft_synth_v1",
        "commercial_preset": "coptic_commercial_ppocrv6_ft_synth_v1",
        "kraken_fallback": "coptic_commercial_ft",
        "vlm_rescue": None,
        "rtl": False,
        "ocr_supported": True,
    },
    "ethiopic_geez": {
        "label": "Ethiopic / Ge'ez Manuscripts (Fidel Bookhand)",
        "script": "ethiopic",
        "region": "horn_of_africa",
        "default_century": 16.5,
        "kraken_preset": "ethiopic_geez_ppocrv6_ft",
        "commercial_preset": "ethiopic_geez_ppocrv6_ft",
        "kraken_fallback": "ethiopic_ppocrv6",
        "vlm_rescue": None,
        "rtl": False,
        "ocr_supported": True,
    },
    "armenian_bolorgir": {
        "label": "Classical Armenian Manuscripts (Bolorgir / Notrgir / Erkatagir)",
        "script": "armenian",
        "region": "caucasus",
        "default_century": 15.0,
        "kraken_preset": "armenian_codex_ppocrv6_ft",
        "commercial_preset": "ppocrv6_multilingual",
        "kraken_fallback": "armenian_codex_ft",
        "vlm_rescue": None,
        "rtl": False,
        "ocr_supported": True,
    },
    "sanskrit_devanagari": {
        "label": "Sanskrit / Indic Palm-Leaf & Devanagari Manuscripts",
        "script": "devanagari",
        "region": "south_asia_iran",
        "default_century": 14.5,
        "kraken_preset": "sanskrit_devanagari_ft",
        "commercial_preset": "sanskrit_devanagari_ccby_ft",
        "kraken_fallback": "sanskrit_devanagari_ccby_ft",
        "vlm_rescue": None,
        "rtl": False,
        "ocr_supported": True,
    },
    # Wave 7 / Router v2 expansion (+6 paleographic & frontier routes -> 24 total!)
    "persian_nastaliq": {
        "label": "Classical Persian Nasta'liq Manuscripts (Poetry, Medicine & Chronicles)",
        "script": "arabic",
        "region": "south_asia_iran",
        "default_century": 16.0,
        "kraken_preset": "persian_nastaliq_ppocrv6_ft",
        "commercial_preset": "persian_nastaliq_commercial_ppocrv6_ft_synth_v1",
        "kraken_fallback": "arabic_muharaf",
        "vlm_rescue": "Gemma-4-26B-A4B-it-MTP-GGUF",
        "rtl": True,
        "ocr_supported": True,
    },
    "ottoman_riqah": {
        "label": "Ottoman Turkish Riq'a, Chancery & Medical Manuscripts (16th-20th c.)",
        "script": "arabic",
        "region": "eastern_med_byz",
        "default_century": 18.5,
        "kraken_preset": "ottoman_riqah_ppocrv6_ft",
        "commercial_preset": "arabic_naskh_ppocrv6_ft",
        "kraken_fallback": "arabic_muharaf",
        "vlm_rescue": "Gemma-4-26B-A4B-it-MTP-GGUF",
        "rtl": True,
        "ocr_supported": True,
    },
    "hebrew_square_rashi_print": {
        "label": "Medieval Hebrew Square Codices, Rashi Script & Early Print",
        "script": "hebrew",
        "region": "western_europe",
        "default_century": 15.0,
        "kraken_preset": "hebrew_codex_biblia_ft",
        "commercial_preset": "hebrew_commercial_ppocrv6_ft",
        "kraken_fallback": "hebrew_commercial_ppocrv6_ft",
        "vlm_rescue": None,
        "rtl": True,
        "ocr_supported": True,
    },
    "modern_cursive_19_20c": {
        "label": "Modern European Cursive Correspondence & Notebooks (19th-20th c.)",
        "script": "latin",
        "region": "western_europe",
        "default_century": 19.5,
        "kraken_preset": "modern_cursive_ppocrv6_ft",
        "commercial_preset": "modern_cursive_ppocrv6_ft",
        "kraken_fallback": "ppocrv6_multilingual",
        "vlm_rescue": None,
        "rtl": False,
        "ocr_supported": True,
    },
    "tibetan_uchen": {
        "label": "Classical Tibetan Pechas & Manuscripts (Uchen / Betsug / Drutsa / Sowa Rigpa)",
        "script": "tibetan",
        "region": "south_asia_iran",
        "default_century": 17.0,
        "kraken_preset": "tibetan_pecha_ccby_ft",
        "commercial_preset": "tibetan_pecha_ccby_ft",
        "kraken_fallback": "tibetan_pecha_ccby_ft",
        "vlm_rescue": "Gemma-4-26B-A4B-it-MTP-GGUF",
        "rtl": False,
        "ocr_supported": True,
    },
    "glagolitic": {
        "label": "Medieval & Early Printed Croatian Glagolitic (14th-16th c.)",
        "script": "glagolitic",
        "region": "slavic_balkans",
        "default_century": 14.5,
        "kraken_preset": "slavonic_glagolitic",
        "commercial_preset": "slavonic_glagolitic",
        "kraken_fallback": "slavonic_cyrillic",
        "vlm_rescue": None,
        "rtl": False,
        "ocr_supported": True,
    },
    # Wave 8 / Router v3 expansion (26 routes total!)
    "german_fraktur_print": {
        "label": "Early Modern & 18th-20th c. German Fraktur / Schwabacher Print & Playbills",
        "script": "latin",
        "region": "german_swiss",
        "default_century": 18.5,
        "kraken_preset": "ppocrv6_multilingual",
        "commercial_preset": "ppocrv6_multilingual",
        "kraken_fallback": "latin_gothic_mufi_ppocrv6_ft",
        "vlm_rescue": None,
        "rtl": False,
        "ocr_supported": True,
    },
    "modern_typewriter_print": {
        "label": "19th-20th c. Typewritten Letters, Forms & Mixed-Stamp Carbon Copies",
        "script": "latin",
        "region": "western_europe",
        "default_century": 19.3,
        "kraken_preset": "ppocrv6_multilingual",
        "commercial_preset": "ppocrv6_multilingual",
        "kraken_fallback": "modern_cursive_ppocrv6_ft",
        "vlm_rescue": None,
        "rtl": False,
        "ocr_supported": True,
    },
}


def resolve_preset_for_route(route: str, *, commercial_only: bool = False) -> str:
    """Resolve the best Kraken preset ID for a visual router route, respecting `commercial_only`."""
    cfg = ROUTER_ROUTES.get(route) or {}
    if commercial_only:
        return str(cfg.get("commercial_preset") or cfg.get("kraken_preset") or "ppocrv6_multilingual")
    return str(cfg.get("kraken_preset") or "ppocrv6_multilingual")

ROUTE_NAMES: tuple[str, ...] = tuple(ROUTER_ROUTES.keys())

VISUAL_FEATURE_NAMES: tuple[str, ...] = (
    # Core 9 ductus metrics
    "ink_density",
    "stroke_thickness_norm",
    "slant_deg",
    "verticality_ratio",
    "angularity",
    "asc_desc_ratio",
    "aspect_compress",
    "inter_glyph_gap_norm",
    "stroke_complexity",
    # 8-bin oriented gradient histogram (0..180 deg)
    "hog_0",
    "hog_1",
    "hog_2",
    "hog_3",
    "hog_4",
    "hog_5",
    "hog_6",
    "hog_7",
    # 12-bin vertical ink profile (top -> bottom of normalized line)
    "vprof_0",
    "vprof_1",
    "vprof_2",
    "vprof_3",
    "vprof_4",
    "vprof_5",
    "vprof_6",
    "vprof_7",
    "vprof_8",
    "vprof_9",
    "vprof_10",
    "vprof_11",
    # 10 diacritic, ligature, loop & run-length topology metrics
    "tiny_dot_ratio",
    "dots_above_ratio",
    "dots_below_ratio",
    "wide_ligature_ratio",
    "p90_cc_width_norm",
    "hole_euler_density",
    "top_vs_bottom_ink_ratio",
    "horiz_run_p80_norm",
    "vert_run_p80_norm",
    "horiz_transition_density",
    # 4 stroke-width variation, contrast & cadence features
    "stroke_thickness_cv",
    "ink_contrast_p90",
    "cc_height_cv",
    "baseline_continuity",
)

N_VISUAL_FEATURES: int = len(VISUAL_FEATURE_NAMES)


def default_router_model_dir(data_root: Path = Path("data")) -> Path:
    d = data_root / "models" / "script_router"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------
# 2. Fast 43-D Paleographic Line Feature Extractor & 2-Column Page Slicer
# ---------------------------------------------------------------------------


def read_image_unicode(path: Path | str) -> np.ndarray | None:
    """Windows-safe image reader supporting non-ASCII Unicode paths (e.g. Greek ΧΦ53, ÖNB, Arabic)."""
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return cv2.imread(str(path))


def _run_lengths_1d(mask_2d: np.ndarray, axis: int) -> np.ndarray:
    """Fast vectorized positive run-length extraction along rows (axis=1) or cols (axis=0)."""
    arr = mask_2d if axis == 1 else mask_2d.T
    if arr.size == 0:
        return np.empty(0, dtype=np.int32)
    padded = np.pad(arr.astype(np.int8), ((0, 0), (1, 1)), mode="constant", constant_values=0)
    diffs = np.diff(padded, axis=1)
    starts = np.argwhere(diffs == 1)
    ends = np.argwhere(diffs == -1)
    if len(starts) == 0 or len(starts) != len(ends):
        return np.empty(0, dtype=np.int32)
    return (ends[:, 1] - starts[:, 1]).astype(np.int32)


def extract_rich_line_features(img_bgr: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Compute a 43-D scale-invariant paleographic fingerprint from a cropped line strip.

    Returns `(vec_43_float32, meta_dict)` where `meta_dict` carries `ink_fraction` and `valid`.
    """
    zeros = np.zeros(N_VISUAL_FEATURES, dtype=np.float32)
    if img_bgr is None or img_bgr.size == 0:
        return zeros, {"valid": 0.0, "ink_fraction": 0.0}

    cleaned = clean_polygon_black_mask(img_bgr)
    gray = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY) if cleaned.ndim == 3 else cleaned.copy()
    h, w = gray.shape[:2]
    if h < 10 or w < 24:
        return zeros, {"valid": 0.0, "ink_fraction": 0.0}

    # Normalize line height to 64px for fast (~5ms) scale-invariant descriptors
    target_h = 64
    scale = float(target_h) / float(h)
    norm_w = max(32, min(1400, int(round(w * scale))))
    gray = cv2.resize(
        gray,
        (norm_w, target_h),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
    )

    # Local illumination leveling
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=11.0)
    diff_f = bg.astype(np.float32) - gray.astype(np.float32)
    diff_pos = np.clip(diff_f, 0.0, 255.0)
    p95_val = float(np.percentile(diff_pos, 95))
    p99_val = float(np.percentile(diff_pos, 99))
    contrast_p90 = max(p95_val, p99_val * 0.55) / 255.0

    # Reject genuinely blank / low-contrast strips early (while preserving thin ballpoint/fountain pen lines!)
    if p95_val < 11.5 and p99_val < 22.0:
        return zeros, {"valid": 0.0, "ink_fraction": 0.0, "contrast_p90": contrast_p90}

    flat = cv2.normalize(
        gray.astype(np.float32) - bg.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)
    _, inv = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Remove single-pixel speckle while keeping Arabic diacritic dots (2-4px at 64px height!)
    ink_bin = (inv > 0).astype(np.uint8)
    total_ink = int(ink_bin.sum())
    ink_frac = float(total_ink) / float(max(1, target_h * norm_w))
    if total_ink < 35 or ink_frac < 0.005 or ink_frac > 0.65:
        return zeros, {"valid": 0.0, "ink_fraction": ink_frac, "contrast_p90": contrast_p90}

    # Trim empty left/right margins to active ink span so tight single-line crops and full-page strips match!
    col_sums = ink_bin.sum(axis=0)
    active_cols = np.where(col_sums > 0)[0]
    if len(active_cols) >= 20:
        x_l = max(0, int(active_cols[0]) - 2)
        x_r = min(norm_w, int(active_cols[-1]) + 3)
        if (x_r - x_l) >= 24:
            ink_bin = ink_bin[:, x_l:x_r]
            flat = flat[:, x_l:x_r]
            norm_w = ink_bin.shape[1]
            total_ink = int(ink_bin.sum())
            ink_frac = float(total_ink) / float(max(1, target_h * norm_w))
            if total_ink < 35 or ink_frac > 0.72:
                return zeros, {"valid": 0.0, "ink_fraction": ink_frac, "contrast_p90": contrast_p90}

    # Horizontal ink projection -> core x-height band & 12-bin vertical profile
    row_proj = ink_bin.sum(axis=1).astype(np.float64)
    peak = float(row_proj.max())
    core_rows = np.where(row_proj >= 0.35 * peak)[0]
    if len(core_rows) >= 5:
        y_top, y_bot = int(core_rows[0]), int(core_rows[-1])
    else:
        y_top, y_bot = int(target_h * 0.25), int(target_h * 0.75)
    x_height = max(6, y_bot - y_top + 1)

    core_band = ink_bin[y_top : y_bot + 1, :]
    ink_density = float(core_band.mean())
    core_ink = int(core_band.sum())
    asc_desc_ratio = float(max(0, total_ink - core_ink)) / float(max(1, total_ink))

    # 12-bin vertical profile aligned around the vertical ink centroid so slight crop shifts don't distort
    y_coords = np.arange(target_h, dtype=np.float64)
    y_cent = float((row_proj * y_coords).sum() / max(1.0, row_proj.sum()))
    shift = int(round((target_h * 0.5) - y_cent))
    shifted_proj = np.zeros_like(row_proj)
    for r in range(target_h):
        nr = r + shift
        if 0 <= nr < target_h:
            shifted_proj[nr] = row_proj[r]
    vprof = np.zeros(12, dtype=np.float32)
    edges = np.linspace(0, target_h, 13)
    s_tot = float(shifted_proj.sum()) + 1e-6
    for bi in range(12):
        a, b = int(round(edges[bi])), int(round(edges[bi + 1]))
        vprof[bi] = float(shifted_proj[a:max(a + 1, b)].sum()) / s_tot

    # Top vs bottom ink balance inside the core band (Hebrew ceiling-heavy > 1.0 vs Arabic baseline-heavy < 1.0)
    mid_y = (y_top + y_bot) // 2
    upper_core_ink = float(ink_bin[y_top : mid_y + 1, :].sum())
    lower_core_ink = float(ink_bin[mid_y + 1 : y_bot + 1, :].sum())
    top_vs_bottom = math.log((upper_core_ink + 5.0) / (lower_core_ink + 5.0))

    # Distance transform -> stroke thickness & thick-thin modulation CV
    dist = cv2.distanceTransform(ink_bin, cv2.DIST_L2, 3)
    dvals = dist[ink_bin > 0]
    if len(dvals) >= 10:
        stroke_w = float(np.percentile(dvals, 75) * 2.0)
        stroke_thickness_cv = float(np.std(dvals) / max(1e-4, float(np.mean(dvals))))
    else:
        stroke_w = 2.0
        stroke_thickness_cv = 0.0
    stroke_thickness_norm = stroke_w / float(x_height)

    # Oriented Sobel gradients -> slant, verticality, and 8-bin HOG (0..180 deg)
    gx = cv2.Sobel(flat, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(flat, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    dilated = cv2.dilate(ink_bin, np.ones((3, 3), np.uint8)) > 0
    edge_mask = (mag > np.percentile(mag, 82)) & dilated

    hog = np.zeros(8, dtype=np.float32)
    if int(edge_mask.sum()) >= 20:
        ang_grad = np.degrees(np.arctan2(gy[edge_mask], gx[edge_mask]))  # -180..180
        # Stroke tangent angle in [0, 180)
        tangent_180 = (ang_grad + 90.0) % 180.0
        w_mag = mag[edge_mask]
        bins = np.clip((tangent_180 / 22.5).astype(np.int32), 0, 7)
        for bi in range(8):
            hog[bi] = float(w_mag[bins == bi].sum())
        hog_sum = float(hog.sum()) + 1e-6
        hog /= hog_sum

        slant_samples = ((ang_grad + 90.0) % 180.0) - 90.0
        vert_dev = np.where(slant_samples >= 0, 90.0 - slant_samples, -90.0 - slant_samples)
        near_vert = np.abs(vert_dev) <= 42.0
        slant_deg = (
            float(np.average(vert_dev[near_vert], weights=w_mag[near_vert]))
            if int(near_vert.sum()) >= 10
            else 0.0
        )
        v_energy = float(np.abs(gx[edge_mask]).sum())
        h_energy = float(np.abs(gy[edge_mask]).sum())
        verticality_ratio = v_energy / max(1e-5, v_energy + h_energy)
    else:
        slant_deg = 0.0
        verticality_ratio = 0.5
        hog[:] = 0.125

    # Harris corner angularity
    corners = cv2.cornerHarris(flat.astype(np.float32), 2, 3, 0.04)
    c_thr = max(1e-6, float(corners.max()) * 0.04)
    angularity = float(((corners > c_thr) & (ink_bin > 0)).sum()) / float(max(1, total_ink))

    # Connected component topology: aspect, complexity, diacritic dots (above/below), wide ligatures, height CV
    n_cc, _labels, stats, cents = cv2.connectedComponentsWithStats(ink_bin, connectivity=8)
    aspects: list[float] = []
    complexities: list[float] = []
    cc_widths: list[float] = []
    cc_heights: list[float] = []
    n_valid_cc = 0
    n_dots = 0
    n_dots_above = 0
    n_dots_below = 0
    n_wide_lig = 0

    dot_max_area = max(9.0, 2.2 * stroke_w * stroke_w)
    dot_max_dim = max(4.0, 0.42 * x_height)

    for ci in range(1, n_cc):
        area = int(stats[ci, cv2.CC_STAT_AREA])
        cw = int(stats[ci, cv2.CC_STAT_WIDTH])
        ch = int(stats[ci, cv2.CC_STAT_HEIGHT])
        cy = float(cents[ci, 1])
        if area < 3:
            continue
        n_valid_cc += 1
        # Diacritic / dot detector (nuqat, Greek accents, i-dots)
        if area <= dot_max_area and cw <= dot_max_dim and ch <= dot_max_dim and 0.35 <= (ch / max(1.0, float(cw))) <= 2.8:
            n_dots += 1
            if cy < y_top + 0.25 * x_height:
                n_dots_above += 1
            elif cy > y_bot - 0.25 * x_height:
                n_dots_below += 1
            continue

        if area < 10 or cw < 2 or ch < 3:
            continue
        aspects.append(float(ch) / float(max(1, cw)))
        cc_widths.append(float(cw) / float(x_height))
        cc_heights.append(float(ch) / float(x_height))
        if float(cw) >= 1.8 * float(x_height):
            n_wide_lig += 1
        fill = float(area) / float(max(1, cw * ch))
        complexities.append((1.0 - fill) * math.log1p(cw * ch / max(1.0, float(x_height * x_height))))

    aspect_compress = float(np.median(aspects)) if aspects else 1.0
    stroke_complexity = float(np.mean(complexities)) if complexities else 0.0
    denom_cc = float(max(1, n_valid_cc))
    tiny_dot_ratio = float(n_dots) / denom_cc
    dots_above_ratio = float(n_dots_above) / denom_cc
    dots_below_ratio = float(n_dots_below) / denom_cc
    wide_ligature_ratio = float(n_wide_lig) / float(max(1, len(cc_widths)))
    p90_cc_width_norm = float(np.percentile(cc_widths, 90)) if cc_widths else 0.5
    cc_height_cv = (
        float(np.std(cc_heights) / max(1e-4, float(np.mean(cc_heights))))
        if len(cc_heights) >= 3
        else 0.0
    )

    # Enclosed loops / holes via RETR_CCOMP hierarchy (child contours = inner holes)
    contours, hierarchy = cv2.findContours(ink_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    n_holes = 0
    if hierarchy is not None and len(contours) > 0:
        hier = hierarchy[0]
        for idx_c in range(len(contours)):
            if hier[idx_c][3] >= 0:  # has a parent -> interior hole!
                if cv2.contourArea(contours[idx_c]) >= 3.0:
                    n_holes += 1
    hole_euler_density = float(n_holes) / max(1.0, float(norm_w) / float(x_height))

    # Inter-glyph horizontal gap & baseline continuity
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

    # Horizontal & vertical ink run lengths
    h_runs = _run_lengths_1d(core_band, axis=1)
    v_runs = _run_lengths_1d(ink_bin, axis=0)
    horiz_run_p80_norm = float(np.percentile(h_runs, 80)) / float(x_height) if len(h_runs) else 0.2
    vert_run_p80_norm = float(np.percentile(v_runs, 80)) / float(x_height) if len(v_runs) else 0.2

    # Horizontal transition density (black <-> white edges across core rows)
    transitions = int(np.abs(np.diff(core_band.astype(np.int8), axis=1)).sum())
    horiz_transition_density = float(transitions) / float(max(1, core_band.shape[0] * norm_w)) * float(x_height)

    # Baseline continuity: max fraction of columns active in the peak single row (high in Arabic!)
    baseline_continuity = float(peak) / float(max(1, norm_w))

    vec = np.array(
        [
            ink_density,
            stroke_thickness_norm,
            slant_deg / 45.0,  # scale roughly to [-1, 1]
            verticality_ratio,
            angularity,
            asc_desc_ratio,
            min(4.0, aspect_compress),
            min(8.0, inter_glyph_gap_norm),
            min(4.0, stroke_complexity),
            *hog.tolist(),
            *vprof.tolist(),
            tiny_dot_ratio,
            dots_above_ratio,
            dots_below_ratio,
            wide_ligature_ratio,
            min(8.0, p90_cc_width_norm),
            min(3.0, hole_euler_density),
            max(-3.0, min(3.0, top_vs_bottom)),
            min(6.0, horiz_run_p80_norm),
            min(4.0, vert_run_p80_norm),
            min(6.0, horiz_transition_density),
            min(3.0, stroke_thickness_cv),
            contrast_p90,
            min(3.0, cc_height_cv),
            baseline_continuity,
        ],
        dtype=np.float32,
    )
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec, {"valid": 1.0, "ink_fraction": ink_frac, "contrast_p90": contrast_p90}


# ---------------------------------------------------------------------------
# 2b. Local 16x16 Soft-Ink Patch Visual Codebook (Glyph-Shape BoVW + Max-Pool)
# ---------------------------------------------------------------------------


def extract_ink_patches(
    img_bgr: np.ndarray,
    *,
    max_patches: int = 48,
    patch_size: int = 16,
    out_dim: int = 8,
) -> np.ndarray:
    """Extract normalized 8x8 (64-D) soft-ink glyph patches from a 64px-normalized line strip.

    Captures actual local letterform motifs (Greek loops/arches, Arabic bowls+dots,
    Hebrew top-bars, Gothic diamond minims, Kurrent diagonal hairlines) purely in OpenCV+NumPy!
    Returns array of shape `(M, out_dim*out_dim)` float32, L2-normalized per patch.
    """
    feat_d = out_dim * out_dim
    if img_bgr is None or img_bgr.size == 0:
        return np.zeros((0, feat_d), dtype=np.float32)

    cleaned = clean_polygon_black_mask(img_bgr)
    gray = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY) if cleaned.ndim == 3 else cleaned.copy()
    h, w = gray.shape[:2]
    if h < 10 or w < 24:
        return np.zeros((0, feat_d), dtype=np.float32)

    target_h = 64
    scale = float(target_h) / float(h)
    norm_w = max(32, min(1400, int(round(w * scale))))
    gray = cv2.resize(
        gray,
        (norm_w, target_h),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
    )

    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=11.0)
    diff = np.clip(bg.astype(np.float32) - gray.astype(np.float32), 0.0, 255.0)
    p95 = float(np.percentile(diff, 95))
    if p95 < 11.0:
        return np.zeros((0, feat_d), dtype=np.float32)
    soft_ink = np.clip(diff / max(p95, 1.0), 0.0, 1.0)

    # Trim empty left/right margins
    col_act = np.where(soft_ink.max(axis=0) > 0.25)[0]
    if len(col_act) >= 16:
        xl = max(0, int(col_act[0]) - 2)
        xr = min(norm_w, int(col_act[-1]) + 3)
        if xr - xl >= patch_size:
            soft_ink = soft_ink[:, xl:xr]
            norm_w = soft_ink.shape[1]

    if norm_w < patch_size:
        return np.zeros((0, feat_d), dtype=np.float32)

    # Sample overlapping 16x16 patches across 4 vertical bands (top diacritics, upper/lower core, descenders)
    ys = (4, 18, 30, 44)
    stride_x = max(8, (norm_w - patch_size) // 24)
    cands: list[tuple[float, np.ndarray]] = []
    for y in ys:
        if y + patch_size > target_h:
            continue
        for x in range(0, norm_w - patch_size + 1, stride_x):
            p = soft_ink[y : y + patch_size, x : x + patch_size]
            mean_v = float(p.mean())
            if 0.06 <= mean_v <= 0.85:
                energy = float(p.std()) + 0.3 * mean_v
                small = cv2.resize(p, (out_dim, out_dim), interpolation=cv2.INTER_AREA).reshape(-1)
                small = small - float(small.mean())
                nrm = float(np.linalg.norm(small))
                if nrm > 1e-4:
                    cands.append((energy, (small / nrm).astype(np.float32)))

    if not cands:
        return np.zeros((0, feat_d), dtype=np.float32)
    # Keep top-energy informative ink patches (evenly spaced if abundant)
    if len(cands) > max_patches:
        cands.sort(key=lambda t: -t[0])
        cands = cands[:max_patches]
    return np.stack([c[1] for c in cands], axis=0)


def fit_patch_codebook(
    patches: np.ndarray,
    *,
    k: int = 64,
    iters: int = 25,
    batch_size: int = 4096,
    seed: int = 42,
) -> np.ndarray:
    """Fast pure-NumPy spherical mini-batch k-means visual codebook over 64-D glyph patches."""
    P = np.asarray(patches, dtype=np.float32)
    if P.shape[0] < k:
        raise ValueError(f"Need at least {k} patches to fit codebook, got {P.shape[0]}")
    norms = np.maximum(1e-6, np.linalg.norm(P, axis=1, keepdims=True))
    Pn = P / norms

    rng = np.random.default_rng(seed)
    # K-means++ style spread initialization on a fast subsample
    sub = Pn[rng.choice(len(Pn), size=min(len(Pn), 6000), replace=False)]
    centers = np.zeros((k, Pn.shape[1]), dtype=np.float32)
    centers[0] = sub[int(rng.integers(0, len(sub)))]
    best_sim = sub @ centers[0]
    for ci in range(1, k):
        # Pick points furthest from existing centers
        dist = np.maximum(0.0, 1.0 - best_sim)
        probs = dist * dist
        ps = float(probs.sum())
        nxt = int(rng.choice(len(sub), p=probs / ps)) if ps > 1e-8 else int(rng.integers(0, len(sub)))
        centers[ci] = sub[nxt]
        best_sim = np.maximum(best_sim, sub @ centers[ci])

    counts = np.ones(k, dtype=np.float32)
    for _ in range(iters):
        b_idx = rng.choice(len(Pn), size=min(len(Pn), batch_size), replace=False)
        B = Pn[b_idx]
        sims = B @ centers.T
        assign = np.argmax(sims, axis=1)
        for ci in range(k):
            mask = assign == ci
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            counts[ci] += cnt
            eta = cnt / counts[ci]
            new_c = (1.0 - eta) * centers[ci] + eta * B[mask].mean(axis=0)
            nrm = float(np.linalg.norm(new_c))
            if nrm > 1e-6:
                centers[ci] = new_c / nrm
    return centers.astype(np.float32)


def encode_patch_bovw(patches: np.ndarray, codebook: np.ndarray, *, temp: float = 8.0) -> np.ndarray:
    """Encode line patches against a (K, 64) codebook into `[mean_soft_hist (K), max_motif (K)]` (`2K`-D)."""
    k = codebook.shape[0]
    if patches is None or len(patches) == 0:
        return np.zeros(2 * k, dtype=np.float32)
    sims = patches @ codebook.T  # (M, K)
    # Soft assignment histogram (overall glyph motif distribution)
    z = (sims - sims.max(axis=1, keepdims=True)) * temp
    w = np.exp(np.clip(z, -30.0, 0.0))
    w /= np.maximum(1e-8, w.sum(axis=1, keepdims=True))
    mean_hist = w.mean(axis=0)
    # Max-pooled motif activation (detects rare diagnostic strokes/dots/loops!)
    max_act = np.maximum(0.0, sims.max(axis=0))
    return np.concatenate([mean_hist, max_act], axis=0).astype(np.float32)


def extract_combined_line_features(
    img_bgr: np.ndarray,
    codebook: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Extract 43-D ductus vector + optional 128-D 16x16 glyph-patch BoVW/max-pool vector."""
    vec43, meta = extract_rich_line_features(img_bgr)
    if codebook is None or codebook.size == 0:
        return vec43, meta
    if meta.get("valid", 0.0) < 0.5:
        return np.zeros(N_VISUAL_FEATURES + 2 * codebook.shape[0], dtype=np.float32), meta
    patches = extract_ink_patches(img_bgr)
    bovw = encode_patch_bovw(patches, codebook)
    return np.concatenate([vec43, bovw], axis=0).astype(np.float32), meta


def _crop_parchment_roi(img_bgr: np.ndarray) -> np.ndarray:
    """Fast border/mat cropper removing border-connected CUDL blue mats and dark scanner surrounds."""
    h, w = img_bgr.shape[:2]
    if h < 180 or w < 180:
        return img_bgr

    # Downsample for fast mask detection
    scale = min(1.0, 512.0 / float(max(h, w)))
    small = cv2.resize(img_bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # Exclude ONLY border-connected bright blue/cyan mats (CUDL) so interior blue ballpoint ink is never erased!
    raw_blue = ((hsv[:, :, 0] >= 85) & (hsv[:, :, 0] <= 135) & (hsv[:, :, 1] >= 55)).astype(np.uint8)
    is_blue = np.zeros_like(raw_blue, dtype=bool)
    if int(raw_blue.sum()) > 0:
        n_cc, cc_labels = cv2.connectedComponents(raw_blue, connectivity=4)
        if n_cc > 1:
            border_labels = set(np.unique(cc_labels[0, :]).tolist())
            border_labels.update(np.unique(cc_labels[-1, :]).tolist())
            border_labels.update(np.unique(cc_labels[:, 0]).tolist())
            border_labels.update(np.unique(cc_labels[:, -1]).tolist())
            border_labels.discard(0)
            if border_labels:
                is_blue = np.isin(cc_labels, list(border_labels))
    is_dark = hsv[:, :, 2] <= 28
    fg = (~is_blue) & (~is_dark)

    ys, xs = np.where(fg)
    if len(ys) < 0.08 * fg.size:
        return img_bgr[int(h * 0.06) : int(h * 0.94), int(w * 0.06) : int(w * 0.94)]

    y0 = max(0, int(np.percentile(ys, 2) / scale))
    y1 = min(h, int(np.percentile(ys, 98) / scale))
    x0 = max(0, int(np.percentile(xs, 2) / scale))
    x1 = min(w, int(np.percentile(xs, 98) / scale))

    # Gentle 4% inset to avoid torn edges / ruler bars
    dy = int((y1 - y0) * 0.04)
    dx = int((x1 - x0) * 0.04)
    if (y1 - y0 - 2 * dy) >= 96 and (x1 - x0 - 2 * dx) >= 96:
        y0, y1 = y0 + dy, y1 - dy
        x0, x1 = x0 + dx, x1 - dx
    return img_bgr[y0:y1, x0:x1]


def _is_rubric_or_illumination_strip(crop_bgr: np.ndarray) -> bool:
    """Reject heavily rubricated (red) headers or solid painted blue/gold illuminations without erasing thin blue pen ink."""
    if crop_bgr is None or crop_bgr.ndim != 3 or crop_bgr.size == 0:
        return False
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    # Solid painted blue/cyan illuminations or bright CUDL blue mat bands (>=12% of total strip area so thin blue pen strokes pass!)
    vivid_blue = (hsv[:, :, 1] >= 95) & (hsv[:, :, 0] >= 85) & (hsv[:, :, 0] <= 140) & (hsv[:, :, 2] >= 30)
    strip_area = float(max(1, crop_bgr.shape[0] * crop_bgr.shape[1]))
    if (float(vivid_blue.sum()) / strip_area) > 0.12:
        return True
    # Dark / ink-like pixels (not bright parchment background) for red rubric ratio
    dark = hsv[:, :, 2] < 195
    n_dark = int(dark.sum())
    if n_dark < 30:
        return False
    # Red rubrics (medieval codex headers/initials)
    vivid_red = dark & (hsv[:, :, 1] >= 95) & ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 162))
    return (float(vivid_red.sum()) / float(n_dark)) > 0.35


def extract_page_line_strips(
    img_bgr: np.ndarray,
    *,
    max_strips: int = 12,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Slice up to `max_strips` ink-dense text line bands from a page (or return strip directly).

    Automatically detects 2-column layouts (e.g., bilingual codices) and filters illuminated/rubricated bands!
    Returns `(strips_list, layout_meta)`. Each strip dict has `image`, `bbox`, `col_idx`, `energy`.
    """
    if img_bgr is None or img_bgr.size == 0:
        return [], {"is_single_line": False, "has_two_columns": False}

    h, w = img_bgr.shape[:2]
    # Already a single cropped line strip? (Do NOT shortcut on w/h >= 3.0 alone, which breaks wide multi-line torn fragments!)
    if h <= 220:
        return [
            {"image": img_bgr, "bbox": [0, 0, w, h], "col_idx": 0, "energy": 1.0}
        ], {"is_single_line": True, "has_two_columns": False}

    roi = _crop_parchment_roi(img_bgr)
    rh, rw = roi.shape[:2]
    # Cap width for ultra-fast projection analysis
    if rw > 1800:
        sc = 1800.0 / float(rw)
        roi = cv2.resize(roi, (1800, max(64, int(round(rh * sc)))), interpolation=cv2.INTER_AREA)
        rh, rw = roi.shape[:2]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=19.0)
    diff = np.clip(bg.astype(np.float32) - gray.astype(np.float32), 0.0, 255.0)

    # Check for 3-column layout first (e.g. Codex Vaticanus, early Syriac Estrangelo, 3-col Bibles),
    # then 2-column layout (e.g. parallel bilingual codices & standard 2-column manuscripts).
    col_energy = diff.mean(axis=0)
    k_col = max(5, (rw // 180) | 1)
    col_smooth = np.convolve(col_energy, np.ones(k_col, dtype=np.float32) / float(k_col), mode="same")

    has_three_cols = False
    g1_x = g2_x = 0
    if rw >= 680:
        c1_mean = float(col_smooth[int(rw * 0.06) : int(rw * 0.28)].mean())
        c2_mean = float(col_smooth[int(rw * 0.39) : int(rw * 0.61)].mean())
        c3_mean = float(col_smooth[int(rw * 0.72) : int(rw * 0.94)].mean())
        g1_off = int(rw * 0.25)
        g2_off = int(rw * 0.58)
        g1_slice = col_smooth[g1_off : int(rw * 0.42)]
        g2_slice = col_smooth[g2_off : int(rw * 0.75)]
        g1_min = float(np.percentile(g1_slice, 10)) if len(g1_slice) else 999.0
        g2_min = float(np.percentile(g2_slice, 10)) if len(g2_slice) else 999.0
        min_col = min(c1_mean, c2_mean, c3_mean)
        if min_col > 3.2 and g1_min < 0.58 * min_col and g2_min < 0.58 * min_col:
            cand_g1 = g1_off + int(np.argmin(g1_slice))
            cand_g2 = g2_off + int(np.argmin(g2_slice))
            if (cand_g2 - cand_g1) >= int(rw * 0.22):
                has_three_cols = True
                g1_x, g2_x = cand_g1, cand_g2

    left_mean = float(col_energy[int(rw * 0.10) : int(rw * 0.38)].mean())
    right_mean = float(col_energy[int(rw * 0.62) : int(rw * 0.90)].mean())
    mid_slice = col_energy[int(rw * 0.36) : int(rw * 0.64)]
    mid_min = float(np.percentile(mid_slice, 15)) if len(mid_slice) else 999.0
    has_two_cols = (
        (not has_three_cols)
        and rw >= 520
        and left_mean > 3.5
        and right_mean > 3.5
        and mid_min < 0.62 * min(left_mean, right_mean)
    )

    col_ranges: list[tuple[int, int, int]] = []
    if has_three_cols:
        col_ranges = [
            (0, 0, max(64, g1_x - 3)),
            (1, min(rw - 128, g1_x + 3), max(g1_x + 64, g2_x - 3)),
            (2, min(rw - 64, g2_x + 3), rw),
        ]
    elif has_two_cols:
        gutter_x = int(rw * 0.36) + int(np.argmin(mid_slice))
        col_ranges = [(0, 0, max(64, gutter_x - 4)), (1, min(rw - 64, gutter_x + 4), rw)]
    else:
        col_ranges = [(0, 0, rw)]

    per_col_cap = max(2, max_strips // len(col_ranges))
    strips: list[dict[str, Any]] = []
    fallback_strips: list[dict[str, Any]] = []

    for col_idx, cx0, cx1 in col_ranges:
        sub_diff = diff[:, cx0:cx1]
        row_en = sub_diff.mean(axis=1)
        if float(row_en.max()) < 3.0:
            continue

        # Smooth row projection to isolate individual line bands cleanly
        k = max(5, (rh // 90) | 1)
        kernel = np.ones(k, dtype=np.float32) / float(k)
        smooth = np.convolve(row_en, kernel, mode="same")

        # Estimate typical line pitch via thresholded active bands
        thr = max(2.5, float(np.percentile(smooth, 55)) + 0.25 * (float(smooth.max()) - float(np.percentile(smooth, 55))))
        active = smooth >= thr

        # Find contiguous vertical line bands
        bands: list[tuple[int, int, float]] = []
        in_band = False
        b_start = 0
        for y in range(rh):
            if active[y] and not in_band:
                in_band = True
                b_start = y
            elif not active[y] and in_band:
                in_band = False
                bh = y - b_start
                if 14 <= bh <= max(160, rh // 4):
                    bands.append((b_start, y, float(smooth[b_start:y].mean())))
        if in_band:
            bh = rh - b_start
            if 14 <= bh <= max(160, rh // 4):
                bands.append((b_start, rh, float(smooth[b_start:rh].mean())))

        # Fallback to evenly spaced high-energy bands if page is dense/skewed
        if len(bands) < 3:
            band_h = max(44, min(96, rh // 15))
            step = max(band_h // 2, (rh - band_h) // max(1, per_col_cap * 2))
            cands: list[tuple[int, int, float]] = []
            for by in range(0, max(1, rh - band_h), max(1, step)):
                en = float(smooth[by : by + band_h].mean())
                if en >= 2.5:
                    cands.append((by, by + band_h, en))
            cands.sort(key=lambda t: -t[2])
            bands = sorted(cands[: per_col_cap + 4], key=lambda t: t[0])
        elif len(bands) > per_col_cap + 4:
            # Sample evenly with slight headroom so rubric filtering still leaves `per_col_cap` clean strips
            take_n = per_col_cap + 4
            step = len(bands) / float(take_n)
            bands = [bands[min(len(bands) - 1, int(i * step))] for i in range(take_n)]

        col_kept = 0
        for y0, y1, en in bands:
            pad = max(6, int((y1 - y0) * 0.22))
            sy0 = max(0, y0 - pad)
            sy1 = min(rh, y1 + pad)
            crop = roi[sy0:sy1, cx0:cx1]
            if crop.shape[0] < 12 or crop.shape[1] < 48:
                continue
            item = {
                "image": crop,
                "bbox": [int(cx0), int(sy0), int(cx1), int(sy1)],
                "col_idx": col_idx,
                "energy": round(en, 3),
            }
            if _is_rubric_or_illumination_strip(crop):
                fallback_strips.append(item)
                continue
            strips.append(item)
            col_kept += 1
            if col_kept >= per_col_cap:
                break

    if not strips and fallback_strips:
        strips = fallback_strips[:max_strips]

    # Left-vs-right probe strips for wide non-split pages (catches narrow-gutter parallel bilingual codices!)
    lr_probe_strips: list[dict[str, Any]] = []
    if (not has_two_cols) and (not has_three_cols) and rw >= 700 and len(strips) >= 4:
        mid_x = rw // 2
        for st in strips[:4]:
            im = st["image"]
            if im.shape[1] >= 240:
                hw = im.shape[1] // 2
                lr_probe_strips.append({"image": im[:, : max(48, hw - 6)], "col_idx": 0, "bbox": st["bbox"], "energy": st["energy"]})
                lr_probe_strips.append({"image": im[:, min(im.shape[1] - 48, hw + 6) :], "col_idx": 1, "bbox": st["bbox"], "energy": st["energy"]})

    return strips, {
        "is_single_line": False,
        "has_two_columns": bool(has_two_cols),
        "has_three_columns": bool(has_three_cols),
        "n_columns": len(col_ranges),
        "n_strips": len(strips),
        "lr_probe_strips": lr_probe_strips,
    }


def make_synthetic_mixed_strip(img_a: np.ndarray, img_b: np.ndarray, target_h: int = 64) -> np.ndarray:
    """Horizontally stitch 50% of line A + 50% of line B for mixed-script multi-label training."""
    def _prep_half(im: np.ndarray) -> np.ndarray:
        c = clean_polygon_black_mask(im)
        if c.ndim == 2:
            c = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
        h, w = c.shape[:2]
        nw = max(48, min(420, int(round(w * (target_h / max(1.0, float(h)))))))
        r = cv2.resize(c, (nw, target_h), interpolation=cv2.INTER_AREA)
        half = max(32, nw // 2)
        return r[:, :half]

    ha = _prep_half(img_a)
    hb = _prep_half(img_b)
    return np.concatenate([ha, hb], axis=1)


# ---------------------------------------------------------------------------
# 3. Pure-NumPy Multi-Task Tiny MLP (43 -> 128 -> 64 [scribe_embed] -> 4 heads)
# ---------------------------------------------------------------------------


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * (x ** 3))))


def _gelu_grad(x: np.ndarray) -> np.ndarray:
    c = 0.7978845608
    inner = c * (x + 0.044715 * (x ** 3))
    t = np.tanh(inner)
    sech2 = 1.0 - t * t
    return 0.5 * (1.0 + t) + 0.5 * x * sech2 * c * (1.0 + 3.0 * 0.044715 * x * x)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(np.clip(z, -40.0, 40.0))
    return e / np.maximum(1e-12, e.sum(axis=-1, keepdims=True))


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))


class PaleographicRouterModel:
    """Tiny pure-NumPy multi-task MLP ensemble + 16x16 glyph-patch codebook + nearest-hand bank."""

    def __init__(
        self,
        *,
        routes: tuple[str, ...] = ROUTE_NAMES,
        scripts: tuple[str, ...] = SCRIPT_FAMILIES,
        regions: tuple[str, ...] = REGION_CLASSES,
        in_dim: int = N_VISUAL_FEATURES,
        h1_dim: int = 128,
        embed_dim: int = 64,
        ensemble_size: int = 1,
        seed: int = 42,
    ) -> None:
        self.routes = tuple(routes)
        self.scripts = tuple(scripts)
        self.regions = tuple(regions)
        self.in_dim = in_dim
        self.h1_dim = h1_dim
        self.embed_dim = embed_dim
        self.ensemble_size = max(1, int(ensemble_size))

        self.mu = np.zeros(in_dim, dtype=np.float32)
        self.sd = np.ones(in_dim, dtype=np.float32)
        self.cent_mu = 13.0
        self.cent_sd = 5.0
        self.patch_codebook: np.ndarray | None = None

        # Precompute route -> script index map for hierarchical Script -> Style coupling
        sc_idx = {s: i for i, s in enumerate(self.scripts)}
        self._route_script_idx = np.array(
            [sc_idx.get(ROUTER_ROUTES.get(r, {}).get("script", "latin"), 0) for r in self.routes],
            dtype=np.int64,
        )

        self.ensemble_params: list[dict[str, np.ndarray]] = [
            self._init_member_params(seed + 101 * m) for m in range(self.ensemble_size)
        ]
        # Backwards-compatible alias to member 0
        self.params: dict[str, np.ndarray] = self.ensemble_params[0]

        # Prototype bank for scribe / manuscript / author nearest-neighbor retrieval
        self.hand_prototypes: list[dict[str, Any]] = []
        self.hand_matrix: np.ndarray = np.zeros((0, embed_dim), dtype=np.float32)
        self.metadata: dict[str, Any] = {}

    def _init_member_params(self, seed: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        return {
            "W1": (rng.standard_normal((self.in_dim, self.h1_dim)) * math.sqrt(2.0 / self.in_dim)).astype(np.float32),
            "b1": np.zeros(self.h1_dim, dtype=np.float32),
            "W2": (rng.standard_normal((self.h1_dim, self.embed_dim)) * math.sqrt(2.0 / self.h1_dim)).astype(np.float32),
            "b2": np.zeros(self.embed_dim, dtype=np.float32),
            "W_route": (rng.standard_normal((self.embed_dim, len(self.routes))) * math.sqrt(1.0 / self.embed_dim)).astype(np.float32),
            "b_route": np.zeros(len(self.routes), dtype=np.float32),
            "W_script": (rng.standard_normal((self.embed_dim, len(self.scripts))) * math.sqrt(1.0 / self.embed_dim)).astype(np.float32),
            "b_script": np.zeros(len(self.scripts), dtype=np.float32),
            "W_region": (rng.standard_normal((self.embed_dim, len(self.regions))) * math.sqrt(1.0 / self.embed_dim)).astype(np.float32),
            "b_region": np.zeros(len(self.regions), dtype=np.float32),
            "W_cent": (rng.standard_normal((self.embed_dim, 1)) * math.sqrt(1.0 / self.embed_dim)).astype(np.float32),
            "b_cent": np.zeros(1, dtype=np.float32),
        }

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X.astype(np.float32) - self.mu) / self.sd, -8.0, 8.0)

    def _forward(
        self,
        Xn: np.ndarray,
        *,
        params: dict[str, np.ndarray] | None = None,
        train: bool = False,
        dropout: float = 0.15,
        rng: np.random.Generator | None = None,
    ) -> dict[str, np.ndarray]:
        P = params if params is not None else self.params
        z1 = Xn @ P["W1"] + P["b1"]
        a1 = _gelu(z1)
        if train and dropout > 0.0 and rng is not None:
            m1 = (rng.random(a1.shape) >= dropout).astype(np.float32) / (1.0 - dropout)
            a1_d = a1 * m1
        else:
            m1 = None
            a1_d = a1

        z2 = a1_d @ P["W2"] + P["b2"]
        a2 = _gelu(z2)
        norms = np.maximum(1e-6, np.linalg.norm(a2, axis=1, keepdims=True))
        emb_norm = a2 / norms

        route_logits = a2 @ P["W_route"] + P["b_route"]
        script_logits = a2 @ P["W_script"] + P["b_script"]
        region_logits = a2 @ P["W_region"] + P["b_region"]
        cent_pred = (a2 @ P["W_cent"] + P["b_cent"]).reshape(-1)

        return {
            "Xn": Xn,
            "z1": z1,
            "a1": a1,
            "a1_d": a1_d,
            "m1": m1,
            "z2": z2,
            "a2": a2,
            "embed": emb_norm,
            "route_logits": route_logits,
            "script_logits": script_logits,
            "region_logits": region_logits,
            "cent_pred": cent_pred,
        }

    def _fit_single_member(
        self,
        member_params: dict[str, np.ndarray],
        Xn_all: np.ndarray,
        y_route: np.ndarray,
        y_script_multi: np.ndarray,
        y_region: np.ndarray,
        y_cent_norm: np.ndarray,
        valid_cent: np.ndarray,
        route_mask: np.ndarray,
        class_w: np.ndarray,
        *,
        epochs: int,
        batch_size: int,
        lr: float,
        weight_decay: float,
        dropout: float,
        jitter_std: float,
        seed: int,
    ) -> list[dict[str, float]]:
        rng = np.random.default_rng(seed)
        N = Xn_all.shape[0]
        m_adam = {k: np.zeros_like(v) for k, v in member_params.items()}
        v_adam = {k: np.zeros_like(v) for k, v in member_params.items()}
        step = 0
        history: list[dict[str, float]] = []

        for ep in range(epochs):
            perm = rng.permutation(N)
            lr_ep = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs - 1))))
            ep_loss = 0.0
            n_batches = 0

            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                B = len(idx)
                Xb = Xn_all[idx]
                if jitter_std > 0.0:
                    Xb = Xb + rng.normal(0.0, jitter_std, size=Xb.shape).astype(np.float32)

                yr = y_route[idx].astype(np.int64)
                ys = y_script_multi[idx].astype(np.float32)
                yg = y_region[idx].astype(np.int64)
                yc = y_cent_norm[idx]
                rm = route_mask[idx]
                cm = valid_cent[idx].astype(np.float32)

                fwd = self._forward(Xb, params=member_params, train=True, dropout=dropout, rng=rng)

                # 1. Route cross-entropy (masked for synthetic mixed-script strips)
                pr = _softmax(fwd["route_logits"])
                rw = class_w[yr] * rm
                rw_sum = float(rw.sum()) + 1e-6
                loss_r = -float(np.sum(rw * np.log(np.maximum(1e-9, pr[np.arange(B), yr])))) / rw_sum
                d_rlogits = pr.copy()
                d_rlogits[np.arange(B), yr] -= 1.0
                d_rlogits *= (rw / rw_sum)[:, None]

                # 2. Script multi-label BCE (includes synthetic mixed-script strips!)
                ps = _sigmoid(fwd["script_logits"])
                loss_s = -float(
                    np.mean(ys * np.log(np.maximum(1e-7, ps)) + (1.0 - ys) * np.log(np.maximum(1e-7, 1.0 - ps)))
                )
                d_slogits = (ps - ys) / float(B * len(self.scripts))

                # 3. Region cross-entropy
                reg_m = ((yg >= 0) & (rm > 0.5)).astype(np.float32)
                reg_sum = float(reg_m.sum()) + 1e-6
                pg = _softmax(fwd["region_logits"])
                yg_safe = np.clip(yg, 0, len(self.regions) - 1)
                loss_g = -float(np.sum(reg_m * np.log(np.maximum(1e-9, pg[np.arange(B), yg_safe])))) / reg_sum
                d_glogits = pg.copy()
                d_glogits[np.arange(B), yg_safe] -= 1.0
                d_glogits *= (reg_m / reg_sum)[:, None]

                # 4. Century Huber loss
                diff_c = fwd["cent_pred"] - yc
                abs_c = np.abs(diff_c)
                huber = np.where(abs_c <= 1.0, 0.5 * diff_c * diff_c, abs_c - 0.5)
                cm_sum = float(cm.sum()) + 1e-6
                loss_c = float(np.sum(cm * huber)) / cm_sum
                d_cpred = (np.clip(diff_c, -1.0, 1.0) * (cm / cm_sum))[:, None]

                w_r, w_s, w_g, w_c = 1.0, 1.25, 0.45, 0.35
                ep_loss += w_r * loss_r + w_s * loss_s + w_g * loss_g + w_c * loss_c
                n_batches += 1

                a2 = fwd["a2"]
                grads: dict[str, np.ndarray] = {
                    "W_route": a2.T @ (w_r * d_rlogits),
                    "b_route": (w_r * d_rlogits).sum(axis=0),
                    "W_script": a2.T @ (w_s * d_slogits),
                    "b_script": (w_s * d_slogits).sum(axis=0),
                    "W_region": a2.T @ (w_g * d_glogits),
                    "b_region": (w_g * d_glogits).sum(axis=0),
                    "W_cent": a2.T @ (w_c * d_cpred),
                    "b_cent": (w_c * d_cpred).sum(axis=0),
                }
                d_a2 = (
                    (w_r * d_rlogits) @ member_params["W_route"].T
                    + (w_s * d_slogits) @ member_params["W_script"].T
                    + (w_g * d_glogits) @ member_params["W_region"].T
                    + (w_c * d_cpred) @ member_params["W_cent"].T
                )
                d_z2 = d_a2 * _gelu_grad(fwd["z2"])
                grads["W2"] = fwd["a1_d"].T @ d_z2
                grads["b2"] = d_z2.sum(axis=0)

                d_a1 = d_z2 @ member_params["W2"].T
                if fwd["m1"] is not None:
                    d_a1 = d_a1 * fwd["m1"]
                d_z1 = d_a1 * _gelu_grad(fwd["z1"])
                grads["W1"] = Xb.T @ d_z1
                grads["b1"] = d_z1.sum(axis=0)

                step += 1
                bc1 = 1.0 - (0.9 ** step)
                bc2 = 1.0 - (0.999 ** step)
                for k, p in member_params.items():
                    g = grads[k]
                    m_adam[k] = 0.9 * m_adam[k] + 0.1 * g
                    v_adam[k] = 0.999 * v_adam[k] + 0.001 * (g * g)
                    mh = m_adam[k] / bc1
                    vh = v_adam[k] / bc2
                    if k.startswith("W"):
                        p -= lr_ep * weight_decay * p
                    p -= lr_ep * mh / (np.sqrt(vh) + 1e-8)

            if ep == 0 or (ep + 1) % 15 == 0 or ep == epochs - 1:
                history.append({"epoch": ep + 1, "loss": round(ep_loss / max(1, n_batches), 4)})
        return history

    def fit(
        self,
        X: np.ndarray,
        y_route: np.ndarray,
        y_script_multi: np.ndarray,
        y_region: np.ndarray,
        y_century: np.ndarray,
        *,
        route_mask: np.ndarray | None = None,
        epochs: int = 90,
        batch_size: int = 128,
        lr: float = 3.5e-3,
        weight_decay: float = 1.5e-3,
        dropout: float = 0.15,
        jitter_std: float = 0.05,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Train all ensemble members jointly with class-balanced route loss + multi-label script BCE."""
        X = np.asarray(X, dtype=np.float32)
        N = X.shape[0]
        if N < 10:
            raise ValueError(f"Need at least 10 samples to train PaleographicRouterModel, got {N}")
        if X.shape[1] != self.in_dim:
            self.in_dim = int(X.shape[1])
            self.ensemble_params = [self._init_member_params(seed + 101 * m) for m in range(self.ensemble_size)]
            self.params = self.ensemble_params[0]

        self.mu = X.mean(axis=0).astype(np.float32)
        sd = X.std(axis=0).astype(np.float32)
        self.sd = np.where(sd < 1e-5, 1.0, sd).astype(np.float32)
        Xn_all = self._standardize(X)

        valid_cent = ~np.isnan(y_century)
        if np.any(valid_cent):
            self.cent_mu = float(np.mean(y_century[valid_cent]))
            self.cent_sd = max(1.0, float(np.std(y_century[valid_cent])))
        y_cent_norm = np.where(valid_cent, (y_century - self.cent_mu) / self.cent_sd, 0.0).astype(np.float32)

        route_mask_arr = np.ones(N, dtype=np.float32) if route_mask is None else np.asarray(route_mask, dtype=np.float32)
        counts = np.bincount(y_route[route_mask_arr > 0.5].astype(np.int64), minlength=len(self.routes)).astype(np.float32)
        class_w = np.where(counts > 0, (counts.max() / np.maximum(1.0, counts)) ** 0.5, 1.0)
        class_w = (class_w / np.mean(class_w[counts > 0])).astype(np.float32)

        history: list[dict[str, float]] = []
        for m_idx, mp in enumerate(self.ensemble_params):
            h_m = self._fit_single_member(
                mp,
                Xn_all,
                y_route,
                y_script_multi,
                y_region,
                y_cent_norm,
                valid_cent,
                route_mask_arr,
                class_w,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                dropout=dropout,
                jitter_std=jitter_std,
                seed=seed + 1009 * m_idx,
            )
            if m_idx == 0:
                history = h_m

        pred_all = self.predict_vectors(X)
        pure_idx = np.where(route_mask_arr > 0.5)[0]
        train_acc = float(np.mean(pred_all["route_idx"][pure_idx] == y_route[pure_idx])) if len(pure_idx) else 0.0
        return {
            "train_route_acc": round(train_acc, 4),
            "history": history,
            "n_samples": int(N),
            "ensemble_size": self.ensemble_size,
            "in_dim": self.in_dim,
        }

    def register_hand_prototypes(
        self,
        X: np.ndarray,
        hand_meta: list[dict[str, Any]],
    ) -> int:
        """Compute L2-normalized centroid embeddings per manuscript / scribe for fast nearest-hand lookup."""
        if len(X) == 0 or len(hand_meta) == 0:
            return 0
        out = self.predict_vectors(X)
        embs = out["embed"]
        grouped: dict[str, list[int]] = defaultdict(list)
        for i, hm in enumerate(hand_meta):
            hid = str(hm.get("hand_id") or "").strip()
            if hid:
                grouped[hid].append(i)

        protos: list[dict[str, Any]] = []
        vecs: list[np.ndarray] = []
        for hid, idxs in sorted(grouped.items()):
            cent = embs[idxs].mean(axis=0)
            cent = cent / max(1e-6, float(np.linalg.norm(cent)))
            ref = hand_meta[idxs[0]]
            protos.append(
                {
                    "hand_id": hid,
                    "label": str(ref.get("label") or hid),
                    "route": str(ref.get("route") or ""),
                    "script": str(ref.get("script") or ""),
                    "region": str(ref.get("region") or ""),
                    "century": ref.get("century"),
                    "n_lines": len(idxs),
                }
            )
            vecs.append(cent.astype(np.float32))

        self.hand_prototypes = protos
        self.hand_matrix = np.stack(vecs, axis=0) if vecs else np.zeros((0, self.embed_dim), dtype=np.float32)
        return len(protos)

    def predict_vectors(self, X: np.ndarray, *, hierarchical_coupling: bool = True) -> dict[str, np.ndarray]:
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr[None, :]
        Xn = self._standardize(X_arr)

        route_probs = np.zeros((len(Xn), len(self.routes)), dtype=np.float32)
        script_probs = np.zeros((len(Xn), len(self.scripts)), dtype=np.float32)
        region_probs = np.zeros((len(Xn), len(self.regions)), dtype=np.float32)
        cent_est = np.zeros(len(Xn), dtype=np.float32)
        embs = np.zeros((len(Xn), self.embed_dim), dtype=np.float32)

        for mp in self.ensemble_params:
            fwd = self._forward(Xn, params=mp, train=False)
            route_probs += _softmax(fwd["route_logits"])
            script_probs += _sigmoid(fwd["script_logits"])
            region_probs += _softmax(fwd["region_logits"])
            cent_est += fwd["cent_pred"] * self.cent_sd + self.cent_mu
            embs += fwd["embed"]

        m_cnt = float(max(1, len(self.ensemble_params)))
        route_probs /= m_cnt
        script_probs /= m_cnt
        region_probs /= m_cnt
        cent_est /= m_cnt
        embs /= np.maximum(1e-6, np.linalg.norm(embs, axis=1, keepdims=True))

        # Hierarchical Script -> Style soft coupling: suppresses cross-script route hallucinations!
        if hierarchical_coupling and len(self._route_script_idx) == len(self.routes):
            sc_gate = 0.20 + 0.80 * script_probs[:, self._route_script_idx]
            coupled = route_probs * sc_gate
            route_probs = coupled / np.maximum(1e-9, coupled.sum(axis=1, keepdims=True))

        return {
            "route_probs": route_probs,
            "route_idx": np.argmax(route_probs, axis=1),
            "script_probs": script_probs,
            "region_probs": region_probs,
            "century": cent_est,
            "embed": embs,
        }

    def nearest_hands(self, embed_vec: np.ndarray, top_k: int = 4) -> list[dict[str, Any]]:
        if self.hand_matrix.shape[0] == 0:
            return []
        q = embed_vec.astype(np.float32)
        q = q / max(1e-6, float(np.linalg.norm(q)))
        sims = self.hand_matrix @ q
        order = np.argsort(-sims)[:top_k]
        return [
            {
                **self.hand_prototypes[int(j)],
                "similarity": round(float(sims[int(j)]), 3),
            }
            for j in order
        ]

    def route_image(
        self,
        image_or_path: Path | str | np.ndarray,
        *,
        max_strips: int = 12,
        mixed_script_threshold: float = 0.45,
        top_k_hands: int = 4,
    ) -> dict[str, Any]:
        """Classify an image (line strip or full folio) and recommend the best HTR fine-tune/VLM route."""
        if isinstance(image_or_path, np.ndarray):
            bgr = image_or_path
        else:
            bgr = read_image_unicode(image_or_path)
        if bgr is None or bgr.size == 0:
            raise ValueError(f"Could not read image for routing: {image_or_path}")

        strips, layout_meta = extract_page_line_strips(bgr, max_strips=max_strips)
        lr_probes = layout_meta.pop("lr_probe_strips", [])
        vecs: list[np.ndarray] = []
        valid_strips: list[dict[str, Any]] = []
        for st in strips:
            v, meta = extract_combined_line_features(st["image"], self.patch_codebook)
            if meta.get("valid", 0.0) > 0.5:
                vecs.append(v)
                valid_strips.append({**st, "ink_fraction": round(float(meta["ink_fraction"]), 4)})

        if not vecs:
            return {
                "valid": False,
                "status": "BLANK_OR_LOW_INK",
                "recommended_route": None,
                "kraken_preset": None,
                "vlm_rescue": None,
                "confidence": 0.0,
                "scripts_detected": [],
                "is_mixed_script": False,
                "layout": layout_meta,
            }

        X = np.stack(vecs, axis=0)
        preds = self.predict_vectors(X)

        # Energy-weighted strip aggregation
        weights = np.array([max(0.5, float(s.get("energy", 1.0))) for s in valid_strips], dtype=np.float32)
        weights /= weights.sum()

        avg_route_p = (preds["route_probs"] * weights[:, None]).sum(axis=0)
        avg_script_p = (preds["script_probs"] * weights[:, None]).sum(axis=0)
        avg_region_p = (preds["region_probs"] * weights[:, None]).sum(axis=0)
        est_century = float((preds["century"] * weights).sum())

        best_r_idx = int(np.argmax(avg_route_p))
        best_route = self.routes[best_r_idx]
        route_cfg = ROUTER_ROUTES.get(best_route, {})
        best_conf = float(avg_route_p[best_r_idx])

        # Per-strip predictions for mixed-script & multi-hand page analysis
        strip_reports: list[dict[str, Any]] = []
        col_scripts: dict[int, list[str]] = defaultdict(list)
        strip_top_scripts: Counter[str] = Counter()
        for i, st in enumerate(valid_strips):
            sr_idx = int(preds["route_idx"][i])
            s_probs = {self.scripts[j]: round(float(preds["script_probs"][i, j]), 3) for j in range(len(self.scripts))}
            active_s = [sc for sc, pv in s_probs.items() if pv >= 0.45]
            top_sc = self.scripts[int(np.argmax(preds["script_probs"][i]))]
            strip_top_scripts[top_sc] += 1
            col_scripts[int(st.get("col_idx", 0))].append(top_sc)
            strip_reports.append(
                {
                    "bbox": st["bbox"],
                    "col_idx": int(st.get("col_idx", 0)),
                    "route": self.routes[sr_idx],
                    "route_conf": round(float(preds["route_probs"][i, sr_idx]), 3),
                    "active_scripts": active_s or [top_sc],
                    "script_probs": s_probs,
                }
            )

        # Narrow-gutter left-vs-right column probe (catches parallel bilingual codices like Basel Psalter!)
        col_disagreement = False
        if layout_meta.get("has_two_columns") and len(col_scripts) >= 2:
            c0 = Counter(col_scripts[0]).most_common(1)[0][0]
            c1 = Counter(col_scripts[1]).most_common(1)[0][0]
            if c0 != c1:
                col_disagreement = True
        elif lr_probes:
            lr_vecs: list[np.ndarray] = []
            lr_cols: list[int] = []
            for pst in lr_probes:
                pv, pmeta = extract_combined_line_features(pst["image"], self.patch_codebook)
                if pmeta.get("valid", 0.0) > 0.5:
                    lr_vecs.append(pv)
                    lr_cols.append(int(pst["col_idx"]))
            if len(lr_vecs) >= 4 and (0 in lr_cols) and (1 in lr_cols):
                lr_pred = self.predict_vectors(np.stack(lr_vecs, axis=0))
                left_sp = lr_pred["script_probs"][np.array(lr_cols) == 0].mean(axis=0)
                right_sp = lr_pred["script_probs"][np.array(lr_cols) == 1].mean(axis=0)
                c0 = self.scripts[int(np.argmax(left_sp))]
                c1 = self.scripts[int(np.argmax(right_sp))]
                if c0 != c1 and float(left_sp.max()) >= 0.45 and float(right_sp.max()) >= 0.45:
                    col_disagreement = True
                    col_scripts[0].append(c0)
                    col_scripts[1].append(c1)

        # Mixed-script detection: >=2 scripts pass avg multi-label threshold OR strip/column script split!
        script_scores = {self.scripts[j]: round(float(avg_script_p[j]), 3) for j in range(len(self.scripts))}
        scripts_above = [sc for sc, pv in sorted(script_scores.items(), key=lambda kv: -kv[1]) if pv >= mixed_script_threshold]
        min_sec_strips = 2 if len(valid_strips) >= 4 else 1
        strip_majority_scripts = [
            sc for sc, cnt in strip_top_scripts.most_common()
            if cnt >= min_sec_strips and (cnt / len(valid_strips)) >= 0.30
        ]
        detected_scripts = list(dict.fromkeys(scripts_above + strip_majority_scripts))
        if not detected_scripts:
            detected_scripts = [self.scripts[int(np.argmax(avg_script_p))]]
        if col_disagreement and len(col_scripts) >= 2:
            c0_dom = Counter(col_scripts[0]).most_common(1)[0][0]
            c1_dom = Counter(col_scripts[1]).most_common(1)[0][0]
            detected_scripts = list(dict.fromkeys([c0_dom, c1_dom] + detected_scripts))

        is_mixed_script = len(detected_scripts) >= 2 or col_disagreement

        # Page scribe embedding & intra-page hand consistency (detects multi-hand folios!)
        embs = preds["embed"]
        page_emb = (embs * weights[:, None]).sum(axis=0)
        page_emb = page_emb / max(1e-6, float(np.linalg.norm(page_emb)))
        intra_sim = float(np.mean(embs @ page_emb)) if len(embs) > 1 else 1.0

        best_reg_idx = int(np.argmax(avg_region_p))
        top_routes = [
            {"route": self.routes[j], "prob": round(float(avg_route_p[j]), 4)}
            for j in np.argsort(-avg_route_p)[:3]
        ]

        return {
            "valid": True,
            "status": "MIXED_SCRIPT" if is_mixed_script else "OK",
            "recommended_route": best_route,
            "route_label": route_cfg.get("label", best_route),
            "kraken_preset": route_cfg.get("kraken_preset"),
            "kraken_ensemble": route_cfg.get("kraken_ensemble"),
            "vlm_rescue": route_cfg.get("vlm_rescue"),
            "rtl": bool(route_cfg.get("rtl", False)),
            "ocr_supported": bool(route_cfg.get("ocr_supported", True)),
            "confidence": round(best_conf, 4),
            "top_routes": top_routes,
            "scripts_detected": detected_scripts,
            "script_probs": script_scores,
            "is_mixed_script": bool(is_mixed_script),
            "two_column_script_split": bool(col_disagreement),
            "predicted_region": self.regions[best_reg_idx],
            "region_probs": {self.regions[j]: round(float(avg_region_p[j]), 3) for j in range(len(self.regions))},
            "predicted_century": round(est_century, 1),
            "intra_page_hand_coherence": round(intra_sim, 3),
            "multi_hand_flag": bool(len(embs) >= 4 and intra_sim < 0.72),
            "nearest_hands": self.nearest_hands(page_emb, top_k=top_k_hands),
            "scribe_embedding": [round(float(x), 5) for x in page_emb.tolist()],
            "n_strips_used": len(valid_strips),
            "layout": layout_meta,
            "strips": strip_reports,
        }

    def save(self, out_dir: Path, name: str = "script_router_v1") -> tuple[Path, Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = out_dir / f"{name}.npz"
        meta_path = out_dir / f"{name}.json"

        arrays: dict[str, np.ndarray] = {
            "mu": self.mu,
            "sd": self.sd,
            "hand_matrix": self.hand_matrix,
        }
        if self.patch_codebook is not None and self.patch_codebook.size > 0:
            arrays["patch_codebook"] = self.patch_codebook.astype(np.float32)
        for m_idx, mp in enumerate(self.ensemble_params):
            for k, v in mp.items():
                arrays[f"m{m_idx}_{k}"] = v
        np.savez_compressed(str(npz_path), **arrays)

        meta = {
            "version": 2,
            "name": name,
            "routes": list(self.routes),
            "scripts": list(self.scripts),
            "regions": list(self.regions),
            "feature_names": list(VISUAL_FEATURE_NAMES),
            "in_dim": self.in_dim,
            "h1_dim": self.h1_dim,
            "embed_dim": self.embed_dim,
            "ensemble_size": len(self.ensemble_params),
            "has_patch_codebook": bool(self.patch_codebook is not None and self.patch_codebook.size > 0),
            "patch_codebook_k": int(self.patch_codebook.shape[0]) if self.patch_codebook is not None else 0,
            "cent_mu": self.cent_mu,
            "cent_sd": self.cent_sd,
            "hand_prototypes": self.hand_prototypes,
            "metadata": self.metadata,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return npz_path, meta_path

    @classmethod
    def load(cls, model_dir: Path, name: str = "script_router_v1") -> "PaleographicRouterModel":
        meta_path = model_dir / f"{name}.json"
        npz_path = model_dir / f"{name}.npz"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ens_n = int(meta.get("ensemble_size", 1))
        obj = cls(
            routes=tuple(meta["routes"]),
            scripts=tuple(meta["scripts"]),
            regions=tuple(meta["regions"]),
            in_dim=int(meta["in_dim"]),
            h1_dim=int(meta["h1_dim"]),
            embed_dim=int(meta["embed_dim"]),
            ensemble_size=ens_n,
        )
        obj.cent_mu = float(meta["cent_mu"])
        obj.cent_sd = float(meta["cent_sd"])
        obj.hand_prototypes = meta.get("hand_prototypes") or []
        obj.metadata = meta.get("metadata") or {}

        with np.load(str(npz_path)) as data:
            obj.mu = data["mu"].astype(np.float32)
            obj.sd = data["sd"].astype(np.float32)
            obj.hand_matrix = data["hand_matrix"].astype(np.float32)
            if "patch_codebook" in data.files:
                obj.patch_codebook = data["patch_codebook"].astype(np.float32)
            param_keys = list(obj.ensemble_params[0].keys())
            if f"m0_{param_keys[0]}" in data.files:
                for m_idx in range(ens_n):
                    for k in param_keys:
                        obj.ensemble_params[m_idx][k] = data[f"m{m_idx}_{k}"].astype(np.float32)
            else:
                # Backwards-compatible v1 single-model load
                for k in param_keys:
                    obj.ensemble_params[0][k] = data[k].astype(np.float32)
            obj.params = obj.ensemble_params[0]
        return obj


# ---------------------------------------------------------------------------
# 3b. Wave B: Pretrained MobileNetV3-Small Multi-Task CNN Router (ONNX CPU)
# ---------------------------------------------------------------------------


def extract_soft_ink_strip(
    img_bgr: np.ndarray,
    *,
    target_h: int = 64,
    max_w: int = 512,
) -> tuple[np.ndarray, dict[str, float]]:
    """Convert any line strip into an illumination-invariant, margin-trimmed `uint8` (`64 x W`) soft-ink strip.

    Removes parchment color cast, scanner shadows, and empty left/right margins so the CNN
    learns pure glyph geometry (letterforms, diacritics, loops, serifs, slant) instead of paper tint!
    """
    empty = np.zeros((target_h, 0), dtype=np.uint8)
    if img_bgr is None or img_bgr.size == 0:
        return empty, {"valid": 0.0, "ink_fraction": 0.0}

    cleaned = clean_polygon_black_mask(img_bgr)
    gray = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY) if cleaned.ndim == 3 else cleaned.copy()
    h, w = gray.shape[:2]
    if h < 10 or w < 24:
        return empty, {"valid": 0.0, "ink_fraction": 0.0}

    scale = float(target_h) / float(h)
    norm_w = max(32, min(1400, int(round(w * scale))))
    gray = cv2.resize(
        gray,
        (norm_w, target_h),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
    )

    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=11.0)
    diff = np.clip(bg.astype(np.float32) - gray.astype(np.float32), 0.0, 255.0)
    p95 = float(np.percentile(diff, 95))
    p99 = float(np.percentile(diff, 99))
    # Standard manuscripts have p95 >= 11; thin ballpoint/fountain pen lines on clean white paper have p95 < 11 but sharp p99 >= 22!
    if p95 < 11.0 and p99 < 22.0:
        return empty, {"valid": 0.0, "ink_fraction": 0.0, "contrast_p90": p95 / 255.0}

    norm_scale = p95 if p95 >= 11.0 else max(p99 * 0.85, 1.0)
    soft = np.clip(diff / max(norm_scale, 1.0), 0.0, 1.0)
    col_act = np.where(soft.max(axis=0) > 0.22)[0]
    if len(col_act) >= 16:
        xl = max(0, int(col_act[0]) - 2)
        xr = min(norm_w, int(col_act[-1]) + 3)
        if xr - xl >= 24:
            soft = soft[:, xl:xr]

    ink_frac = float((soft > 0.30).mean())
    if ink_frac < 0.008 or ink_frac > 0.72:
        return empty, {"valid": 0.0, "ink_fraction": ink_frac}

    if soft.shape[1] > max_w:
        # Take centered segment up to max_w preserving native aspect ratio (zero squashing!)
        x0 = (soft.shape[1] - max_w) // 2
        soft = soft[:, x0 : x0 + max_w]

    u8 = np.clip(np.round(soft * 255.0), 0, 255).astype(np.uint8)
    return u8, {"valid": 1.0, "ink_fraction": ink_frac, "contrast_p90": p95 / 255.0}


def soft_ink_to_cnn_tensor(
    soft_ink_u8: np.ndarray,
    *,
    out_h: int = 64,
    out_w: int = 256,
    x_offset: int | None = None,
) -> np.ndarray:
    """Build a 3-channel `(3, out_h, out_w)` float32 tensor `[soft_ink, |Sobel_x|, |Sobel_y|]` in `[-1, 1]`."""
    h, w = soft_ink_u8.shape[:2]
    if h != out_h:
        nw = max(16, int(round(w * (out_h / max(1.0, float(h))))))
        soft_ink_u8 = cv2.resize(soft_ink_u8, (nw, out_h), interpolation=cv2.INTER_AREA)
        h, w = soft_ink_u8.shape[:2]

    canvas = np.zeros((out_h, out_w), dtype=np.float32)
    f_ink = soft_ink_u8.astype(np.float32) / 255.0
    if w >= out_w:
        x0 = ((w - out_w) // 2) if x_offset is None else max(0, min(w - out_w, int(x_offset)))
        canvas[:, :] = f_ink[:, x0 : x0 + out_w]
    else:
        pad_l = (out_w - w) // 2
        canvas[:, pad_l : pad_l + w] = f_ink

    gx = np.abs(cv2.Sobel(canvas, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(canvas, cv2.CV_32F, 0, 1, ksize=3))
    ch0 = canvas
    ch1 = np.clip(gx * 0.5, 0.0, 1.0)
    ch2 = np.clip(gy * 0.5, 0.0, 1.0)
    stacked = np.stack([ch0, ch1, ch2], axis=0).astype(np.float32)
    return (stacked - 0.5) / 0.5


class PaleographicCnnRouter:
    """Fast native-Windows ONNXRuntime inference wrapper for the pretrained MobileNetV3-Small multi-task router.

    Implements the exact same `route_image()` and `nearest_hands()` interface as `PaleographicRouterModel`!
    """

    def __init__(
        self,
        onnx_path: Path,
        meta: dict[str, Any],
        *,
        intra_threads: int = 4,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.routes = tuple(meta["routes"])
        self.scripts = tuple(meta["scripts"])
        self.regions = tuple(meta["regions"])
        self.in_h = int(meta.get("in_h", 64))
        self.in_w = int(meta.get("in_w", 256))
        self.embed_dim = int(meta.get("embed_dim", 128))
        self.cent_mu = float(meta.get("cent_mu", 13.0))
        self.cent_sd = float(meta.get("cent_sd", 5.0))
        self.hand_prototypes: list[dict[str, Any]] = meta.get("hand_prototypes") or []
        proto_vecs = meta.get("hand_matrix") or []
        self.hand_matrix = (
            np.array(proto_vecs, dtype=np.float32)
            if proto_vecs
            else np.zeros((0, self.embed_dim), dtype=np.float32)
        )
        self.metadata: dict[str, Any] = meta.get("metadata") or {}

        sc_idx = {s: i for i, s in enumerate(self.scripts)}
        self._route_script_idx = np.array(
            [sc_idx.get(ROUTER_ROUTES.get(r, {}).get("script", "latin"), 0) for r in self.routes],
            dtype=np.int64,
        )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(intra_threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._input_name = self._sess.get_inputs()[0].name

    @classmethod
    def load(cls, model_dir: Path, name: str = "script_router_cnn_v1", *, intra_threads: int = 4) -> "PaleographicCnnRouter":
        meta_path = model_dir / f"{name}.json"
        onnx_path = model_dir / f"{name}.onnx"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return cls(onnx_path, meta, intra_threads=intra_threads)

    def predict_tensors(self, batch_nchw: np.ndarray, *, hierarchical_coupling: bool = True) -> dict[str, np.ndarray]:
        x = np.ascontiguousarray(batch_nchw, dtype=np.float32)
        outs = self._sess.run(None, {self._input_name: x})
        route_logits, script_logits, region_logits, cent_raw, emb = outs
        route_probs = _softmax(route_logits)
        script_probs = _sigmoid(script_logits)
        region_probs = _softmax(region_logits)
        cent_est = cent_raw.reshape(-1) * self.cent_sd + self.cent_mu
        emb_norm = emb / np.maximum(1e-6, np.linalg.norm(emb, axis=1, keepdims=True))

        if hierarchical_coupling and len(self._route_script_idx) == len(self.routes):
            sc_gate = 0.15 + 0.85 * script_probs[:, self._route_script_idx]
            coupled = route_probs * sc_gate
            route_probs = coupled / np.maximum(1e-9, coupled.sum(axis=1, keepdims=True))

        return {
            "route_probs": route_probs,
            "route_idx": np.argmax(route_probs, axis=1),
            "script_probs": script_probs,
            "region_probs": region_probs,
            "century": cent_est,
            "embed": emb_norm,
        }

    def nearest_hands(self, embed_vec: np.ndarray, top_k: int = 4) -> list[dict[str, Any]]:
        if self.hand_matrix.shape[0] == 0:
            return []
        q = embed_vec.astype(np.float32)
        q = q / max(1e-6, float(np.linalg.norm(q)))
        sims = self.hand_matrix @ q
        order = np.argsort(-sims)[:top_k]
        return [
            {
                **self.hand_prototypes[int(j)],
                "similarity": round(float(sims[int(j)]), 3),
            }
            for j in order
        ]

    def route_image(
        self,
        image_or_path: Path | str | np.ndarray,
        *,
        max_strips: int = 12,
        mixed_script_threshold: float = 0.45,
        top_k_hands: int = 4,
        enable_tiebreaker: bool = False,
        tiebreaker_threshold: float = 0.78,
        tiebreaker_scorer: Any = None,
    ) -> dict[str, Any]:
        """Classify an image (line strip or full folio) via MobileNetV3-Small ONNX on CPU."""
        if isinstance(image_or_path, np.ndarray):
            bgr = image_or_path
        else:
            bgr = read_image_unicode(image_or_path)
        if bgr is None or bgr.size == 0:
            raise ValueError(f"Could not read image for CNN routing: {image_or_path}")

        # Strip synthetic institutional copyright/URL footer banners (e.g. Heidelberg UB,
        # DigiVatLib) before slicing strips so printed Latin URLs never contaminate routing.
        if bgr.shape[0] >= 400 and bgr.shape[1] >= 400:
            from rediscover.ocr.layout import strip_institutional_footer_bar

            bgr, _footer_info = strip_institutional_footer_bar(bgr)

        strips, layout_meta = extract_page_line_strips(bgr, max_strips=max_strips)
        lr_probes = layout_meta.pop("lr_probe_strips", [])

        tensors: list[np.ndarray] = []
        strip_to_tidxs: list[list[int]] = []
        valid_strips: list[dict[str, Any]] = []
        for st in strips:
            soft_u8, meta = extract_soft_ink_strip(st["image"], target_h=self.in_h, max_w=640)
            if meta.get("valid", 0.0) < 0.5:
                continue
            w = soft_u8.shape[1]
            tidxs: list[int] = []
            if w >= int(self.in_w * 1.45):
                # Multi-crop wide lines (left-center & right-center) so we see more glyphs per line!
                for off in (int(w * 0.12), max(0, int(w * 0.88) - self.in_w)):
                    tidxs.append(len(tensors))
                    tensors.append(soft_ink_to_cnn_tensor(soft_u8, out_h=self.in_h, out_w=self.in_w, x_offset=off))
            else:
                tidxs.append(len(tensors))
                tensors.append(soft_ink_to_cnn_tensor(soft_u8, out_h=self.in_h, out_w=self.in_w))
            strip_to_tidxs.append(tidxs)
            valid_strips.append({**st, "ink_fraction": round(float(meta["ink_fraction"]), 4)})

        if not tensors:
            return {
                "valid": False,
                "status": "BLANK_OR_LOW_INK",
                "recommended_route": None,
                "kraken_preset": None,
                "vlm_rescue": None,
                "confidence": 0.0,
                "scripts_detected": [],
                "is_mixed_script": False,
                "layout": layout_meta,
            }

        raw_preds = self.predict_tensors(np.stack(tensors, axis=0))
        # Pool multi-crop predictions back to 1 prediction per strip
        n_st = len(valid_strips)
        s_route_p = np.zeros((n_st, len(self.routes)), dtype=np.float32)
        s_script_p = np.zeros((n_st, len(self.scripts)), dtype=np.float32)
        s_region_p = np.zeros((n_st, len(self.regions)), dtype=np.float32)
        s_cent = np.zeros(n_st, dtype=np.float32)
        s_emb = np.zeros((n_st, self.embed_dim), dtype=np.float32)
        for i, idxs in enumerate(strip_to_tidxs):
            s_route_p[i] = raw_preds["route_probs"][idxs].mean(axis=0)
            s_script_p[i] = raw_preds["script_probs"][idxs].mean(axis=0)
            s_region_p[i] = raw_preds["region_probs"][idxs].mean(axis=0)
            s_cent[i] = float(raw_preds["century"][idxs].mean())
            e = raw_preds["embed"][idxs].mean(axis=0)
            s_emb[i] = e / max(1e-6, float(np.linalg.norm(e)))

        weights = np.array([max(0.5, float(s.get("energy", 1.0))) for s in valid_strips], dtype=np.float32)
        weights /= weights.sum()

        avg_route_p = (s_route_p * weights[:, None]).sum(axis=0)
        avg_script_p = (s_script_p * weights[:, None]).sum(axis=0)
        avg_region_p = (s_region_p * weights[:, None]).sum(axis=0)
        est_century = float((s_cent * weights).sum())

        best_r_idx = int(np.argmax(avg_route_p))
        best_route = self.routes[best_r_idx]
        route_cfg = ROUTER_ROUTES.get(best_route, {})
        best_conf = float(avg_route_p[best_r_idx])

        strip_reports: list[dict[str, Any]] = []
        col_scripts: dict[int, list[str]] = defaultdict(list)
        strip_top_scripts: Counter[str] = Counter()
        for i, st in enumerate(valid_strips):
            sr_idx = int(np.argmax(s_route_p[i]))
            s_probs = {self.scripts[j]: round(float(s_script_p[i, j]), 3) for j in range(len(self.scripts))}
            active_s = [sc for sc, pv in s_probs.items() if pv >= 0.45]
            top_sc = self.scripts[int(np.argmax(s_script_p[i]))]
            strip_top_scripts[top_sc] += 1
            col_scripts[int(st.get("col_idx", 0))].append(top_sc)
            strip_reports.append(
                {
                    "bbox": st["bbox"],
                    "col_idx": int(st.get("col_idx", 0)),
                    "route": self.routes[sr_idx],
                    "route_conf": round(float(s_route_p[i, sr_idx]), 3),
                    "active_scripts": active_s or [top_sc],
                    "script_probs": s_probs,
                }
            )

        # Narrow-gutter left-vs-right column bilingual check
        col_disagreement = False
        if layout_meta.get("has_two_columns") and len(col_scripts) >= 2:
            c0 = Counter(col_scripts[0]).most_common(1)[0][0]
            c1 = Counter(col_scripts[1]).most_common(1)[0][0]
            if c0 != c1:
                col_disagreement = True
        elif lr_probes:
            lr_t: list[np.ndarray] = []
            lr_cols: list[int] = []
            for pst in lr_probes:
                su8, pm = extract_soft_ink_strip(pst["image"], target_h=self.in_h, max_w=self.in_w)
                if pm.get("valid", 0.0) > 0.5:
                    lr_t.append(soft_ink_to_cnn_tensor(su8, out_h=self.in_h, out_w=self.in_w))
                    lr_cols.append(int(pst["col_idx"]))
            if len(lr_t) >= 4 and (0 in lr_cols) and (1 in lr_cols):
                lr_pred = self.predict_tensors(np.stack(lr_t, axis=0))
                left_sp = lr_pred["script_probs"][np.array(lr_cols) == 0].mean(axis=0)
                right_sp = lr_pred["script_probs"][np.array(lr_cols) == 1].mean(axis=0)
                c0 = self.scripts[int(np.argmax(left_sp))]
                c1 = self.scripts[int(np.argmax(right_sp))]
                if c0 != c1 and float(left_sp.max()) >= 0.45 and float(right_sp.max()) >= 0.45:
                    col_disagreement = True
                    col_scripts[0].append(c0)
                    col_scripts[1].append(c1)

        script_scores = {self.scripts[j]: round(float(avg_script_p[j]), 3) for j in range(len(self.scripts))}
        scripts_above = [sc for sc, pv in sorted(script_scores.items(), key=lambda kv: -kv[1]) if pv >= mixed_script_threshold]
        min_sec_strips = 2 if len(valid_strips) >= 4 else 1
        strip_majority_scripts = [
            sc for sc, cnt in strip_top_scripts.most_common()
            if cnt >= min_sec_strips and (cnt / len(valid_strips)) >= 0.30
        ]
        detected_scripts = list(dict.fromkeys(scripts_above + strip_majority_scripts))
        if not detected_scripts:
            detected_scripts = [self.scripts[int(np.argmax(avg_script_p))]]
        if col_disagreement and len(col_scripts) >= 2:
            c0_dom = Counter(col_scripts[0]).most_common(1)[0][0]
            c1_dom = Counter(col_scripts[1]).most_common(1)[0][0]
            detected_scripts = list(dict.fromkeys([c0_dom, c1_dom] + detected_scripts))

        is_mixed_script = len(detected_scripts) >= 2 or col_disagreement

        page_emb = (s_emb * weights[:, None]).sum(axis=0)
        page_emb = page_emb / max(1e-6, float(np.linalg.norm(page_emb)))
        intra_sim = float(np.mean(s_emb @ page_emb)) if len(s_emb) > 1 else 1.0

        best_reg_idx = int(np.argmax(avg_region_p))
        top_routes = [
            {"route": self.routes[j], "prob": round(float(avg_route_p[j]), 4)}
            for j in np.argsort(-avg_route_p)[:3]
        ]

        result: dict[str, Any] = {
            "valid": True,
            "backend": "mobilenetv3_onnx",
            "status": "MIXED_SCRIPT" if is_mixed_script else "OK",
            "recommended_route": best_route,
            "route_label": route_cfg.get("label", best_route),
            "kraken_preset": route_cfg.get("kraken_preset"),
            "kraken_ensemble": route_cfg.get("kraken_ensemble"),
            "vlm_rescue": route_cfg.get("vlm_rescue"),
            "rtl": bool(route_cfg.get("rtl", False)),
            "ocr_supported": bool(route_cfg.get("ocr_supported", True)),
            "confidence": round(best_conf, 4),
            "top_routes": top_routes,
            "scripts_detected": detected_scripts,
            "script_probs": script_scores,
            "is_mixed_script": bool(is_mixed_script),
            "two_column_script_split": bool(col_disagreement),
            "predicted_region": self.regions[best_reg_idx],
            "region_probs": {self.regions[j]: round(float(avg_region_p[j]), 3) for j in range(len(self.regions))},
            "predicted_century": round(est_century, 1),
            "intra_page_hand_coherence": round(intra_sim, 3),
            "multi_hand_flag": bool(len(s_emb) >= 4 and intra_sim < 0.72),
            "nearest_hands": self.nearest_hands(page_emb, top_k=top_k_hands),
            "scribe_embedding": [round(float(x), 5) for x in page_emb.tolist()],
            "n_strips_used": len(valid_strips),
            "layout": layout_meta,
            "strips": strip_reports,
        }
        if enable_tiebreaker:
            result = tiebreak_route_with_kraken(
                result,
                valid_strips,
                conf_threshold=tiebreaker_threshold,
                line_scorer=tiebreaker_scorer,
            )
        return result


def _route_to_lexicon_script(route_name: str) -> str:
    """Map a fine-grained router route to its calibrated `lex3` dictionary key."""
    if route_name in {"german_kanzlei", "german_kurrent"}:
        return "german"
    if route_name in {"european_early_modern", "modern_cursive_19_20c"}:
        return "european"
    if route_name in {"latin_medieval", "western_humanist_16c"}:
        return "latin"
    if route_name == "persian_nastaliq":
        return "arabic"
    return str(ROUTER_ROUTES.get(route_name, {}).get("script") or "latin")


def _build_probe_strip_sheet(strips: list[dict[str, Any]], max_probe_strips: int = 2) -> np.ndarray | None:
    """Stack up to `max_probe_strips` highest-energy cropped strips into one compact parchment probe sheet."""
    ranked = sorted(
        [s for s in strips if isinstance(s.get("image"), np.ndarray) and s["image"].size > 0],
        key=lambda s: -float(s.get("energy", 1.0)),
    )[: max(1, int(max_probe_strips))]
    if not ranked:
        return None
    pad_y, pad_x = 32, 32
    max_w = max(int(s["image"].shape[1]) for s in ranked)
    total_h = sum(int(s["image"].shape[0]) for s in ranked) + pad_y * (len(ranked) + 1)
    sample_im = ranked[0]["image"]
    if sample_im.ndim == 2:
        med_val = int(np.median(sample_im))
        bg_color = (med_val, med_val, med_val)
    else:
        bg_color = tuple(int(np.median(sample_im[:, :, c])) for c in range(3))
    canvas = np.empty((total_h, max_w + 2 * pad_x, 3), dtype=np.uint8)
    canvas[:, :] = bg_color
    y = pad_y
    for s in ranked:
        im = s["image"]
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        sh, sw = im.shape[:2]
        x0 = pad_x + (max_w - sw) // 2
        canvas[y : y + sh, x0 : x0 + sw] = im
        y += sh + pad_y
    return canvas


def _default_kraken_probe_scorer(
    probe_bgr: np.ndarray,
    route_name: str,
    *,
    data_root: Path | None = None,
    threads: int = 8,
) -> dict[str, Any]:
    """Run a fast greedy 2-line probe through the Warm WSL2 Kraken Daemon for a candidate route."""
    import tempfile

    from rediscover.ocr.adapters.kraken_daemon import transcribe_page_kraken_warm
    from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS

    rcfg = ROUTER_ROUTES.get(route_name) or {}
    preset_id = rcfg.get("kraken_preset")
    fallback_id = rcfg.get("kraken_fallback")
    candidates = [pid for pid in (preset_id, fallback_id) if pid and pid in KRAKEN_MODELS]
    if not candidates:
        return {"ok": False, "error": f"No Kraken preset registered for {route_name}"}

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        cv2.imwrite(str(tmp_path), probe_bgr)
        last_err = ""
        for pid in candidates:
            mcfg = KRAKEN_MODELS[pid]
            try:
                page = transcribe_page_kraken_warm(
                    tmp_path,
                    model_path=str(mcfg["path"]),
                    script=str(mcfg.get("script") or rcfg.get("script") or "latin"),
                    rtl=bool(rcfg.get("rtl", mcfg.get("rtl", False))),
                    legacy_segment=True,
                    decode_mode="greedy",
                    data_root=data_root,
                    threads=threads,
                )
                return {
                    "ok": True,
                    "preset": pid,
                    "text": page.text or "",
                    "confidence": float(page.confidence or 0.0),
                }
            except Exception as exc:
                last_err = str(exc)
        return {"ok": False, "error": last_err or "Kraken warm probe failed"}
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


_MULTILINGUAL_SCRIPT_FALLBACK_ROUTE: dict[str, str] = {
    "greek": "greek_byzantine",
    "hebrew": "hebrew_genizah",
    "arabic": "arabic_naskh",
    "latin": "european_early_modern",
    "cyrillic": "slavonic_cyrillic",
    "syriac": "syriac_codex",
    "coptic": "coptic_codex",
    "ethiopic": "ethiopic_geez",
    "armenian": "armenian_bolorgir",
    "devanagari": "sanskrit_devanagari",
    "tibetan": "tibetan_uchen",
    "glagolitic": "glagolitic",
}

_EXTENDED_UNICODE_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "hebrew": ((0x0590, 0x05FF),),
    "arabic": ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF)),
    "syriac": ((0x0700, 0x074F),),
    "greek": ((0x0370, 0x03FF), (0x1F00, 0x1FFF)),
    "latin": ((0x0041, 0x007A), (0x00C0, 0x024F), (0x1E00, 0x1EFF), (0xA720, 0xA7FF)),
    "cyrillic": ((0x0400, 0x04FF), (0x0500, 0x052F), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)),
    "armenian": ((0x0530, 0x058F),),
    "ethiopic": ((0x1200, 0x137F),),
    "devanagari": ((0x0900, 0x097F),),
    "coptic": ((0x2C80, 0x2CFF),),
    "tibetan": ((0x0F00, 0x0FFF),),
    "glagolitic": ((0x2C00, 0x2C5F),),
}


def detect_dominant_unicode_script(text: str) -> tuple[str | None, float, int]:
    """Identify the dominant Unicode script family in a transcribed probe snippet."""
    counts: Counter[str] = Counter()
    total = 0
    for ch in text:
        cp = ord(ch)
        for sname, ranges in _EXTENDED_UNICODE_RANGES.items():
            if any(lo <= cp <= hi for lo, hi in ranges):
                counts[sname] += 1
                total += 1
                break
    if total == 0:
        return None, 0.0, 0
    dom, cnt = counts.most_common(1)[0]
    return dom, float(cnt) / float(total), total


def _default_multilingual_probe_scorer(
    probe_bgr: np.ndarray,
    *,
    data_root: Path | None = None,
    threads: int = 4,
) -> dict[str, Any]:
    """Run a single 2-strip CPU probe through `ppocrv6_multilingual` to disambiguate script family."""
    import tempfile

    from rediscover.ocr.adapters.kraken_daemon import transcribe_page_kraken_warm
    from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS, KRAKEN_SEG_MODELS

    mcfg = KRAKEN_MODELS.get("ppocrv6_multilingual")
    if not mcfg:
        return {"ok": False, "error": "ppocrv6_multilingual preset not registered"}
    scfg = KRAKEN_SEG_MODELS.get("blla_wave7_commercial") or KRAKEN_SEG_MODELS.get("blla_default")
    seg_path = str(scfg["path"]) if scfg else None

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        # Pad compact 2-strip probe sheets onto a realistic parchment canvas (>= 720x900)
        # so BLLA neural baseline segmentation reliably detects the probe lines!
        ph, pw = probe_bgr.shape[:2]
        if ph < 720 or pw < 900:
            th, tw = max(720, ph + 160), max(900, pw + 160)
            if probe_bgr.ndim == 2:
                med = int(np.median(probe_bgr))
                bg = (med, med, med)
                src_im = cv2.cvtColor(probe_bgr, cv2.COLOR_GRAY2BGR)
            else:
                bg = tuple(int(np.median(probe_bgr[:, :, c])) for c in range(3))
                src_im = probe_bgr
            padded = np.empty((th, tw, 3), dtype=np.uint8)
            padded[:, :] = bg
            y0 = (th - ph) // 2
            x0 = (tw - pw) // 2
            padded[y0 : y0 + ph, x0 : x0 + pw] = src_im
            cv2.imwrite(str(tmp_path), padded)
        else:
            cv2.imwrite(str(tmp_path), probe_bgr)
        page = transcribe_page_kraken_warm(
            tmp_path,
            model_path=str(mcfg["path"]),
            seg_model_path=seg_path,
            seg_device="cpu",
            rec_device="cpu",
            script="latin",
            rtl=False,
            legacy_segment=seg_path is None,
            decode_mode="greedy",
            data_root=data_root,
            threads=threads,
        )
        return {
            "ok": True,
            "preset": "ppocrv6_multilingual",
            "text": page.text or "",
            "confidence": float(page.confidence or 0.0),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def tiebreak_route_with_kraken(
    route_result: dict[str, Any],
    strips: list[dict[str, Any]],
    *,
    conf_threshold: float = 0.78,
    close_margin_threshold: float = 0.12,
    margin: float = 0.04,
    max_probe_strips: int = 2,
    line_scorer: Any = None,
    data_root: Path | None = None,
    multilingual_probe_threshold: float = 0.50,
    multilingual_scorer: Any = None,
    enable_multilingual_rescue: bool = True,
) -> dict[str, Any]:
    """Wave C Top-2 Warm Kraken 2-Line Tie-Breaker + Wave 8/9 Low-Confidence Multilingual Script Rescue.

    1. When `conf < multilingual_probe_threshold` (default `0.50`, e.g., slanted uphill pencil, postal
       envelopes, fibrous papyri, or 3-column stained leaves), runs a single 2-strip `ppocrv6_multilingual`
       probe to inspect the actual Unicode script family. If it decisively disagrees with Top-1's script
       family (purity >= 0.75, conf >= 0.62, >= 6 letters), promotes the best route for the detected script
       family directly (even if it was outside the visual Top-2!).
    2. Otherwise, for ambiguous predictions (`conf < conf_threshold` OR `(p1 - p2) < close_margin_threshold`),
       scores Top-1 vs Top-2 by `0.50 * CTC_conf + 0.50 * lex3_ratio + 0.15 * visual_prior` and flips when
       Top-2 wins decisively.
    """
    import time

    if not route_result.get("valid"):
        return route_result
    conf = float(route_result.get("confidence", 0.0))
    top_routes = list(route_result.get("top_routes") or [])
    if len(top_routes) < 2:
        if conf >= conf_threshold:
            route_result["tiebreaker"] = {"triggered": False, "reason": "confident_top1", "flipped": False}
        else:
            route_result["tiebreaker"] = {"triggered": False, "reason": "single_candidate", "flipped": False}
        return route_result

    r1 = str(top_routes[0]["route"])
    r2 = str(top_routes[1]["route"])
    p1 = float(top_routes[0].get("prob", 0.0))
    p2 = float(top_routes[1].get("prob", 0.0))
    close_margin = (p1 - p2) < close_margin_threshold
    if conf >= conf_threshold and not close_margin:
        route_result["tiebreaker"] = {"triggered": False, "reason": "confident_top1", "flipped": False}
        return route_result
    if r1 == r2:
        route_result["tiebreaker"] = {"triggered": False, "reason": "identical_candidates", "flipped": False}
        return route_result

    probe_bgr = _build_probe_strip_sheet(strips, max_probe_strips=max_probe_strips)
    if probe_bgr is None:
        route_result["tiebreaker"] = {"triggered": False, "reason": "no_probe_strips", "flipped": False}
        return route_result

    t0 = time.perf_counter()
    c1_cfg = ROUTER_ROUTES.get(r1) or {}
    c1_script = str(c1_cfg.get("script") or "")

    # Stage 2a: Low-confidence (< 0.45) multilingual Unicode-script rescue
    ml_probe_meta: dict[str, Any] | None = None
    if (
        enable_multilingual_rescue
        and conf < multilingual_probe_threshold
        and (multilingual_scorer is not None or line_scorer is None)
    ):
        ml_fn = multilingual_scorer or (lambda im: _default_multilingual_probe_scorer(im, data_root=data_root))
        try:
            ml_res = ml_fn(probe_bgr)
        except Exception as exc:
            ml_res = {"ok": False, "error": str(exc)}
        if ml_res and ml_res.get("ok"):
            ml_txt = str(ml_res.get("text") or "").strip()
            ml_conf = float(ml_res.get("confidence", 0.0))
            dom_script, purity, n_letters = detect_dominant_unicode_script(ml_txt)
            ml_probe_meta = {
                "triggered": True,
                "detected_script": dom_script,
                "purity": round(purity, 3),
                "n_letters": n_letters,
                "confidence": round(ml_conf, 4),
                "text_snippet": ml_txt[:60],
            }
            if dom_script and dom_script != c1_script and n_letters >= 6 and purity >= 0.60:
                # Pick highest-probability visual route matching the detected Unicode script, or canonical fallback
                matched_route = None
                matched_prob = 0.0
                for tr in top_routes:
                    tr_name = str(tr["route"])
                    if (ROUTER_ROUTES.get(tr_name) or {}).get("script") == dom_script:
                        matched_route = tr_name
                        matched_prob = float(tr.get("prob", 0.0))
                        break
                if matched_route is None:
                    matched_route = _MULTILINGUAL_SCRIPT_FALLBACK_ROUTE.get(dom_script)
                if matched_route and matched_route in ROUTER_ROUTES:
                    if ml_conf >= 0.62 and purity >= 0.75:
                        wcfg = ROUTER_ROUTES[matched_route]
                        route_result["recommended_route"] = matched_route
                        route_result["route_label"] = wcfg.get("label", matched_route)
                        route_result["kraken_preset"] = wcfg.get("kraken_preset")
                        route_result["kraken_ensemble"] = wcfg.get("kraken_ensemble")
                        route_result["vlm_rescue"] = wcfg.get("vlm_rescue")
                        route_result["rtl"] = bool(wcfg.get("rtl", False))
                        route_result["primary_script"] = dom_script
                        route_result["confidence"] = round(min(0.92, max(matched_prob, ml_conf * 0.85)), 4)
                        rest = [tr for tr in top_routes if tr.get("route") != matched_route]
                        route_result["top_routes"] = [
                            {"route": matched_route, "prob": round(max(matched_prob, ml_conf * 0.85), 4)}
                        ] + rest
                        route_result["tiebreaker"] = {
                            "triggered": True,
                            "flipped": True,
                            "reason": "multilingual_unicode_script_rescue",
                            "before": r1,
                            "after": matched_route,
                            "multilingual_probe": ml_probe_meta,
                            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        }
                        return route_result
                    # Moderate signal: promote into Top-2 slot for head-to-head comparison below
                    r2 = matched_route
                    p2 = max(p2, matched_prob)

    # Skip if both routes use the exact same Kraken preset AND same lexicon script (nothing to distinguish!)
    c2_cfg = ROUTER_ROUTES.get(r2) or {}
    if (
        line_scorer is None
        and c1_cfg.get("kraken_preset") == c2_cfg.get("kraken_preset")
        and _route_to_lexicon_script(r1) == _route_to_lexicon_script(r2)
    ):
        route_result["tiebreaker"] = {
            "triggered": False,
            "reason": "same_preset_and_lexicon",
            "flipped": False,
            **({"multilingual_probe": ml_probe_meta} if ml_probe_meta else {}),
        }
        return route_result

    from rediscover.ocr.lexicon import lexicon_hits

    scorer = line_scorer or (lambda im, rn: _default_kraken_probe_scorer(im, rn, data_root=data_root))
    scored: list[dict[str, Any]] = []
    for rname, prior in ((r1, p1), (r2, p2)):
        try:
            res = scorer(probe_bgr, rname)
        except Exception as exc:
            res = {"ok": False, "error": str(exc)}
        if not res or not res.get("ok", True):
            route_result["tiebreaker"] = {
                "triggered": True,
                "flipped": False,
                "error": str((res or {}).get("error") or f"probe failed for {rname}"),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
            return route_result
        txt = str(res.get("text") or "").strip()
        ctc_c = max(0.0, min(1.0, float(res.get("confidence", 0.0))))
        lex_sc = _route_to_lexicon_script(rname)
        lh = lexicon_hits(txt, lex_sc) if txt else {"lex3": 0, "lex3_ratio": 0.0, "tokens": 0}
        lex3_cnt = int(lh.get("lex3", 0))
        tok_cnt = int(lh.get("tokens", 0))
        # Laplace-smoothed lex3 ratio prevents a 1-of-2 lucky token hit from inflating lex3_ratio to 0.50
        lex_r = float(lex3_cnt) / float(tok_cnt + 4) if tok_cnt > 0 else 0.0
        empty_pen = -0.12 if len(txt) < 3 else 0.0
        combined = 0.50 * ctc_c + 0.50 * lex_r + 0.15 * prior + empty_pen
        scored.append(
            {
                "route": rname,
                "visual_prior": round(prior, 4),
                "ctc_conf": round(ctc_c, 4),
                "lex_script": lex_sc,
                "lex3": int(lh.get("lex3", 0)),
                "lex3_ratio": round(lex_r, 4),
                "combined_score": round(combined, 4),
                "text_snippet": txt[:60],
            }
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    flipped = (scored[1]["combined_score"] - scored[0]["combined_score"]) >= margin
    winner = r2 if flipped else r1
    if flipped:
        wcfg = ROUTER_ROUTES.get(winner) or {}
        route_result["recommended_route"] = winner
        route_result["route_label"] = wcfg.get("label", winner)
        route_result["kraken_preset"] = wcfg.get("kraken_preset")
        route_result["kraken_ensemble"] = wcfg.get("kraken_ensemble")
        route_result["vlm_rescue"] = wcfg.get("vlm_rescue")
        route_result["rtl"] = bool(wcfg.get("rtl", False))
        route_result["confidence"] = round(min(0.95, max(p2, scored[1]["combined_score"])), 4)
        # Keep top_routes ordered with new winner first
        rest = [tr for tr in top_routes if tr.get("route") != winner]
        route_result["top_routes"] = [{"route": winner, "prob": round(max(p2, scored[1]["combined_score"]), 4)}] + rest

    route_result["tiebreaker"] = {
        "triggered": True,
        "flipped": bool(flipped),
        "before": r1,
        "after": winner,
        "candidates": scored,
        **({"multilingual_probe": ml_probe_meta} if ml_probe_meta else {}),
        "elapsed_ms": elapsed_ms,
    }
    return route_result


def load_best_router(
    model_dir: Path | None = None,
    *,
    prefer_cnn: bool = True,
) -> PaleographicCnnRouter | PaleographicRouterModel:
    """Load the best available local router (MobileNetV3-Small ONNX v3 -> v2 -> v1 if installed, else NumPy MLP)."""
    mdir = model_dir if model_dir is not None else default_router_model_dir()
    if prefer_cnn:
        for cname in (
            "script_router_cnn_v5",
            "script_router_cnn_v4",
            "script_router_cnn_v3",
            "script_router_cnn_v2",
            "script_router_cnn_v1",
        ):
            if (mdir / f"{cname}.onnx").exists() and (mdir / f"{cname}.json").exists():
                try:
                    return PaleographicCnnRouter.load(mdir, cname)
                except Exception:
                    continue
    return PaleographicRouterModel.load(mdir, "script_router_v1")


# ---------------------------------------------------------------------------
# 4. Stage 2: Micro Text Language, Mixed-Script & Transliteration Sorter
# ---------------------------------------------------------------------------

# Unicode block detectors
_SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "hebrew": ((0x0590, 0x05FF),),
    "arabic": ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF)),
    "syriac": ((0x0700, 0x074F),),
    "greek": ((0x0370, 0x03FF), (0x1F00, 0x1FFF)),
    "latin": ((0x0041, 0x007A), (0x00C0, 0x024F), (0x1E00, 0x1EFF), (0xA720, 0xA7FF)),
    "devanagari": ((0x0900, 0x097F),),
    "coptic": ((0x2C80, 0x2CFF),),
    "tibetan": ((0x0F00, 0x0FFF),),
    "glagolitic": ((0x2C00, 0x2C5F),),
}

# Judaeo-Arabic diagnostic particles/words in Hebrew script (Arabic language written in Hebrew letters!)
_JA_STRONG_TOKENS: set[str] = {
    "אלדי", "אלתי", "פי", "עלי", "ענד", "אלי", "מנה", "מנהא", "קאל", "קד", "כאן", "כאנת",
    "הדא", "הדה", "דלך", "פאן", "ואן", "לם", "לאן", "איצא", "חתי", "מתל", "גמיע", "כתאב",
    "אללה", "אלסלאם", "אלאמר", "אלנאס", "אלשיוך", "אלשיך", "חצרה", "מולאי", "אלדראהם",
    "דינאר", "דנאיר", "אלדינאר", "אנא", "נחן", "אנת", "הו", "הי", "אדא", "אמא", "תום",
    "תמאם", "וקד", "פאנה", "באללה", "עז", "וגל", "אלעאלמין", "אלחמד", "ללה", "כמא",
    "אלממלוך", "יכדמה", "יקבל", "אלארץ", "אלקדים", "אלמדינה", "פסטאט", "מצר", "אלשאם",
    "בעד", "קבל", "ענה", "בה", "פיה", "פיהא", "עליה", "אליה", "מע", "מעה", "גיר", "סוא",
}

_HEBREW_STRONG_TOKENS: set[str] = {
    "אשר", "הוא", "היא", "היה", "יהיה", "לאמר", "ויאמר", "את", "של", "הזה", "הזאת", "אלה",
    "בני", "ישראל", "הקדוש", "ברוך", "אמן", "סלה", "שלום", "הרב", "החבר", "רבינו", "הגאון",
    "אדונינו", "ישמרהו", "צורו", "השם", "תורה", "מצוה", "שבת", "חדש", "שנת", "ליצירה",
    "כי", "אם", "גם", "כל", "אין", "יש", "עוד", "מאד", "היום", "לפני", "אחרי", "תחת",
}

_ARABIC_TRANSLIT_CHARS = set("āīūṭṣḥḍẓġḫšğṯḏʿʾĀĪŪṬṢḤḌẒĠḪŠĞ")


def profile_unicode_scripts(text: str) -> dict[str, Any]:
    """Count exact alphabetic characters per Unicode script and flag mixed-script text."""
    counts: Counter[str] = Counter()
    total_alpha = 0
    for ch in text or "":
        if not ch.isalpha():
            continue
        cp = ord(ch)
        matched = None
        for sc, ranges in _SCRIPT_RANGES.items():
            if any(lo <= cp <= hi for lo, hi in ranges):
                matched = sc
                break
        if matched:
            counts[matched] += 1
            total_alpha += 1

    if total_alpha == 0:
        return {"total_alpha": 0, "dominant_script": "none", "shares": {}, "is_mixed_script": False, "scripts": []}

    shares = {sc: round(cnt / float(total_alpha), 4) for sc, cnt in counts.most_common()}
    active = [sc for sc, sh in shares.items() if sh >= 0.08 and counts[sc] >= 3]
    if not active:
        active = [counts.most_common(1)[0][0]]
    return {
        "total_alpha": total_alpha,
        "dominant_script": counts.most_common(1)[0][0],
        "shares": shares,
        "counts": dict(counts),
        "scripts": active,
        "is_mixed_script": len(active) >= 2,
    }


def _extract_char_ngrams(text: str, ns: tuple[int, ...] = (2, 3, 4)) -> list[str]:
    clean = re.sub(r"[\d\W_]+", " ", (text or "").lower(), flags=re.UNICODE).strip()
    if not clean:
        return []
    padded = f" {clean} "
    out: list[str] = []
    L = len(padded)
    for n in ns:
        if L >= n:
            for i in range(L - n + 1):
                g = padded[i : i + n]
                if g.strip():
                    out.append(g)
    return out


class TextLanguageSorter:
    """Fast char 2-4-gram Naive Bayes + script/allography/code-switching detector (<5 MB, <1 ms/line)."""

    def __init__(self, *, max_vocab_per_lang: int = 3500, alpha: float = 0.5) -> None:
        self.max_vocab_per_lang = max_vocab_per_lang
        self.alpha = alpha
        self.languages: list[str] = []
        self.lang_scripts: dict[str, str] = {}
        # lang -> {ngram: log_prob}, plus default_logp per lang
        self.log_probs: dict[str, dict[str, float]] = {}
        self.default_logp: dict[str, float] = {}

    def fit(self, samples_by_lang: dict[str, list[str]], lang_scripts: dict[str, str] | None = None) -> dict[str, int]:
        self.languages = sorted(k for k, v in samples_by_lang.items() if v)
        self.lang_scripts = dict(lang_scripts or {})
        self.log_probs = {}
        self.default_logp = {}
        stats: dict[str, int] = {}

        # Normalize every language to the SAME fixed pseudo-count scale (`norm_mass=10000`) & shared OOV penalty
        # so small-corpus languages never get an unfair default_logp advantage over large-corpus languages!
        norm_mass = 10_000.0
        shared_vocab = float(self.max_vocab_per_lang * 2)
        shared_denom = norm_mass + self.alpha * shared_vocab
        shared_oov = round(math.log(self.alpha / shared_denom), 5)

        for lang in self.languages:
            cnt: Counter[str] = Counter()
            for txt in samples_by_lang[lang]:
                cnt.update(_extract_char_ngrams(txt))
            top = dict(cnt.most_common(self.max_vocab_per_lang))
            total = float(sum(top.values()))
            if total <= 0:
                continue
            scale = norm_mass / total
            self.log_probs[lang] = {
                g: round(math.log((c * scale + self.alpha) / shared_denom), 5) for g, c in top.items()
            }
            self.default_logp[lang] = shared_oov
            stats[lang] = int(total)
            if lang not in self.lang_scripts:
                joined = " ".join(samples_by_lang[lang][:50])
                self.lang_scripts[lang] = profile_unicode_scripts(joined)["dominant_script"]
        self.languages = sorted(self.log_probs.keys())
        return stats

    def _score_text_langs(self, text: str, allowed_langs: list[str] | None = None) -> dict[str, float]:
        grams = _extract_char_ngrams(text)
        cands = allowed_langs if allowed_langs else self.languages
        if not grams or not cands:
            return {}
        raw: dict[str, float] = {}
        for lang in cands:
            lp = self.log_probs.get(lang, {})
            dflt = self.default_logp.get(lang, -12.0)
            raw[lang] = sum(lp.get(g, dflt) for g in grams) / float(len(grams))
        mx = max(raw.values())
        exps = {k: math.exp(max(-30.0, (v - mx) * 5.5)) for k, v in raw.items()}
        Z = sum(exps.values()) + 1e-12
        return {k: round(v / Z, 4) for k, v in sorted(exps.items(), key=lambda kv: -kv[1])}

    def classify_text(self, text: str) -> dict[str, Any]:
        """Classify script mix, language(s), allographic transliteration, and inline code-switching."""
        sc_prof = profile_unicode_scripts(text)
        dom_script = sc_prof["dominant_script"]
        if sc_prof["total_alpha"] < 4:
            return {
                "valid": False,
                "script_profile": sc_prof,
                "dominant_language": "unknown",
                "language_probs": {},
                "is_mixed_script": False,
                "is_mixed_language": False,
                "is_transliterated": False,
                "transliteration_type": None,
                "code_switches": [],
            }

        # Filter candidate languages matching the present script(s)
        present_scripts = set(sc_prof["scripts"])
        script_matched_langs = [l for l in self.languages if self.lang_scripts.get(l) in present_scripts]
        if not script_matched_langs:
            script_matched_langs = list(self.languages)

        lang_probs = self._score_text_langs(text, allowed_langs=script_matched_langs)

        # Hebrew-script specialization: sharpen Hebrew vs Judaeo-Arabic using diagnostic particle overlap!
        is_transliterated = False
        translit_type: str | None = None
        if dom_script == "hebrew":
            toks = re.findall(r"[\u05D0-\u05EA]+", unicodedata.normalize("NFC", text))
            norm_toks = [t.translate(str.maketrans("ךםןףץ", "כמנפצ")) for t in toks]
            ja_hits = sum(1 for t in toks if t in _JA_STRONG_TOKENS) + sum(
                1 for t in norm_toks if t.startswith("אל") and len(t) >= 4
            )
            heb_hits = sum(1 for t in toks if t in _HEBREW_STRONG_TOKENS)
            if ja_hits >= 2 and ja_hits >= heb_hits:
                # Boost judaeo_arabic cleanly when explicit Arabic-in-Hebrew grammar appears
                if "judaeo_arabic" in lang_probs:
                    lang_probs["judaeo_arabic"] = round(min(0.99, lang_probs["judaeo_arabic"] * 1.4 + 0.25), 4)
                    # Renormalize
                    tot = sum(lang_probs.values()) + 1e-9
                    lang_probs = {k: round(v / tot, 4) for k, v in sorted(lang_probs.items(), key=lambda kv: -kv[1])}
                else:
                    lang_probs = {"judaeo_arabic": 0.85, "hebrew": 0.15}

        # Latin-script scholarly Arabic/Semitic/Sanskrit transliteration check
        if dom_script == "latin":
            translit_chars = sum(1 for ch in text if ch in _ARABIC_TRANSLIT_CHARS)
            if translit_chars >= 3 and (translit_chars / max(1, sc_prof["total_alpha"])) >= 0.04:
                is_transliterated = True
                translit_type = "latin_scientific_transliteration"

        dom_lang = next(iter(lang_probs.keys()), dom_script)
        if dom_lang == "judaeo_arabic":
            is_transliterated = True
            translit_type = "allographic_judaeo_arabic"

        # Inline code-switching detector via sliding token windows (works for both mixed-script and same-script!)
        tokens = [t for t in re.split(r"\s+", (text or "").strip()) if len(t) >= 2]
        code_switches: list[dict[str, Any]] = []
        win_langs: Counter[str] = Counter()
        if len(tokens) >= 6:
            win = 5
            step = 3
            for i in range(0, max(1, len(tokens) - win + 1), step):
                chunk = " ".join(tokens[i : i + win])
                c_sc = profile_unicode_scripts(chunk)["dominant_script"]
                c_cands = [l for l in self.languages if self.lang_scripts.get(l) == c_sc] or script_matched_langs
                c_probs = self._score_text_langs(chunk, allowed_langs=c_cands)
                if c_probs:
                    top_l, top_p = next(iter(c_probs.items()))
                    if top_p >= 0.68:
                        win_langs[top_l] += 1
                        if top_l != dom_lang:
                            code_switches.append(
                                {
                                    "token_span": [i, min(len(tokens), i + win)],
                                    "language": top_l,
                                    "script": c_sc,
                                    "prob": top_p,
                                    "snippet": chunk[:80],
                                }
                            )

        n_win = max(1, sum(win_langs.values()))
        significant_langs = [l for l, cnt in win_langs.most_common() if cnt / n_win >= 0.22]
        is_mixed_language = (
            sc_prof["is_mixed_script"]
            or len(significant_langs) >= 2
            or (len(lang_probs) >= 2 and list(lang_probs.values())[1] >= 0.30 and len(code_switches) >= 1)
        )

        return {
            "valid": True,
            "script_profile": sc_prof,
            "dominant_language": dom_lang,
            "language_probs": lang_probs,
            "is_mixed_script": bool(sc_prof["is_mixed_script"]),
            "is_mixed_language": bool(is_mixed_language),
            "is_transliterated": bool(is_transliterated),
            "transliteration_type": translit_type,
            "code_switches": code_switches[:6],
        }

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "max_vocab_per_lang": self.max_vocab_per_lang,
            "alpha": self.alpha,
            "languages": self.languages,
            "lang_scripts": self.lang_scripts,
            "log_probs": self.log_probs,
            "default_logp": self.default_logp,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "TextLanguageSorter":
        payload = json.loads(path.read_text(encoding="utf-8"))
        obj = cls(
            max_vocab_per_lang=int(payload.get("max_vocab_per_lang", 3500)),
            alpha=float(payload.get("alpha", 0.5)),
        )
        obj.languages = list(payload.get("languages") or [])
        obj.lang_scripts = dict(payload.get("lang_scripts") or {})
        obj.log_probs = dict(payload.get("log_probs") or {})
        obj.default_logp = dict(payload.get("default_logp") or {})
        return obj


# ---------------------------------------------------------------------------
# 5. Unified Training-Data Sorter & Zero-Leakage Scribe-Cluster Splitter
# ---------------------------------------------------------------------------


def sort_training_item(
    *,
    visual_router: PaleographicRouterModel | None = None,
    text_sorter: TextLanguageSorter | None = None,
    image_or_path: Path | str | np.ndarray | None = None,
    text: str | None = None,
    declared_route: str | None = None,
    min_visual_conf: float = 0.50,
) -> dict[str, Any]:
    """Classify an incoming manuscript page or line for both HTR routing and training-data curation.

    Detects:
      - Blank/low-ink scans (`quarantine_blank`)
      - Catalog vs. visual/text script mismatches (`quarantine_mismatch`)
      - Mixed-script pages/lines (`mixed_script`)
      - Mixed-language / code-switched lines (`mixed_language`)
      - Allographic / transliterated material (`transliterated_allographic`, e.g. Judaeo-Arabic)
      - Clean specialist bucket (`<route_name>`)
    """
    vis: dict[str, Any] | None = None
    txt: dict[str, Any] | None = None
    warnings: list[str] = []

    if visual_router is not None and image_or_path is not None:
        vis = visual_router.route_image(image_or_path)
    if text_sorter is not None and text and text.strip():
        txt = text_sorter.classify_text(text)

    if vis is not None and not vis.get("valid", False):
        return {
            "bucket": "quarantine_blank",
            "action": "QUARANTINE",
            "reason": "Blank or low-ink image detected before OCR/training.",
            "warnings": ["BLANK_OR_LOW_INK"],
            "visual": vis,
            "text": txt,
        }

    vis_route = vis.get("recommended_route") if vis else None
    vis_conf = float(vis.get("confidence", 0.0)) if vis else 0.0
    vis_scripts = list(vis.get("scripts_detected") or []) if vis else []
    vis_mixed = bool(vis.get("is_mixed_script", False)) if vis else False

    txt_mixed_script = bool(txt.get("is_mixed_script", False)) if txt else False
    txt_mixed_lang = bool(txt.get("is_mixed_language", False)) if txt else False
    txt_translit = bool(txt.get("is_transliterated", False)) if txt else False
    txt_dom_script = (txt.get("script_profile") or {}).get("dominant_script") if txt else None

    # Check declared vs visual/text consistency
    if declared_route and declared_route in ROUTER_ROUTES:
        dec_script = ROUTER_ROUTES[declared_route]["script"]
        if vis and vis_conf >= 0.65 and dec_script not in vis_scripts:
            warnings.append(f"DECLARED_VS_VISUAL_SCRIPT_MISMATCH(declared={dec_script}, visual={vis_scripts})")
        if txt and txt.get("valid") and txt_dom_script not in {"none", dec_script}:
            warnings.append(f"DECLARED_VS_TEXT_SCRIPT_MISMATCH(declared={dec_script}, text={txt_dom_script})")

    if vis and txt and txt.get("valid") and txt_dom_script not in {"none", "syriac", "devanagari", "coptic"}:
        if txt_dom_script not in vis_scripts and vis_conf >= 0.70:
            warnings.append(f"VISUAL_VS_TEXT_SCRIPT_DISAGREEMENT(visual={vis_scripts}, text={txt_dom_script})")

    if vis and vis.get("multi_hand_flag"):
        warnings.append("MULTI_HAND_OR_MARGINALIA_PAGE")
    if vis and vis.get("two_column_script_split"):
        warnings.append("TWO_COLUMN_BILINGUAL_DETECTED")

    # Bucket assignment hierarchy
    is_mixed_script = vis_mixed or txt_mixed_script
    if any("MISMATCH" in w or "DISAGREEMENT" in w for w in warnings):
        bucket = "quarantine_mismatch"
        action = "QUARANTINE_REVIEW"
    elif is_mixed_script:
        bucket = "mixed_script"
        action = "ROUTE_MULTILINGUAL"
    elif txt_mixed_lang and not (txt and txt.get("transliteration_type") == "allographic_judaeo_arabic"):
        bucket = "mixed_language"
        action = "BUCKET_MIXED_LANGUAGE"
    elif txt_translit and txt and txt.get("transliteration_type") == "latin_scientific_transliteration":
        bucket = "transliterated_latin"
        action = "BUCKET_TRANSLITERATED"
    else:
        bucket = vis_route or declared_route or "unassigned"
        action = "ACCEPT_SPECIALIST" if (vis is None or vis_conf >= min_visual_conf) else "LOW_CONF_REVIEW"

    route_cfg = ROUTER_ROUTES.get(vis_route or declared_route or "", {})
    return {
        "bucket": bucket,
        "action": action,
        "recommended_route": vis_route or declared_route,
        "kraken_preset": route_cfg.get("kraken_preset"),
        "vlm_rescue": route_cfg.get("vlm_rescue"),
        "confidence": round(vis_conf, 4),
        "is_mixed_script": is_mixed_script,
        "is_mixed_language": txt_mixed_lang,
        "is_transliterated": txt_translit,
        "transliteration_type": txt.get("transliteration_type") if txt else None,
        "dominant_language": txt.get("dominant_language") if txt else None,
        "predicted_region": vis.get("predicted_region") if vis else None,
        "predicted_century": vis.get("predicted_century") if vis else None,
        "nearest_hands": vis.get("nearest_hands") if vis else [],
        "warnings": warnings,
        "visual": vis,
        "text": txt,
    }


def cluster_hands_for_leakage_free_split(
    embeddings: np.ndarray,
    item_ids: list[str],
    *,
    sim_threshold: float = 0.88,
) -> list[list[str]]:
    """Group items with cosine similarity >= `sim_threshold` into connected hand clusters.

    Use this to split train/val/test by *entire scribe/hand cluster* so no scribe leaks across splits!
    """
    n = len(item_ids)
    if n == 0:
        return []
    E = np.asarray(embeddings, dtype=np.float32)
    norms = np.maximum(1e-6, np.linalg.norm(E, axis=1, keepdims=True))
    En = E / norms
    sim = En @ En.T

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if float(sim[i, j]) >= sim_threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[str]] = defaultdict(list)
    for i, iid in enumerate(item_ids):
        groups[find(i)].append(iid)
    return sorted(groups.values(), key=lambda g: -len(g))
