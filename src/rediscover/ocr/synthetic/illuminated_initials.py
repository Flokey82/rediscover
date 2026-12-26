"""Procedural Illuminated / Decorated / Kadelle Initial & Rare-Glyph Manuscript Synthesizer (Apache-2.0).

Clean-room procedural generator (zero bundled third-party scans or restricted assets) designed to close
Rediscover's empirical HTR & BLLA blind spots (`docs/FINETUNING_RECIPE.md` Invariant #7):
  1. `kadelle_kanzlei`: 16c-17c German/Austrian Kanzleischrift sweeping looped Kadelle display initials
     (Wellcome MS.88 Artzeney Puch / ÖNB Fuggerzeitungen failure mode).
  2. `rubric_lombardic`: 13c-15c Medieval Latin/German vermilion & ultramarine Lombardic drop-cap initials
     with contrasting penwork filigree flourishes (Wellcome MS 550 / Heidelberg cpg260).
  3. `insular_zoomorphic`: 8c-10c Anglo-Saxon Insular / Carolingian polychrome initials with red-dot
     contour beading (Basel UB F III 15a Isidore failure mode).
  4. `coptic_polychrome_ekthetic`: Bohairic & Sahidic Coptic margin-hanging (ekthetic) polychrome initials
     with Coptic knot/cross marginal flourish and Bohairic `ϧ` / `ⳉ` + 24-capital support.

Outputs exact SegmOnto-compatible `DropCapitalZone` + `MainZone` polygons and anchored full-line ground truth
(`has_illuminated_initial=True`) for both `blla_wave8_commercial` (`GPU-6`) and separate `*_synth_v1` HTR tracks.
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Sequence
from xml.sax.saxutils import escape

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

INITIAL_STYLES: tuple[str, ...] = (
    "kadelle_kanzlei",
    "rubric_lombardic",
    "insular_zoomorphic",
    "coptic_polychrome_ekthetic",
)

_GLYPHFLOW_DIR = Path("data/synth_glyphflow_fonts")
_WIN_FONTS_DIR = Path("C:/Windows/Fonts")
_DEFAULT_SUBSTRATE_LIB = Path("data/synth_substrate_library")

_STYLE_PREFERRED_MATERIALS: dict[str, tuple[str, ...]] = {
    "kadelle_kanzlei": ("water_stained_rag", "folded_genizah_rag", "foxed_parchment", "smooth_vellum"),
    "rubric_lombardic": ("foxed_parchment", "smooth_vellum", "folded_genizah_rag"),
    "insular_zoomorphic": ("foxed_parchment", "dark_aged_parchment", "smooth_vellum"),
    "coptic_polychrome_ekthetic": ("foxed_parchment", "papyrus_fibrous", "folded_genizah_rag"),
}


def _font_covers_text(font: ImageFont.FreeTypeFont, text: str) -> bool:
    """Fast pure-PIL check that none of the unique non-space characters render as empty or tofu (U+FFFF)."""
    chars = {ch for ch in text if not ch.isspace()}
    if not chars:
        return True

    def _glyph_arr(ch: str) -> np.ndarray:
        im = Image.new("L", (40, 40), 0)
        ImageDraw.Draw(im).text((4, 4), ch, font=font, fill=255)
        return np.array(im, dtype=np.uint8)

    tofu = _glyph_arr("\uFFFF")
    for ch in chars:
        arr = _glyph_arr(ch)
        if arr.max() == 0 or np.array_equal(arr, tofu):
            return False
    return True


def _find_font(
    candidates: Sequence[str],
    size: int,
    *,
    required_chars: str = "",
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    first_valid: ImageFont.FreeTypeFont | None = None
    all_candidates = list(candidates) + ["Cardo-Regular.ttf", "seguihis.ttf", "seguisym.ttf", "DejaVuSerif.ttf", "arial.ttf", "georgia.ttf", "pala.ttf"]
    seen: set[str] = set()
    for name in all_candidates:
        if name in seen:
            continue
        seen.add(name)
        for base in (_GLYPHFLOW_DIR, _WIN_FONTS_DIR):
            fp = base / name
            if fp.exists():
                try:
                    fnt = ImageFont.truetype(str(fp), size=size)
                except Exception:
                    continue
                if first_valid is None:
                    first_valid = fnt
                if not required_chars or _font_covers_text(fnt, required_chars):
                    return fnt
    return first_valid if first_valid is not None else ImageFont.load_default()


def _select_fonts_for_style(
    style: str,
    body_px: int,
    cap_px: int,
    *,
    init_char: str = "",
    body_text: str = "",
) -> tuple[Any, Any]:
    if style == "kadelle_kanzlei":
        cap_f = _find_font(["UnifrakturMaguntia-Regular.ttf", "UnifrakturCook-Bold.ttf", "GreatVibes-Regular.ttf", "palabi.ttf", "georgiai.ttf"], cap_px, required_chars=init_char)
        body_f = _find_font(["Fondamento-Italic.ttf", "Cardo-Regular.ttf", "EBGaramond-Regular.ttf", "pala.ttf", "cambriab.ttf"], body_px, required_chars=body_text)
        return cap_f, body_f
    if style == "rubric_lombardic":
        cap_f = _find_font(["Almendra-Bold.ttf", "MedievalSharp-Regular.ttf", "PirataOne-Regular.ttf", "georgiab.ttf"], cap_px, required_chars=init_char)
        body_f = _find_font(["GrenzeGotisch-Regular.ttf", "IMFellEnglish-Regular.ttf", "Cardo-Regular.ttf", "pala.ttf"], body_px, required_chars=body_text)
        return cap_f, body_f
    if style == "insular_zoomorphic":
        cap_f = _find_font(["UncialAntiqua-Regular.ttf", "MedievalSharp-Regular.ttf", "Almendra-Bold.ttf", "georgiab.ttf"], cap_px, required_chars=init_char)
        body_f = _find_font(["UncialAntiqua-Regular.ttf", "Cardo-Regular.ttf", "Fondamento-Regular.ttf", "pala.ttf"], body_px, required_chars=body_text)
        return cap_f, body_f
    if style == "coptic_polychrome_ekthetic":
        cap_f = _find_font(["NotoSansCoptic-Regular.ttf", "Antinoou.ttf", "seguihis.ttf", "seguisym.ttf"], cap_px, required_chars=init_char)
        body_f = _find_font(["NotoSansCoptic-Regular.ttf", "Antinoou.ttf", "seguihis.ttf", "seguisym.ttf"], body_px, required_chars=body_text)
        return cap_f, body_f
    return (
        _find_font(["Cardo-Bold.ttf", "georgiab.ttf"], cap_px, required_chars=init_char),
        _find_font(["Cardo-Regular.ttf", "pala.ttf"], body_px, required_chars=body_text),
    )


def _make_aged_parchment(h: int, w: int, rng: np.random.Generator, warm_tint: tuple[int, int, int] = (202, 224, 236)) -> np.ndarray:
    """Create procedural warm parchment/rag-paper substrate with soft mottling and horizontal laid-paper grain."""
    base = np.full((h, w, 3), warm_tint, dtype=np.float32)
    # Low-frequency parchment mottling
    sh, sw = max(8, h // 48), max(8, w // 48)
    mottle = rng.normal(0.0, 9.5, (sh, sw, 1)).astype(np.float32)
    mottle = cv2.resize(mottle, (w, h), interpolation=cv2.INTER_CUBIC)[:, :, None]
    # Subtle fine fiber noise
    fine = rng.normal(0.0, 2.6, (h, w, 1)).astype(np.float32)
    # Faint laid-paper horizontal rib lines
    yy = np.linspace(0, h / 4.5, h, dtype=np.float32)[:, None, None]
    laid = 1.8 * np.sin(2.0 * math.pi * yy)
    # Soft edge vignetting
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    vig = -11.0 * np.clip((xs**2 + ys**2) - 0.55, 0.0, 1.5)[:, :, None]
    out = np.clip(base + mottle + fine + laid + vig, 120, 248).astype(np.uint8)
    return out


def make_substrate_canvas(
    h: int,
    w: int,
    *,
    style: str = "kadelle_kanzlei",
    seed: int = 42,
    use_real_swatches: bool = True,
    substrate_library_dir: Path | None = _DEFAULT_SUBSTRATE_LIB,
    warm_tint: tuple[int, int, int] = (202, 224, 236),
) -> tuple[np.ndarray, str]:
    """Create a manuscript substrate using real CC-BY-4.0 Hann-quilted swatches when available.

    Returns `(canvas_bgr, substrate_source)` where `substrate_source` is either
    `"real_ccby_swatch:<material>"` or `"procedural_parchment"`.
    """
    np_rng = np.random.default_rng(seed)
    if use_real_swatches and substrate_library_dir is not None and Path(substrate_library_dir).exists():
        try:
            from rediscover.ocr.synth_lab.multi_orient_composer import (
                _load_substrate_library_cached,
                _quilt_real_swatch,
                _select_tone_matched_peer_swatches,
                _should_preserve_grain_axis,
            )

            lib = _load_substrate_library_cached(Path(substrate_library_dir))
            swatches = list((lib or {}).get("swatches") or [])
            legible = [
                s for s in swatches
                if bool(s.get("source_commercial_safe", True))
                and str(s.get("material") or "") != "bw_microfilm_scan"
                and isinstance(s.get("lab_median"), (list, tuple))
                and len(s["lab_median"]) >= 1
                and float(s["lab_median"][0]) >= 58.0
            ]
            pref_mats = _STYLE_PREFERRED_MATERIALS.get(style, ())
            preferred = [s for s in legible if str(s.get("material") or "") in pref_mats] if pref_mats else legible
            pool = preferred or legible
            if pool and lib is not None:
                py_rng = random.Random(int(seed))
                lib_dir: Path = lib["lib_dir"]
                chosen = py_rng.choice(pool)
                sw_p = lib_dir / chosen["rel_path"] if chosen.get("rel_path") else Path(chosen["swatch_path"])
                sw_bgr = cv2.imread(str(sw_p)) if sw_p.exists() else None
                if sw_bgr is not None and sw_bgr.size > 0 and float(sw_bgr.mean()) >= 125.0:
                    same_mat = [s for s in legible if s.get("material") == chosen.get("material")]
                    peers = _select_tone_matched_peer_swatches(chosen, same_mat or legible, py_rng, max_peers=4)
                    extra_bgrs = []
                    for peer in peers:
                        pp = lib_dir / peer["rel_path"] if peer.get("rel_path") else Path(peer["swatch_path"])
                        pb = cv2.imread(str(pp)) if pp.exists() else None
                        if pb is not None and pb.size > 0 and float(pb.mean()) >= 120.0:
                            extra_bgrs.append(pb)
                    preserve = _should_preserve_grain_axis(
                        material=str(chosen.get("material") or ""),
                        anisotropy=chosen.get("anisotropy"),
                    )
                    quilted = _quilt_real_swatch(
                        sw_bgr, w, h, py_rng, np_rng, extra_swatches=extra_bgrs, preserve_axis=preserve
                    )
                    return np.clip(quilted, 0, 255).astype(np.uint8), f"real_ccby_swatch:{chosen.get('material', 'parchment')}"
        except Exception:
            pass
    return _make_aged_parchment(h, w, np_rng, warm_tint=warm_tint), "procedural_parchment"


def _organic_ink_blend(
    canvas: np.ndarray,
    ink_mask_u8: np.ndarray,
    ink_bgr: tuple[int, int, int],
    rng: np.random.Generator,
    *,
    wobble_px: float = 0.85,
    ink_density: float = 0.90,
) -> np.ndarray:
    """Blend a crisp rasterized glyph mask onto parchment with subtle quill wobble & Beer-Lambert pooling."""
    h, w = ink_mask_u8.shape[:2]
    if wobble_px > 0.05:
        gh, gw = max(4, h // 32), max(4, w // 32)
        dx = cv2.resize(rng.normal(0.0, wobble_px, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        dy = cv2.resize(rng.normal(0.0, wobble_px, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ink_mask_u8 = cv2.remap(
            ink_mask_u8,
            np.clip(xx + dx, 0, w - 1),
            np.clip(yy + dy, 0, h - 1),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    # Slight nib-pooling variation (darker stroke edges, slight fiber translucency)
    alpha = (ink_mask_u8.astype(np.float32) / 255.0) * float(ink_density)
    mod = cv2.resize(rng.uniform(0.84, 1.06, (max(4, h // 18), max(4, w // 18))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    alpha = np.clip(alpha * mod, 0.0, 0.96)[:, :, None]

    ink_col = np.array(ink_bgr, dtype=np.float32)[None, None, :]
    blended = canvas.astype(np.float32) * (1.0 - alpha) + ink_col * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def _draw_kadelle_flourishes(mask: np.ndarray, cx: int, cy: int, rad_x: int, rad_y: int, rng: np.random.Generator) -> None:
    """Draw sweeping 16c-17c Kanzleischrift Kadelle calligraphic ribbon loops arching above & left of the initial."""
    # 3-4 overlapping graceful elliptical loops with tapered thickness
    for k in range(3):
        ox = cx - int(rad_x * (0.35 + 0.25 * k)) + int(rng.integers(-8, 9))
        oy = cy - int(rad_y * (0.55 + 0.12 * k)) + int(rng.integers(-6, 7))
        ax = max(14, int(rad_x * (0.75 + 0.22 * k)))
        ay = max(10, int(rad_y * (0.42 + 0.10 * k)))
        ang = float(rng.uniform(-22.0, 14.0))
        cv2.ellipse(mask, (ox, oy), (ax, ay), ang, 15, 330, 210, thickness=2, lineType=cv2.LINE_AA)
        # Parallel double-nib ribbon offset
        cv2.ellipse(mask, (ox + 4, oy - 3), (ax + 5, ay + 2), ang, 40, 290, 155, thickness=1, lineType=cv2.LINE_AA)
    # Sweeping left-margin descender tail
    pts = np.array([
        [cx - int(rad_x * 0.45), cy + int(rad_y * 0.15)],
        [cx - int(rad_x * 1.15), cy + int(rad_y * 0.55)],
        [cx - int(rad_x * 0.85), cy + int(rad_y * 0.95)],
        [cx - int(rad_x * 0.20), cy + int(rad_y * 0.72)],
    ], dtype=np.int32)
    cv2.polylines(mask, [pts], False, 200, thickness=2, lineType=cv2.LINE_AA)


def _draw_lombardic_filigree(mask: np.ndarray, x0: int, y0: int, x1: int, y1: int, rng: np.random.Generator) -> None:
    """Draw delicate Gothic penwork box & spiral filigree tendrils around a Lombardic drop-cap."""
    pad = 8
    cv2.rectangle(mask, (max(2, x0 - pad), max(2, y0 - pad)), (x1 + pad, y1 + pad), 175, thickness=1, lineType=cv2.LINE_AA)
    cv2.rectangle(mask, (max(2, x0 - pad - 4), max(2, y0 - pad - 4)), (x1 + pad + 4, y1 + pad + 4), 130, thickness=1, lineType=cv2.LINE_AA)
    # Spiral marginal curls on left & top
    for i in range(4):
        sy = y0 + int((y1 - y0) * (i / 3.0))
        cv2.ellipse(mask, (max(6, x0 - pad - 10), sy), (9, 6), float(rng.uniform(-20, 20)), 0, 310, 185, 1, cv2.LINE_AA)
    # Descending left-margin hairline tendril
    cv2.line(mask, (max(4, x0 - pad - 4), y1 + pad), (max(4, x0 - pad - 6), min(mask.shape[0] - 8, y1 + pad + 48)), 160, 1, cv2.LINE_AA)


def _draw_insular_red_dots(mask: np.ndarray, glyph_mask: np.ndarray, spacing: int = 9) -> None:
    """Place classic 8th-century Anglo-Saxon Insular red-dot beading around the contour of a zoomorphic initial."""
    dil = cv2.dilate(glyph_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    ring = cv2.subtract(dil, cv2.dilate(glyph_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))))
    contours, _ = cv2.findContours(ring, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for cnt in contours:
        for idx in range(0, len(cnt), max(4, spacing)):
            px, py = int(cnt[idx, 0, 0]), int(cnt[idx, 0, 1])
            cv2.circle(mask, (px, py), 2, 235, -1, lineType=cv2.LINE_AA)


def _draw_coptic_ekthetic_ornament(vermilion_mask: np.ndarray, ochre_mask: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> None:
    """Draw traditional Coptic marginal rope/cross accent beside an enlarged ekthetic Bohairic/Sahidic initial."""
    cx = max(10, x0 - 12)
    cy = (y0 + y1) // 2
    # Small Coptic cross / rosette accent above left margin
    cv2.line(vermilion_mask, (cx - 7, y0 + 6), (cx + 7, y0 + 6), 215, 2, cv2.LINE_AA)
    cv2.line(vermilion_mask, (cx, y0 - 1), (cx, y0 + 13), 215, 2, cv2.LINE_AA)
    cv2.circle(ochre_mask, (cx, y0 + 6), 3, 220, -1, cv2.LINE_AA)
    # Decorative bracket scroll below initial
    cv2.ellipse(vermilion_mask, (cx + 4, cy + 16), (7, 14), 0, 110, 270, 200, 2, cv2.LINE_AA)
    cv2.circle(ochre_mask, (x0 + (x1 - x0) // 2, y0 + (y1 - y0) // 2), max(4, (x1 - x0) // 7), 165, -1, cv2.LINE_AA)


def build_illuminated_pagexml(
    image_filename: str,
    width: int,
    height: int,
    lines: Sequence[dict[str, Any]],
    drop_capital: dict[str, Any] | None = None,
) -> str:
    """Serialize SegmOnto-compliant PAGE-XML 2019 containing `DropCapitalZone` and `MainZone`."""
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">',
        '  <Metadata><Creator>Rediscover IlluminatedInitialSynth (Apache-2.0)</Creator></Metadata>',
        f'  <Page imageFilename="{escape(image_filename)}" imageWidth="{int(width)}" imageHeight="{int(height)}">',
    ]
    if drop_capital is not None:
        pts = " ".join(f"{int(x)},{int(y)}" for x, y in drop_capital["polygon"])
        bx0, by0, bx1, by1 = drop_capital["bbox"]
        bl = f"{int(bx0)},{int(by1 - 4)} {int(bx1)},{int(by1 - 4)}"
        ch = escape(str(drop_capital["char"]))
        parts.extend([
            '    <TextRegion id="r_dropcap" custom="structure {type:DropCapitalZone;}">',
            f'      <Coords points="{pts}"/>',
            '      <TextLine id="l_dropcap" custom="structure {type:DropCapitalLine;}">',
            f'        <Coords points="{pts}"/>',
            f'        <Baseline points="{bl}"/>',
            f'        <TextEquiv><Unicode>{ch}</Unicode></TextEquiv>',
            '      </TextLine>',
            '    </TextRegion>',
        ])

    if lines:
        xs = [p[0] for ln in lines for p in ln["polygon"]]
        ys = [p[1] for ln in lines for p in ln["polygon"]]
        reg_pts = f"{min(xs)},{min(ys)} {max(xs)},{min(ys)} {max(xs)},{max(ys)} {min(xs)},{max(ys)}"
        parts.extend([
            '    <TextRegion id="r_main" custom="structure {type:MainZone;}">',
            f'      <Coords points="{reg_pts}"/>',
        ])
        for idx, ln in enumerate(lines):
            lpts = " ".join(f"{int(x)},{int(y)}" for x, y in ln["polygon"])
            lbl = " ".join(f"{int(x)},{int(y)}" for x, y in ln["baseline"])
            tag = "DropCapitalLine" if ln.get("has_illuminated_initial") else "DefaultLine"
            parts.extend([
                f'      <TextLine id="l_{idx:03d}" custom="structure {{type:{tag};}}">',
                f'        <Coords points="{lpts}"/>',
                f'        <Baseline points="{lbl}"/>',
                f'        <TextEquiv><Unicode>{escape(str(ln["text"]))}</Unicode></TextEquiv>',
                '      </TextLine>',
            ])
        parts.append("    </TextRegion>")

    parts.extend(["  </Page>", "</PcGts>"])
    return "\n".join(parts) + "\n"


def synthesize_illuminated_block(
    lines_text: Sequence[str],
    *,
    style: str = "kadelle_kanzlei",
    width: int = 960,
    height: int = 440,
    body_px: int = 34,
    cap_px: int = 92,
    seed: int = 42,
    image_filename: str = "illuminated_sample.jpg",
    use_real_swatches: bool = True,
    substrate_bg: np.ndarray | None = None,
    substrate_library_dir: Path | None = _DEFAULT_SUBSTRATE_LIB,
) -> dict[str, Any]:
    """Synthesize a commercial-safe manuscript block featuring an illuminated/decorated/Kadelle initial
    on line 0 plus exact SegmOnto PAGE-XML and anchored full-line ground truth.
    Uses real `CC-BY-4.0` Hann-quilted parchment/paper swatches when available (falling back cleanly
    to procedural parchment when `use_real_swatches=False` or no swatch library is present).
    """
    if style not in INITIAL_STYLES:
        raise ValueError(f"Unknown initial style {style!r}; expected one of {INITIAL_STYLES}")
    clean_lines = [str(s).strip() for s in lines_text if str(s).strip()]
    if not clean_lines:
        raise ValueError("lines_text must contain at least one non-empty line")

    rng = np.random.default_rng(seed)
    tints = {
        "kadelle_kanzlei": (205, 224, 236),
        "rubric_lombardic": (198, 220, 234),
        "insular_zoomorphic": (184, 208, 224),
        "coptic_polychrome_ekthetic": (180, 206, 225),
    }
    if substrate_bg is not None:
        if substrate_bg.shape[0] != height or substrate_bg.shape[1] != width:
            canvas = cv2.resize(substrate_bg, (width, height), interpolation=cv2.INTER_AREA).copy()
        else:
            canvas = substrate_bg.copy()
        substrate_source = "provided_substrate_bg"
    else:
        canvas, substrate_source = make_substrate_canvas(
            height,
            width,
            style=style,
            seed=seed,
            use_real_swatches=use_real_swatches,
            substrate_library_dir=substrate_library_dir,
            warm_tint=tints[style],
        )

    first_line = clean_lines[0]
    init_char = first_line[0]
    first_rest = first_line[1:]
    body_concat = first_rest + "".join(clean_lines[1:])

    # Determine geometry: Coptic ekthetic hangs into left margin; Lombardic/Insular indents top 2 lines; Kadelle arches above-left
    margin_left = 128 if style in ("kadelle_kanzlei", "coptic_polychrome_ekthetic") else 78
    top_y = 104 if style == "kadelle_kanzlei" else 62

    cap_font, body_font = _select_fonts_for_style(
        style,
        body_px=body_px,
        cap_px=cap_px,
        init_char=init_char,
        body_text=body_concat,
    )

    # Render initial glyph into isolated mask
    cap_layer = Image.new("L", (width, height), 0)
    cap_draw = ImageDraw.Draw(cap_layer)
    cb = cap_draw.textbbox((0, 0), init_char, font=cap_font)
    cw, ch = max(24, cb[2] - cb[0]), max(32, cb[3] - cb[1])

    if style == "coptic_polychrome_ekthetic":
        cap_x = max(24, margin_left - cw - 12)
        cap_y = top_y - int(ch * 0.18)
    elif style == "kadelle_kanzlei":
        cap_x = max(36, margin_left - int(cw * 0.45))
        cap_y = max(30, top_y - int(ch * 0.42))
    else:
        cap_x = margin_left
        cap_y = top_y - 6

    cap_draw.text((cap_x - cb[0], cap_y - cb[1]), init_char, font=cap_font, fill=255)
    cap_mask = np.array(cap_layer, dtype=np.uint8)
    cx0, cy0, cx1, cy1 = cap_x, cap_y, min(width - 4, cap_x + cw), min(height - 4, cap_y + ch)

    # Auto-fit body font size so no line overflows the right margin
    effective_body_px = int(body_px)
    probe_draw = ImageDraw.Draw(Image.new("L", (16, 16), 0))
    while effective_body_px > 18:
        max_right = 0
        for idx, full_txt in enumerate(clean_lines):
            draw_txt = first_rest if idx == 0 else full_txt
            if idx == 0:
                lx = (cx1 + 10) if style != "coptic_polychrome_ekthetic" else margin_left
            elif idx == 1 and style in ("rubric_lombardic", "insular_zoomorphic"):
                lx = cx1 + 14
            else:
                lx = margin_left
            bb = probe_draw.textbbox((lx, 0), draw_txt, font=body_font)
            max_right = max(max_right, bb[2])
        if max_right <= width - 24:
            break
        effective_body_px -= 2
        _, body_font = _select_fonts_for_style(
            style,
            body_px=effective_body_px,
            cap_px=cap_px,
            init_char=init_char,
            body_text=body_concat,
        )
    line_step = max(int(effective_body_px * 1.62), 44)

    # Secondary decoration masks (vermilion, ultramarine, ochre/gold, iron-gall flourishes)
    flourish_mask = np.zeros((height, width), dtype=np.uint8)
    accent_mask = np.zeros((height, width), dtype=np.uint8)

    if style == "kadelle_kanzlei":
        _draw_kadelle_flourishes(flourish_mask, (cx0 + cx1) // 2, (cy0 + cy1) // 2, max(28, cw // 2), max(28, ch // 2), rng)
        combined_cap = np.maximum(cap_mask, flourish_mask)
        canvas = _organic_ink_blend(canvas, combined_cap, (34, 46, 66), rng, wobble_px=0.9, ink_density=0.90)
    elif style == "rubric_lombardic":
        use_blue = bool(rng.random() < 0.35)
        main_col = (142, 66, 30) if use_blue else (34, 42, 168)
        fil_col = (34, 42, 168) if use_blue else (142, 66, 30)
        _draw_lombardic_filigree(flourish_mask, cx0, cy0, cx1, cy1, rng)
        canvas = _organic_ink_blend(canvas, flourish_mask, fil_col, rng, wobble_px=0.5, ink_density=0.72)
        canvas = _organic_ink_blend(canvas, cap_mask, main_col, rng, wobble_px=0.65, ink_density=0.92)
    elif style == "insular_zoomorphic":
        _draw_insular_red_dots(accent_mask, cap_mask, spacing=9)
        # Warm ochre inner highlight + deep iron-gall contour + vermilion beading
        inner = cv2.erode(cap_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        canvas = _organic_ink_blend(canvas, cap_mask, (32, 38, 48), rng, wobble_px=0.8, ink_density=0.92)
        canvas = _organic_ink_blend(canvas, inner, (56, 132, 186), rng, wobble_px=0.5, ink_density=0.55)
        canvas = _organic_ink_blend(canvas, accent_mask, (34, 40, 172), rng, wobble_px=0.4, ink_density=0.88)
    elif style == "coptic_polychrome_ekthetic":
        _draw_coptic_ekthetic_ornament(flourish_mask, accent_mask, cx0, cy0, cx1, cy1)
        canvas = _organic_ink_blend(canvas, accent_mask, (52, 146, 198), rng, wobble_px=0.5, ink_density=0.62)
        canvas = _organic_ink_blend(canvas, np.maximum(cap_mask, flourish_mask), (34, 44, 174), rng, wobble_px=0.7, ink_density=0.90)

    # Render body lines + build exact anchored baselines & polygons
    body_layer = Image.new("L", (width, height), 0)
    body_draw = ImageDraw.Draw(body_layer)
    body_records: list[dict[str, Any]] = []

    for idx, full_txt in enumerate(clean_lines):
        ly = top_y + idx * line_step
        if ly + body_px >= height - 12:
            break
        draw_txt = first_rest if idx == 0 else full_txt
        if idx == 0:
            lx = (cx1 + 10) if style != "coptic_polychrome_ekthetic" else margin_left
        elif idx == 1 and style in ("rubric_lombardic", "insular_zoomorphic") and ly < cy1 + 4:
            lx = cx1 + 14
        else:
            lx = margin_left

        bb = body_draw.textbbox((lx, ly), draw_txt, font=body_font)
        body_draw.text((lx, ly), draw_txt, font=body_font, fill=255)

        # For line 0, anchor the polygon & baseline across BOTH the illuminated initial AND the body text!
        if idx == 0:
            px0 = max(2, min(cx0, bb[0]) - 4)
            py0 = max(2, min(cy0, bb[1]) - 4)
            px1 = min(width - 2, max(cx1, bb[2]) + 6)
            py1 = min(height - 2, max(bb[3], ly + effective_body_px) + 4)
            bl_y = min(height - 4, max(bb[3] - 3, ly + int(effective_body_px * 0.85)))
        else:
            px0 = max(2, bb[0] - 4)
            py0 = max(2, bb[1] - 3)
            px1 = min(width - 2, bb[2] + 6)
            py1 = min(height - 2, bb[3] + 4)
            bl_y = min(height - 4, bb[3] - 3)

        body_records.append({
            "text": full_txt,
            "has_illuminated_initial": idx == 0,
            "zone_type": "MainZone",
            "baseline": [[int(px0), int(bl_y)], [int(px1), int(bl_y)]],
            "polygon": [[int(px0), int(py0)], [int(px1), int(py0)], [int(px1), int(py1)], [int(px0), int(py1)]],
        })

    body_ink_bgr = (38, 48, 62) if style != "coptic_polychrome_ekthetic" else (30, 36, 46)
    canvas = _organic_ink_blend(canvas, np.array(body_layer, dtype=np.uint8), body_ink_bgr, rng, wobble_px=0.75, ink_density=0.88)

    dc_poly = [[int(cx0), int(cy0)], [int(cx1), int(cy0)], [int(cx1), int(cy1)], [int(cx0), int(cy1)]]
    drop_cap = {"char": init_char, "style": style, "bbox": [int(cx0), int(cy0), int(cx1), int(cy1)], "polygon": dc_poly}
    xml_text = build_illuminated_pagexml(image_filename, width, height, body_records, drop_capital=drop_cap)

    return {
        "image": canvas,
        "style": style,
        "drop_capital": drop_cap,
        "lines": body_records,
        "xml_text": xml_text,
        "substrate_source": substrate_source,
        "license": "CC-BY-4.0 (real swatch substrate)" if substrate_source.startswith("real_ccby") else "Apache-2.0 (clean-room procedural synthesis)",
    }


def synthesize_rare_glyph_line(
    text: str,
    *,
    script: str = "german",
    height: int = 72,
    width: int = 920,
    font_px: int = 34,
    seed: int = 7,
    use_real_swatches: bool = True,
    substrate_library_dir: Path | None = _DEFAULT_SUBSTRATE_LIB,
) -> dict[str, Any]:
    """Synthesize a commercial-safe aged archival line image targeting specific `gap_manifest` rare glyphs
    (e.g., German `Ö Ä Ü Q X Y ¶ ¼ ½ ¾ § † ß ſ`, Bohairic Coptic `ϧ ⳉ Ⲁ..Ⲱ`, Greek polytonic capitals).
    """
    rng = np.random.default_rng(seed)
    style_hint = "coptic_polychrome_ekthetic" if script == "coptic" else ("rubric_lombardic" if script == "greek" else "kadelle_kanzlei")
    canvas, substrate_source = make_substrate_canvas(
        height,
        width,
        style=style_hint,
        seed=seed,
        use_real_swatches=use_real_swatches,
        substrate_library_dir=substrate_library_dir,
        warm_tint=(200, 222, 236),
    )
    if script == "coptic":
        candidates = ["NotoSansCoptic-Regular.ttf", "Antinoou.ttf", "seguihis.ttf", "seguisym.ttf"]
    elif script == "greek":
        candidates = ["Cardo-Regular.ttf", "EBGaramond-Regular.ttf", "NotoSerif-Regular.ttf", "pala.ttf"]
    else:
        candidates = ["Cardo-Regular.ttf", "EBGaramond-Regular.ttf", "pala.ttf", "cambriab.ttf", "arial.ttf"]

    eff_px = int(font_px)
    font = _find_font(candidates, eff_px, required_chars=text)
    probe = ImageDraw.Draw(Image.new("L", (16, 16), 0))
    while eff_px > 18:
        bb = probe.textbbox((24, 14), text, font=font)
        if bb[2] <= width - 24:
            break
        eff_px -= 2
        font = _find_font(candidates, eff_px, required_chars=text)

    mask_im = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask_im)
    bb0 = draw.textbbox((0, 0), text, font=font)
    th = max(12, bb0[3] - bb0[1])
    ty = max(6, (height - th) // 2 - bb0[1])
    bb = draw.textbbox((24, ty), text, font=font)
    draw.text((24, ty), text, font=font, fill=255)
    img = _organic_ink_blend(canvas, np.array(mask_im, dtype=np.uint8), (34, 44, 58), rng, wobble_px=0.65, ink_density=0.90)
    return {
        "image": img,
        "text": text,
        "script": script,
        "bbox": [int(max(0, bb[0])), int(max(0, bb[1])), int(min(width, bb[2])), int(min(height, bb[3]))],
        "substrate_source": substrate_source,
        "license": "CC-BY-4.0 (real swatch substrate)" if substrate_source.startswith("real_ccby") else "Apache-2.0 (clean-room procedural synthesis)",
    }
