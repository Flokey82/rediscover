"""Multi-Style Real Historical Manuscript Vectorization Benchmark & Visual QC.

Strictly READ-ONLY on `data/corpora_htr/` (skips any `test`/`heldout` folders and writes
outputs strictly to gitignored `data/eval/stroke_real_manuscript_qc/` so third-party / NC
manuscript crops are never leaked into git-tracked showcase directories).

Tests `vectorize_real_line_crop()` + script-authentic Virtual Quill re-stroking with
directional curvature sculpting across 16+ real historical manuscript styles:
  - German 19c Kurrent, German 16c Kanzlei, French 17c Chancery
  - Medieval Latin Gothic Textualis, Latin Cursiva, Latin Carolingian
  - Arabic Medieval (AGAPET), Arabic Historical (HAAM), Urdu/Persian Nastaliq, Persian HPMD
  - Hebrew Historical (HEOCR CC0), Hebrew Medieval Bible (BiblIA)
  - Syriac 12c (St. Mark's / ONB), Byzantine Greek (Patrologia Graeca), Ancient Greek Papyrus (Zenon)
  - Sanskrit Devanagari, Ethiopic / Ge'ez, Coptic Uncial (BL Or. 6801)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rediscover.ocr.synthetic.illuminated_initials import _GLYPHFLOW_DIR
from rediscover.ocr.synthetic.stroke_engine import (
    SCRIPT_VIRTUAL_SCRIBES,
    GlyphStrokes,
    ScribeIdentity,
    apply_curvature_sculpting,
    render_glyph_strokes,
    vectorize_real_line_crop,
)
from rediscover.ocr.synthetic.xml_warp import load_xml_annotation

CORPORA_ROOT = ROOT / "data/corpora_htr"
OUT_DIR = ROOT / "data/eval/stroke_real_manuscript_qc"
CARDO_FONT = ROOT / _GLYPHFLOW_DIR / "Cardo-Regular.ttf"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}

STROKE_PALETTE_BGR = [
    (36, 48, 198),
    (184, 72, 24),
    (28, 146, 56),
    (158, 38, 162),
    (22, 134, 188),
    (172, 114, 24),
    (92, 48, 192),
    (42, 128, 128),
]


def _imread_unicode(path: Path) -> np.ndarray | None:
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _is_non_eval_path(p: Path) -> bool:
    s = str(p).lower()
    return not any(tok in s for tok in ("heldout", "test-icfhr", "\\test\\", "/test/", "_test_", "eval_"))


def _crop_polygon_line(page_bgr: np.ndarray, poly: np.ndarray, pad: int = 4) -> np.ndarray | None:
    if poly is None or len(poly) < 3:
        return None
    h, w = page_bgr.shape[:2]
    xs = np.clip(poly[:, 0], 0, w - 1)
    ys = np.clip(poly[:, 1], 0, h - 1)
    x0 = max(0, int(np.floor(xs.min())) - pad)
    y0 = max(0, int(np.floor(ys.min())) - pad)
    x1 = min(w, int(np.ceil(xs.max())) + pad)
    y1 = min(h, int(np.ceil(ys.max())) + pad)
    bw, bh = x1 - x0, y1 - y0
    if bw < 60 or bh < 18 or bw < bh * 1.4:
        return None
    crop = page_bgr[y0:y1, x0:x1].copy()
    # Soft-mask pixels outside polygon with local parchment median so adjacent lines don't bleed in
    rel = np.round(poly - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
    mask = np.zeros((bh, bw), dtype=np.uint8)
    cv2.fillPoly(mask, [rel], 255)
    bg_med = np.median(crop[mask > 0], axis=0) if np.any(mask > 0) else np.array([220, 215, 205])
    # Slightly dilate polygon mask by 3px so ascenders/descenders near boundary aren't clipped
    mask_d = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    crop[mask_d == 0] = np.clip(np.round(bg_med), 0, 255).astype(np.uint8)
    return crop


def _find_matching_image(xml_path: Path, corpus_dir: Path, img_name_hint: str) -> Path | None:
    stem = xml_path.stem
    search_dirs = [
        xml_path.parent,
        xml_path.parent.parent,
        xml_path.parent.parent / "images",
        xml_path.parent.parent / "images" / "images",
        corpus_dir,
    ]
    names = [img_name_hint] if img_name_hint else []
    names += [stem + ext for ext in (".jpg", ".JPG", ".png", ".PNG", ".tif", ".TIF", ".jpeg", ".JPEG")]
    for d in search_dirs:
        if not d.exists():
            continue
        for nm in names:
            cand = d / Path(nm).name
            if cand.exists() and cand.is_file():
                return cand
    # Last resort: match stem anywhere under corpus_dir
    for p in corpus_dir.rglob(f"{stem}.*"):
        if p.suffix.lower() in IMG_EXTS:
            return p
    return None


def _sample_lines_from_line_dir(corpus_dir: Path, max_lines: int = 8) -> list[tuple[np.ndarray, str]]:
    imgs = sorted(p for p in corpus_dir.rglob("*") if p.suffix.lower() in IMG_EXTS and _is_non_eval_path(p))
    out: list[tuple[np.ndarray, str]] = []
    step = max(1, len(imgs) // max(1, max_lines * 3))
    for p in imgs[::step]:
        if len(out) >= max_lines:
            break
        im = _imread_unicode(p)
        if im is None:
            continue
        h, w = im.shape[:2]
        if h < 18 or w < 80 or h > 420 or w < h * 1.4:
            continue
        out.append((im, p.name))
    return out


def _sample_lines_from_xml_corpus(corpus_dir: Path, max_lines: int = 8) -> list[tuple[np.ndarray, str]]:
    xmls = sorted(
        p
        for p in corpus_dir.rglob("*.xml")
        if _is_non_eval_path(p)
        and p.name.lower() not in ("mets.xml", "doc.xml", "metadata.xml")
        and not p.name.lower().startswith("mets")
    )
    out: list[tuple[np.ndarray, str]] = []
    for xp in xmls[:25]:
        if len(out) >= max_lines:
            break
        try:
            ann = load_xml_annotation(xp)
        except Exception:
            continue
        if not ann.lines:
            continue
        img_p = _find_matching_image(xp, corpus_dir, ann.image_filename)
        if img_p is None:
            continue
        page = _imread_unicode(img_p)
        if page is None:
            continue
        # Pick 2-3 clean medium-length lines from the middle of the page
        good_lines = [ln for ln in ann.lines if ln.polygon is not None and len(ln.polygon) >= 3]
        if not good_lines:
            continue
        # Prefer lines with moderate width/height ratio and real text
        mid_start = max(0, len(good_lines) // 4)
        for ln in good_lines[mid_start : mid_start + 6]:
            if len(out) >= max_lines:
                break
            crop = _crop_polygon_line(page, ln.polygon)
            if crop is not None:
                out.append((crop, f"{img_p.name}:{ln.line_id}"))
    return out


def _sample_lines_from_folio_projection(corpus_dir: Path, max_lines: int = 6) -> list[tuple[np.ndarray, str]]:
    """Fallback local-contrast horizontal-projection line slicer for unannotated public-domain manuscript folios."""
    imgs = sorted(p for p in corpus_dir.rglob("*") if p.suffix.lower() in IMG_EXTS and _is_non_eval_path(p))
    out: list[tuple[np.ndarray, str]] = []
    # Skip first folio (often cover/flyleaf); scan interior text folios
    for p in imgs[2:10] or imgs[:6]:
        if len(out) >= max_lines:
            break
        im = _imread_unicode(p)
        if im is None:
            continue
        h, w = im.shape[:2]
        # Focus central text column (skip dark margins & gutter)
        roi = im[int(h * 0.16) : int(h * 0.84), int(w * 0.20) : int(w * 0.80)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Local morphological background subtraction so parchment stains never masquerade as text lines!
        bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
        dark = np.clip(bg.astype(np.float32) - gray.astype(np.float32), 0.0, 255.0)
        ink_mask = (dark > max(22.0, float(np.percentile(dark, 92)) * 0.55)).astype(np.float32)
        proj = ink_mask.mean(axis=1)
        in_band = proj > max(0.035, float(np.percentile(proj, 55)))
        y = 0
        rh, rw = roi.shape[:2]
        while y < rh and len(out) < max_lines:
            if not in_band[y]:
                y += 1
                continue
            y0 = y
            while y < rh and in_band[y]:
                y += 1
            y1 = y
            bh = y1 - y0
            if 26 <= bh <= 120:
                crop = roi[max(0, y0 - 8) : min(rh, y1 + 8), :]
                out.append((crop, f"{p.name}:y{y0}-{y1}"))
    return out


def _draw_colored_strokes(glyph: GlyphStrokes, target_h: int = 72, max_w: int = 430) -> np.ndarray:
    """Render extracted 1D strokes as distinct bright colored polylines on clean off-white canvas."""
    pts_all = [st.points for st in glyph.strokes if len(st.points) >= 1]
    if not pts_all:
        return np.full((target_h, 120, 3), 248, dtype=np.uint8)
    cat = np.vstack(pts_all)
    x0, y0 = float(cat[:, 0].min()), float(cat[:, 1].min())
    x1, y1 = float(cat[:, 0].max()), float(cat[:, 1].max())
    span_x = max(0.15, x1 - x0)
    span_y = max(0.15, y1 - y0)

    pad = 7
    sc = min((target_h - 2 * pad) / span_y, (max_w - 2 * pad) / span_x)
    cw = max(60, min(max_w, int(round(span_x * sc + 2 * pad))))
    canvas = np.full((target_h, cw, 3), (250, 248, 242), dtype=np.uint8)

    for idx, st in enumerate(glyph.strokes):
        col = STROKE_PALETTE_BGR[idx % len(STROKE_PALETTE_BGR)]
        if len(st.points) == 1 or st.is_dot:
            px = int(round((float(st.points[0, 0]) - x0) * sc + pad))
            py = int(round((float(st.points[0, 1]) - y0) * sc + pad))
            cv2.circle(canvas, (px, py), 2, col, -1, cv2.LINE_AA)
        else:
            arr = np.empty_like(st.points, dtype=np.float32)
            arr[:, 0] = (st.points[:, 0] - x0) * sc + pad
            arr[:, 1] = (st.points[:, 1] - y0) * sc + pad
            pts_i = np.round(arr).astype(np.int32)
            cv2.polylines(canvas, [pts_i], False, col, 2, cv2.LINE_AA)
    return canvas


def _restroke_line_preview(
    glyph: GlyphStrokes,
    scribe_key: str,
    target_h: int = 72,
    max_w: int = 430,
    seed: int = 1604,
) -> np.ndarray:
    """Re-stroke extracted real manuscript 1D strokes with script-authentic Virtual Nib + subtle curvature sculpting."""
    base_scr = SCRIPT_VIRTUAL_SCRIBES.get(scribe_key, SCRIPT_VIRTUAL_SCRIBES["latin_chancery_16c"])
    ident = ScribeIdentity(
        identity_id=f"real_sculpt_{scribe_key}",
        seed=seed,
        habit_strength=0.0,
        curve_left_gain=0.30,
        curve_right_gain=-0.16,
        curve_down_gain=0.20,
        sharp_corner_shorten=0.18,
    )
    sculpted = apply_curvature_sculpting(glyph, ident)
    scr = base_scr.copy(
        preserve_source_radii=0.45,
        nib_width_em=base_scr.nib_width_em * 0.92,
        spatial_drift=0.008,
        stroke_slip=0.005,
        stroke_rot_deg=0.8,
        overshoot=0.012,
        hurry=0.14,
        tremor=0.002,
        pen_lift_prob=0.06,
        identity=None,
    )
    mask = render_glyph_strokes(
        sculpted,
        52,
        scr,
        np.random.default_rng(seed),
        perturb=True,
        supersample=2,
        tight_crop=True,
    )
    # Render dark iron-gall ink onto clean light parchment tint
    ih, iw = mask.shape[:2]
    if ih < 4 or iw < 4:
        return np.full((target_h, 120, 3), 235, dtype=np.uint8)
    parch = np.full((ih, iw, 3), (206, 222, 234), dtype=np.float32)  # warm parchment BGR
    ink = np.array([34.0, 44.0, 62.0], dtype=np.float32)  # iron-gall brown-black BGR
    alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
    out = np.clip(parch * (1.0 - alpha) + ink[None, None, :] * alpha, 0, 255).astype(np.uint8)
    sc = min((target_h - 6) / max(1, ih), (max_w - 6) / max(1, iw))
    nw, nh = max(24, int(round(iw * sc))), max(16, int(round(ih * sc)))
    resized = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC)
    canvas = np.full((target_h, min(max_w, nw + 8), 3), (206, 222, 234), dtype=np.uint8)
    y0 = max(0, (target_h - nh) // 2)
    canvas[y0 : y0 + nh, 4 : 4 + nw] = resized[: target_h - y0, : canvas.shape[1] - 4]
    return canvas


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # (Display label, corpus_dir_name, loader_kind, scribe_key)
    style_specs: list[tuple[str, str, str, str]] = [
        ("1. German 19c Kurrent (Swiss)", "s13_german_kurrent_19c_swiss", "xml", "german_kurrent_18c"),
        ("2. German 16c Kanzlei (ICFHR)", "s13_german_icfhr2016_kanzlei", "xml", "german_fraktur_16c"),
        ("3. French 17c Chancery (CREMMA)", "s13_french_cremma17", "xml", "latin_chancery_16c"),
        ("4. Latin Gothic Textualis (CATMuS)", "latin_catmus_textualis", "lines", "german_fraktur_16c"),
        ("5. Latin Medieval Cursiva (CATMuS)", "latin_catmus_cursiva", "lines", "latin_chancery_16c"),
        ("6. Latin Carolingian (CATMuS)", "latin_catmus_caroline", "lines", "latin_chancery_16c"),
        ("7. Arabic Medieval (BnF AGAPET)", "s13_arabic_agapet", "xml", "arabic_naskh_qalam"),
        ("8. Arabic Historical (HAAM)", "s13_arabic_haam", "lines", "arabic_ruqaa_qalam"),
        ("9. Urdu / Persian Nastaliq (NUST)", "nastaliq_nust_uhwr", "lines", "persian_nastaliq_qalam"),
        ("10. Persian Historical (HPMD)", "persian_hpmd_nc", "xml", "persian_nastaliq_qalam"),
        ("11. Hebrew Historical (HEOCR CC0)", "hebrew_heocr_historical_cc0", "lines", "hebrew_genizah_kulmus"),
        ("12. Hebrew Medieval Bible (BiblIA)", "hebrew_biblia_med", "xml", "hebrew_genizah_kulmus"),
        ("13. Syriac 12c (St. Mark's)", "syriac_stmarks_36_12c", "xml", "syriac_serto_reed"),
        ("14. Byzantine Greek (Patrologia)", "greek_patrologia_graeca_ccby", "xml", "greek_byzantine_reed"),
        ("15. Ancient Greek Papyrus (Zenon)", "greek_zenon_papyri_ccby", "xml", "greek_byzantine_reed"),
        ("16. Sanskrit Devanagari (Heidelberg)", "htru_sanskrit_heidelberg_deva", "xml", "devanagari_sanskrit_reed"),
        ("17. Ethiopic / Ge'ez (HHD CC-BY)", "ethiopic_hhd_full_train_ccby", "lines", "ethiopic_geez_reed"),
        ("18. Coptic Uncial (BL Or.6801 PDM)", "coptic_bl_or6801_pdm", "folio", "coptic_uncial_reed"),
    ]

    summary_rows: list[dict[str, Any]] = []
    visual_rows: list[tuple[str, np.ndarray, GlyphStrokes | None, str, dict[str, Any]]] = []

    print(f"{'Style':36s} | {'OK/N':6s} | {'Clarity':7s} | {'Strokes':7s} | {'ms/ln':6s} | Reasons")
    print("-" * 92)

    for idx, (label, cname, kind, skey) in enumerate(style_specs):
        cdir = CORPORA_ROOT / cname
        if not cdir.exists():
            print(f"{label:36s} | MISSING ({cname})")
            continue
        if kind == "lines":
            samples = _sample_lines_from_line_dir(cdir, max_lines=8)
        elif kind == "xml":
            samples = _sample_lines_from_xml_corpus(cdir, max_lines=8)
        else:
            samples = _sample_lines_from_folio_projection(cdir, max_lines=6)

        if not samples:
            print(f"{label:36s} | NO SAMPLES FOUND ({cname})")
            continue

        ok_cnt = 0
        clarities: list[float] = []
        strokes_cnt: list[int] = []
        times_ms: list[float] = []
        reasons: dict[str, int] = {}
        best_vis: tuple[float, np.ndarray, GlyphStrokes | None] | None = None

        for crop_bgr, src_id in samples:
            t0 = time.perf_counter()
            res = vectorize_real_line_crop(
                crop_bgr,
                text="",
                target_h=96,
                max_width_px=620,
                source_tag=f"real:{cname}",
                variant_id=src_id,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms)
            reasons[res.reason] = reasons.get(res.reason, 0) + 1
            if res.glyph is not None:
                ok_cnt += 1
                clarities.append(res.clarity_score)
                strokes_cnt.append(res.stroke_count)
                # Prefer a crisp representative sample (good clarity, 12-120 strokes)
                vis_score = res.clarity_score + (0.2 if 10 <= res.stroke_count <= 140 else 0.0)
                if best_vis is None or vis_score > best_vis[0]:
                    best_vis = (vis_score, crop_bgr, res.glyph)
            elif best_vis is None:
                best_vis = (-1.0, crop_bgr, None)

        med_clar = float(np.median(clarities)) if clarities else 0.0
        med_str = int(round(float(np.median(strokes_cnt)))) if strokes_cnt else 0
        med_ms = float(np.median(times_ms)) if times_ms else 0.0
        row_stat = {
            "style": label,
            "corpus": cname,
            "tested": len(samples),
            "ok": ok_cnt,
            "pass_rate": round(ok_cnt / max(1, len(samples)), 3),
            "median_clarity": round(med_clar, 3),
            "median_strokes": med_str,
            "median_ms": round(med_ms, 1),
            "reasons": reasons,
        }
        summary_rows.append(row_stat)
        print(
            f"{label:36s} | {ok_cnt:2d}/{len(samples):<3d} | {med_clar:7.3f} | {med_str:7d} | {med_ms:6.1f} | {reasons}"
        )

        if best_vis is not None:
            visual_rows.append((label, best_vis[1], best_vis[2], skey, row_stat))

    # Build side-by-side contact sheet in gitignored data/eval/stroke_real_manuscript_qc/
    lbl_font = ImageFont.truetype(str(CARDO_FONT), 14) if CARDO_FONT.exists() else ImageFont.load_default()
    hdr_font = ImageFont.truetype(str(CARDO_FONT), 15) if CARDO_FONT.exists() else ImageFont.load_default()

    row_h = 98
    col_w = 435
    sheet_w = 18 + col_w * 3 + 32
    sheet_h = 62 + len(visual_rows) * row_h
    sheet = np.full((sheet_h, sheet_w, 3), 246, dtype=np.uint8)
    pil = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)

    total_tested = sum(r["tested"] for r in summary_rows)
    total_ok = sum(r["ok"] for r in summary_rows)
    dr.text(
        (16, 10),
        f"Real Manuscript Vectorization Benchmark Across {len(visual_rows)} Historical Styles ({total_ok}/{total_tested} lines OK = {100.0 * total_ok / max(1, total_tested):.1f}%)",
        fill=(20, 22, 30),
        font=hdr_font,
    )
    dr.text((16, 36), "Column 1: Real Manuscript Line Scan (Unmodified)", fill=(45, 55, 75), font=lbl_font)
    dr.text((16 + col_w + 12, 36), "Column 2: Extracted 1D Vector Strokes (Color = Stroke ID)", fill=(45, 55, 75), font=lbl_font)
    dr.text(
        (16 + 2 * (col_w + 12), 36),
        "Column 3: Re-Stroked via Script Nib + Curvature Sculpting",
        fill=(45, 55, 75),
        font=lbl_font,
    )

    for idx, (label, orig_bgr, glyph, skey, st) in enumerate(visual_rows):
        y = 60 + idx * row_h
        meta = f"{label}  |  OK: {st['ok']}/{st['tested']}  |  clarity={st['median_clarity']:.2f}  |  strokes={st['median_strokes']}  |  {st['median_ms']:.0f}ms"
        dr.text((16, y), meta, fill=(28, 28, 36), font=lbl_font)

        # Col 1: Real scan (clipped horizontally to match max_width_px=620 at target_h=96!)
        oh, ow = orig_bgr.shape[:2]
        scale_v = 96.0 / max(16.0, float(oh))
        if ow * scale_v > 620:
            orig_show = orig_bgr[:, : max(32, int(round(620.0 / scale_v)))]
        else:
            orig_show = orig_bgr
        sh, sw = orig_show.shape[:2]
        sc1 = min(68.0 / max(1, sh), (col_w - 6) / max(1, sw))
        nw1, nh1 = max(24, int(round(sw * sc1))), max(16, int(round(sh * sc1)))
        orig_rgb = cv2.cvtColor(cv2.resize(orig_show, (nw1, nh1), interpolation=cv2.INTER_AREA if sc1 < 1.0 else cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
        pil.paste(Image.fromarray(orig_rgb), (16, y + 20))

        # Col 2 & Col 3
        if glyph is not None:
            vec_bgr = _draw_colored_strokes(glyph, target_h=68, max_w=col_w - 6)
            pil.paste(Image.fromarray(cv2.cvtColor(vec_bgr, cv2.COLOR_BGR2RGB)), (16 + col_w + 12, y + 20))
            re_bgr = _restroke_line_preview(glyph, skey, target_h=68, max_w=col_w - 6, seed=9000 + idx)
            pil.paste(Image.fromarray(cv2.cvtColor(re_bgr, cv2.COLOR_BGR2RGB)), (16 + 2 * (col_w + 12), y + 20))
        else:
            dr.text((16 + col_w + 16, y + 36), f"[Vectorization failed: {st['reasons']}]", fill=(180, 36, 36), font=lbl_font)

    out_img = OUT_DIR / "qc_real_manuscript_vectorization_all_styles.jpg"
    pil.save(out_img, quality=92)
    out_json = OUT_DIR / "real_manuscript_vectorization_summary.json"
    out_json.write_text(json.dumps({"total_tested": total_tested, "total_ok": total_ok, "styles": summary_rows}, indent=2), encoding="utf-8")
    print(f"\nSaved visual QC sheet: {out_img}")
    print(f"Saved JSON summary:   {out_json}")


if __name__ == "__main__":
    main()
