"""Visual QC & Showcase Generator for Rediscover's Vector Stroke & Virtual Quill Engine.

Generates three high-resolution visual verification sheets in `src/rediscover/ocr/synthetic/showcase/`
(or a custom `--out-dir`):
  1. `qc_stroke_alchemical_topologies.jpg`: All 48 alchemical/apothecary/archival symbols across
     5 multi-topology Virtual-Quill variants each (with readable English labels).
  2. `qc_stroke_plotter_scribes.jpg`: Curated Hershey (PD) + EMS (OFL-1.1) single-line SVG plotter
     fonts rendered through all 7 historical Virtual Scribes on real CC-BY-4.0 parchment.
  3. `qc_stroke_ttf_skeleton_vs_nudge.jpg`: Side-by-side comparison of Static PIL vs. Native TTF
     Vector Outline Nudging vs. Universal TTF Centerline Skeleton + Virtual Quill Re-Stroking,
     plus a colored skeleton-topology inspection strip.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rediscover.ocr.synthetic.alchemical_strokes import (
    ALL_STROKE_SYMBOLS,
    build_alchemical_stroke_bank,
    get_alchemical_variant_count,
    render_alchemical_symbol_mask,
)
from rediscover.ocr.synthetic.archival_artifacts import apply_corner_ink_bleed
from rediscover.ocr.synthetic.illuminated_initials import (
    _DEFAULT_SUBSTRATE_LIB,
    _GLYPHFLOW_DIR,
    _organic_ink_blend,
    make_substrate_canvas,
)
from rediscover.ocr.synthetic.line_splice import (
    apply_continuous_polygon_mask,
    detect_polygon_mask_exterior,
    seamless_splice_line,
)
from rediscover.ocr.synthetic.rubric_apothecary import _sample_ink_color
from rediscover.ocr.synthetic.stroke_engine import (
    SCRIPT_VIRTUAL_SCRIBES,
    VIRTUAL_SCRIBES,
    ScribeIdentity,
    StrokeFontBank,
    VirtualScribe,
    apply_curvature_sculpting,
    extract_ttf_skeleton_glyph,
    load_open_stroke_banks,
    render_glyph_strokes,
    render_multiscript_stroke_line,
    render_nudged_ttf_line,
    render_stroke_text_line,
    sample_scribe_identity,
    sample_virtual_scribe,
    vectorize_real_glyph_crop,
)

CARDO_FONT = ROOT / _GLYPHFLOW_DIR / "Cardo-Regular.ttf"
SUB_LIB = ROOT / _DEFAULT_SUBSTRATE_LIB

SYMBOL_LABELS: dict[str, str] = {
    "☉": "Sol", "☽": "Luna+", "☾": "Luna-", "☿": "Merc", "♀": "Venus", "♂": "Mars",
    "♃": "Jup", "♄": "Sat", "♁": "Antim", "🝁": "Calx",
    "🜁": "Air", "🜂": "Fire", "🜃": "Earth", "🜄": "Water",
    "🜍": "Sulf", "🜔": "Salt", "🜕": "Nitre", "🜖": "Vitr", "🜗": "AqFor",
    "🜊": "Acet", "🝆": "Oil", "✶": "SalAm", "🜿": "Tart", "🜺": "Ars",
    "🜓": "Cinn", "🜞": "Alum", "🜸": "Verd", "🜮": "Cruc",
    "🝉": "Alem", "🝊": "B.Mar", "🝤": "DayNt", "🝮": "Subl", "🝯": "Prec",
    "♈": "Aries", "♉": "Taur", "♋": "Canc", "♌": "Leo", "♎": "Libra", "♑": "Capr", "♒": "Aquar",
    "℞": "Rx", "ʒ": "Dram", "℥": "Ounce", "℈": "Scrup", "℔": "Libra#",
    "§": "Sect", "¶": "Pilcr", "†": "Dagg",
}


def _load_lbl_font(sz: int = 14) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return ImageFont.truetype(str(CARDO_FONT), sz) if CARDO_FONT.exists() else ImageFont.load_default()


def _blend_on_parchment(mask: np.ndarray, seed: int, ink_kind: str = "iron_gall", ca_bleed: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mh, mw = mask.shape[:2]
    canvas, _ = make_substrate_canvas(
        max(40, mh + 10),
        max(80, mw + 14),
        style="rubric_lombardic",
        seed=seed,
        use_real_swatches=SUB_LIB.exists(),
        substrate_library_dir=SUB_LIB if SUB_LIB.exists() else None,
    )
    ch, cw = canvas.shape[:2]
    full = np.zeros((ch, cw), dtype=np.uint8)
    y0 = max(0, (ch - mh) // 2)
    x0 = max(0, (cw - mw) // 2)
    full[y0 : y0 + mh, x0 : x0 + mw] = mask
    ink_bgr = _sample_ink_color(ink_kind, rng)
    img = _organic_ink_blend(canvas, full, ink_bgr, rng, wobble_px=0.35, ink_density=0.92)
    if ca_bleed:
        img, _ = apply_corner_ink_bleed(img, steps=1, bleed_strength=0.28, seed=seed + 7)
    return img


def build_qc_01_alchemical_topologies(out_dir: Path) -> Path:
    rng = np.random.default_rng(1604)
    lbl_font = _load_lbl_font(14)
    cols = 4
    n_syms = len(ALL_STROKE_SYMBOLS)
    rows = (n_syms + cols - 1) // cols
    cell_w, cell_h = 376, 74
    sheet = np.full((rows * cell_h + 36, cols * cell_w + 16, 3), 245, dtype=np.uint8)
    pil = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    dr.text(
        (12, 8),
        "QC 01 - All 48 Alchemical / Apothecary Symbols (5 Multi-Topology Virtual-Quill Variants Each)",
        fill=(25, 25, 30),
        font=lbl_font,
    )

    scribe_names = list(VIRTUAL_SCRIBES.keys())
    for idx, ch in enumerate(ALL_STROKE_SYMBOLS):
        r = idx // cols
        c = idx % cols
        x0 = 8 + c * cell_w
        y0 = 32 + r * cell_h
        nv = get_alchemical_variant_count(ch)
        sname = SYMBOL_LABELS.get(ch, f"U+{ord(ch):04X}")
        dr.rectangle([x0, y0, x0 + cell_w - 6, y0 + cell_h - 4], outline=(205, 200, 190), fill=(252, 249, 242))
        dr.text((x0 + 6, y0 + 14), sname, fill=(20, 20, 25), font=lbl_font)
        dr.text((x0 + 6, y0 + 34), f"({nv}v)", fill=(95, 90, 82), font=lbl_font)
        cx = x0 + 74
        for k in range(5):
            scr = sample_virtual_scribe(rng, preset=scribe_names[(idx + k) % len(scribe_names)], jitter_strength=0.55)
            m = render_alchemical_symbol_mask(ch, target_h=46, rng=rng, scribe=scr, variant_idx=k)
            p_bgr = _blend_on_parchment(m, seed=1000 + idx * 17 + k, ink_kind="iron_gall" if k % 4 != 3 else "dark_sepia", ca_bleed=False)
            p_rgb = cv2.cvtColor(p_bgr, cv2.COLOR_BGR2RGB)
            ph, pw = p_rgb.shape[:2]
            sc = min(1.0, 56.0 / max(1, ph), 54.0 / max(1, pw))
            nw, nh = max(12, int(round(pw * sc))), max(12, int(round(ph * sc)))
            p_im = Image.fromarray(p_rgb).resize((nw, nh), Image.Resampling.LANCZOS)
            pil.paste(p_im, (cx, y0 + max(4, (cell_h - 4 - nh) // 2)))
            cx += 58

    out = out_dir / "qc_stroke_alchemical_topologies.jpg"
    pil.save(out, quality=92)
    return out


def build_qc_02_scribes_and_plotter_fonts(out_dir: Path) -> Path:
    rng = np.random.default_rng(2027)
    lbl_font = _load_lbl_font(14)
    alch_bank = build_alchemical_stroke_bank(seed=1604)
    open_banks = load_open_stroke_banks(ROOT / "data/synth_stroke_fonts")
    by_stem = {Path(b.source_path).stem: b for b in open_banks}

    sample_text = "℞ Nimb ☿ ℥.ij. und ☉ mit 🜍 & 🜖: Öl über Äschengrau!"
    rows_spec = [
        ("EMSAllure + kanzlei_formal", by_stem["EMSAllure"], VIRTUAL_SCRIBES["kanzlei_formal"]),
        ("EMSCasualHand + alchemist_notebook", by_stem["EMSCasualHand"], VIRTUAL_SCRIBES["alchemist_notebook"]),
        ("EMSDecorousScript + pointed_cursive", by_stem["EMSDecorousScript"], VIRTUAL_SCRIBES["pointed_cursive"]),
        ("HersheyGothGerman + monastic_bastarda", by_stem["HersheyGothGerman"], VIRTUAL_SCRIBES["monastic_bastarda"]),
        ("HersheyScript1 + dry_hurried_hand", by_stem["HersheyScript1"], VIRTUAL_SCRIBES["dry_hurried_hand"]),
        ("EMSReadabilityItalic + fine_apothecary", by_stem["EMSReadabilityItalic"], VIRTUAL_SCRIBES["fine_apothecary"]),
        ("EMSElfin + shaky_elder_hand", by_stem["EMSElfin"], VIRTUAL_SCRIBES["shaky_elder_hand"]),
        ("HersheyGothEnglish + kanzlei_formal", by_stem["HersheyGothEnglish"], VIRTUAL_SCRIBES["kanzlei_formal"]),
        ("EMSPepita + alchemist_notebook", by_stem["EMSPepita"], VIRTUAL_SCRIBES["alchemist_notebook"]),
    ]

    row_h = 88
    sheet_w = 1360
    sheet = np.full((len(rows_spec) * row_h + 36, sheet_w, 3), 246, dtype=np.uint8)
    pil = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    dr.text(
        (14, 8),
        "QC 02 - Plotter Single-Line SVG Fonts (Hershey PD + EMS OFL) x 7 Virtual Scribes: [Rx] Nimb [Merc] [Oz].ij. und [Sol] mit [Sulf] & [Vitr]: Öl über Äschengrau!",
        fill=(25, 25, 30),
        font=lbl_font,
    )

    for idx, (label, bank, scribe) in enumerate(rows_spec):
        y = 34 + idx * row_h
        mask, _ = render_stroke_text_line(
            sample_text,
            bank,
            scribe,
            em_px=38,
            rng=rng,
            fallback_banks=(alch_bank,),
            fallback_ttf=ROOT / _GLYPHFLOW_DIR / "Cardo-Regular.ttf",
        )
        img_bgr = _blend_on_parchment(mask, seed=2000 + idx * 13, ink_kind="iron_gall" if idx % 3 != 2 else "dark_sepia")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ih, iw = img_rgb.shape[:2]
        sc = min(1.0, 60.0 / max(1, ih), (sheet_w - 28) / max(1, iw))
        nw, nh = max(20, int(round(iw * sc))), max(18, int(round(ih * sc)))
        im = Image.fromarray(img_rgb).resize((nw, nh), Image.Resampling.LANCZOS)
        dr.text((14, y), label, fill=(35, 35, 45), font=lbl_font)
        pil.paste(im, (14, y + 20))

    out = out_dir / "qc_stroke_plotter_scribes.jpg"
    pil.save(out, quality=92)
    return out


def build_qc_03_ttf_skeleton_vs_nudge(out_dir: Path) -> Path:
    rng = np.random.default_rng(3033)
    lbl_font = _load_lbl_font(14)
    alch_bank = build_alchemical_stroke_bank(seed=1604)
    fonts_to_test = [
        ("Fondamento-Italic.ttf", "Ex ☿ et ☉ tinctura: destillire im Balneo!", "alchemist_notebook"),
        ("UnifrakturMaguntia-Regular.ttf", "Österreichische Artzeney-Ordnung: Wermut & Öl", "monastic_bastarda"),
        ("Caveat-Regular.ttf", "Calcinavimus 🜍 cum 🜖 et 🜊 per retortam.", "pointed_cursive"),
        ("Cardo-Italic.ttf", "Σοφία καὶ ἰατρική · Aqua vitæ & ℞ ℥.ij.", "kanzlei_formal"),
    ]

    row_h = 225
    sheet_w = 1360
    sheet = np.full((len(fonts_to_test) * row_h + 154, sheet_w, 3), 246, dtype=np.uint8)
    pil = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    dr.text(
        (14, 8),
        "QC 03 - Normal TTF: (A) Static PIL  vs  (B) Vector Outline Nudged  vs  (C) Centerline Skeleton + Virtual Quill",
        fill=(25, 25, 30),
        font=lbl_font,
    )

    for idx, (fname, txt, scribe_name) in enumerate(fonts_to_test):
        fpath = ROOT / _GLYPHFLOW_DIR / fname
        y_base = 34 + idx * row_h
        dr.line([(10, y_base - 4), (sheet_w - 10, y_base - 4)], fill=(200, 195, 185), width=1)

        f_pil = ImageFont.truetype(str(fpath), 36)
        pr = ImageDraw.Draw(Image.new("L", (16, 16), 0))
        tw = max(120, int(pr.textlength(txt, font=f_pil)) + 40)
        im_a = Image.new("L", (tw, 62), 0)
        ImageDraw.Draw(im_a).text((16, 10), txt, font=f_pil, fill=244)
        bgr_a = _blend_on_parchment(np.asarray(im_a, dtype=np.uint8), seed=3100 + idx, ca_bleed=False)

        scr = VIRTUAL_SCRIBES[scribe_name].copy(preserve_source_radii=0.35)
        m_b, _ = render_nudged_ttf_line(
            txt,
            fpath,
            em_px=38,
            rng=rng,
            drift_amplitude=0.024,
            edge_jitter=0.0045,
            slant_deg=4.5,
            fallback_banks=(alch_bank,),
            scribe=scr,
        )
        bgr_b = _blend_on_parchment(m_b, seed=3200 + idx, ca_bleed=True)

        sk_bank = StrokeFontBank.from_ttf(fpath, set(txt), render_px=128)
        m_c, _ = render_stroke_text_line(txt, sk_bank, scr, em_px=38, rng=rng, fallback_banks=(alch_bank,))
        bgr_c = _blend_on_parchment(m_c, seed=3300 + idx, ca_bleed=True)

        for sub_i, (sub_lbl, im_bgr) in enumerate([
            (f"[{fname}] (A) Static PIL", bgr_a),
            (f"[{fname}] (B) Native TTF Vector Outline Nudged (correlated drift + micro-edge + stroke fallback)", bgr_b),
            (f"[{fname}] (C) Outline -> Centerline Skeleton -> Virtual Quill ({scribe_name})", bgr_c),
        ]):
            yy = y_base + sub_i * 72
            rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
            ih, iw = rgb.shape[:2]
            sc = min(1.0, 50.0 / max(1, ih), (sheet_w - 28) / max(1, iw))
            nw, nh = max(20, int(round(iw * sc))), max(16, int(round(ih * sc)))
            dr.text((14, yy), sub_lbl, fill=(35, 35, 45), font=lbl_font)
            pil.paste(Image.fromarray(rgb).resize((nw, nh), Image.Resampling.LANCZOS), (14, yy + 18))

    y_sk = 34 + len(fonts_to_test) * row_h + 6
    dr.text(
        (14, y_sk),
        "Skeleton Topology Check (Minimal-8 Thinning + Spur Pruning + Tangent Stitching): Colors = stitched strokes",
        fill=(25, 25, 30),
        font=lbl_font,
    )
    test_glyphs = [
        ("A", "Fondamento-Italic.ttf"), ("X", "Fondamento-Italic.ttf"), ("k", "Fondamento-Italic.ttf"),
        ("g", "Fondamento-Italic.ttf"), ("ß", "Fondamento-Italic.ttf"), ("Ö", "Fondamento-Italic.ttf"),
        ("t", "Cardo-Regular.ttf"), ("e", "Cardo-Regular.ttf"), ("Ω", "Cardo-Regular.ttf"),
        ("R", "UnifrakturMaguntia-Regular.ttf"), ("☉", "NotoSansSymbols2-Regular.ttf"), ("℞", "Cardo-Regular.ttf"),
    ]
    palette = [(220, 40, 40), (30, 140, 220), (30, 165, 65), (200, 120, 20), (150, 40, 190), (20, 150, 150)]
    for gi, (ch, fn) in enumerate(test_glyphs):
        g = extract_ttf_skeleton_glyph(ROOT / _GLYPHFLOW_DIR / fn, ch, render_px=128)
        tile = np.full((96, 96, 3), 252, dtype=np.uint8)
        if g is not None:
            for si, st in enumerate(g.strokes):
                col = palette[si % len(palette)]
                pts = st.points.copy()
                px = np.round((pts[:, 0] * 72.0) + 16.0).astype(np.int32)
                py = np.round((pts[:, 1] * 72.0) + 10.0).astype(np.int32)
                if st.is_dot or len(pts) == 1:
                    cv2.circle(tile, (int(px[0]), int(py[0])), 4, col, -1, cv2.LINE_AA)
                else:
                    cv2.polylines(tile, [np.stack([px, py], axis=1)], False, col, 2, cv2.LINE_AA)
                    cv2.circle(tile, (int(px[0]), int(py[0])), 2, (0, 0, 0), -1)
        x_t = 14 + gi * 110
        pil.paste(Image.fromarray(tile), (x_t, y_sk + 24))
        dr.rectangle([x_t, y_sk + 24, x_t + 96, y_sk + 120], outline=(180, 180, 180))
        lbl = SYMBOL_LABELS.get(ch, ch)
        dr.text((x_t + 4, y_sk + 26), f"{lbl} ({len(g.strokes) if g else 0}s)", fill=(40, 40, 40), font=lbl_font)

    out = out_dir / "qc_stroke_ttf_skeleton_vs_nudge.jpg"
    pil.save(out, quality=92)
    return out


def build_qc_04_real_glyph_vectorization(out_dir: Path) -> Path:
    """Showcase vectorizing REAL 1604 Kassel manuscript glyph crops -> 1D strokes -> Virtual Quill variants."""
    rng = np.random.default_rng(4044)
    lbl_font = _load_lbl_font(14)
    master_dir = ROOT / "data/ft_kassel_v6_glyph_bank/verified_glyphs_master"
    target_codes = [
        ("U263F", "☿"), ("U2609", "☉"), ("U263D", "☽"), ("U2640", "♀"),
        ("U2642", "♂"), ("U2643", "♃"), ("U2644", "♄"), ("U2641", "♁"),
        ("U1F702", "🜂"), ("U1F704", "🜄"), ("U1F70D", "🜍"), ("U1F714", "🜔"),
        ("U1F716", "🜖"), ("U1F70A", "🜊"), ("U2736", "✶"), ("U211E", "℞"),
        ("U0292", "ʒ"), ("U2125", "℥"), ("U2114", "℔"), ("U2108", "℈"),
    ]
    rows_data: list[tuple[str, np.ndarray, Any]] = []
    if master_dir.exists():
        for code, ch in target_codes:
            sub = master_dir / code
            if not sub.exists():
                continue
            best_item = None
            for fp in sorted(sub.glob("*.png"))[:12]:
                im = cv2.imdecode(np.fromfile(str(fp), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if im is None:
                    continue
                res = vectorize_real_glyph_crop(im, ch, min_clarity=0.35, render_px=128)
                if res.glyph is not None:
                    if best_item is None or res.clarity_score > best_item[2].clarity_score:
                        best_item = (ch, im, res)
            if best_item is not None:
                rows_data.append(best_item)

    cols = 2
    n_rows = max(1, (len(rows_data) + cols - 1) // cols)
    cell_w, cell_h = 680, 82
    sheet = np.full((n_rows * cell_h + 40, cols * cell_w + 16, 3), 246, dtype=np.uint8)
    pil = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    dr.text(
        (12, 8),
        "QC 04 - Real 1604 Kassel Alchemica Glyph Vectorizer: [Real Crop] -> [1D Skeleton Strokes] -> [5 New Virtual-Quill Variants]",
        fill=(25, 25, 30),
        font=lbl_font,
    )

    palette = [(220, 40, 40), (30, 140, 220), (30, 165, 65), (200, 120, 20), (150, 40, 190), (20, 150, 150)]
    scribe_names = list(VIRTUAL_SCRIBES.keys())
    for idx, (ch, raw_im, res) in enumerate(rows_data):
        r = idx // cols
        c = idx % cols
        x0 = 8 + c * cell_w
        y0 = 34 + r * cell_h
        sname = SYMBOL_LABELS.get(ch, ch)
        dr.rectangle([x0, y0, x0 + cell_w - 6, y0 + cell_h - 4], outline=(205, 200, 190), fill=(252, 249, 242))
        dr.text((x0 + 6, y0 + 12), f"{sname}", fill=(20, 20, 25), font=lbl_font)
        dr.text((x0 + 6, y0 + 30), f"cl={res.clarity_score:.2f}", fill=(80, 75, 68), font=lbl_font)
        dr.text((x0 + 6, y0 + 48), f"{res.stroke_count} str", fill=(80, 75, 68), font=lbl_font)

        # (1) Real glyph crop rendered on parchment
        real_bgr = _blend_on_parchment(raw_im if raw_im.ndim == 2 else cv2.cvtColor(raw_im, cv2.COLOR_BGR2GRAY), seed=4100 + idx, ca_bleed=False)
        real_rgb = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2RGB)
        rh, rw = real_rgb.shape[:2]
        sc = min(1.0, 62.0 / max(1, rh), 66.0 / max(1, rw))
        pil.paste(Image.fromarray(real_rgb).resize((max(14, int(rw * sc)), max(14, int(rh * sc))), Image.Resampling.LANCZOS), (x0 + 72, y0 + 8))

        # (2) Extracted 1D colored skeleton strokes
        tile = np.full((66, 66, 3), 255, dtype=np.uint8)
        g = res.glyph
        all_p = np.vstack([s.points for s in g.strokes])
        xmin, ymin = float(all_p[:, 0].min()), float(all_p[:, 1].min())
        span = max(0.25, float(all_p[:, 0].max()) - xmin, float(all_p[:, 1].max()) - ymin)
        for si, st in enumerate(g.strokes):
            col = palette[si % len(palette)]
            px = np.round((st.points[:, 0] - xmin) / span * 52.0 + 7.0).astype(np.int32)
            py = np.round((st.points[:, 1] - ymin) / span * 52.0 + 7.0).astype(np.int32)
            if st.is_dot or len(px) == 1:
                cv2.circle(tile, (int(px[0]), int(py[0])), 3, col, -1, cv2.LINE_AA)
            else:
                cv2.polylines(tile, [np.stack([px, py], axis=1)], False, col, 2, cv2.LINE_AA)
        pil.paste(Image.fromarray(tile), (x0 + 150, y0 + 6))
        dr.rectangle([x0 + 150, y0 + 6, x0 + 216, y0 + 72], outline=(170, 170, 175))

        # (3) 5 brand-new kinematically varied Virtual-Quill variants from that REAL glyph's strokes!
        cx = x0 + 232
        for k in range(5):
            scr = sample_virtual_scribe(rng, preset=scribe_names[(idx + k) % len(scribe_names)], jitter_strength=0.65)
            scr = scr.copy(preserve_source_radii=0.35 if k % 2 == 0 else 0.0)
            m = render_glyph_strokes(g, target_h=48, scribe=scr, rng=rng, perturb=True, supersample=2, tight_crop=True)
            v_bgr = _blend_on_parchment(m, seed=4200 + idx * 19 + k, ink_kind="iron_gall" if k % 3 != 2 else "dark_sepia", ca_bleed=False)
            v_rgb = cv2.cvtColor(v_bgr, cv2.COLOR_BGR2RGB)
            vh, vw = v_rgb.shape[:2]
            sc2 = min(1.0, 60.0 / max(1, vh), 76.0 / max(1, vw))
            pil.paste(Image.fromarray(v_rgb).resize((max(14, int(vw * sc2)), max(14, int(vh * sc2))), Image.Resampling.LANCZOS), (cx, y0 + 8))
            cx += 86

    out = out_dir / "qc_stroke_real_glyph_vectorization.jpg"
    pil.save(out, quality=92)
    return out


def build_qc_05_cursive_trigram_joins(out_dir: Path) -> Path:
    """Showcase 3-glyph trigram contextual cursive ligature joining (disconnected vs connected)."""
    rng = np.random.default_rng(5055)
    lbl_font = _load_lbl_font(14)
    alch_bank = build_alchemical_stroke_bank(seed=1604)
    open_banks = load_open_stroke_banks(ROOT / "data/synth_stroke_fonts")
    by_stem = {Path(b.source_path).stem: b for b in open_banks}
    fond_path = ROOT / _GLYPHFLOW_DIR / "Fondamento-Italic.ttf"

    sample = "℞ von oleo, wein, berg & ☿ij: destillire im Balneo!"
    fond_bank = StrokeFontBank.from_ttf(fond_path, set(sample), render_px=120)

    pairs = [
        ("EMSCasualHand + alchemist_notebook", by_stem["EMSCasualHand"], VIRTUAL_SCRIBES["alchemist_notebook"]),
        ("EMSReadabilityItalic + pointed_cursive (humanist garland)", by_stem["EMSReadabilityItalic"], VIRTUAL_SCRIBES["pointed_cursive"]),
        ("EMSElfin + dry_hurried_hand (Kurrent angular upstrokes)", by_stem["EMSElfin"], VIRTUAL_SCRIBES["dry_hurried_hand"]),
        ("Fondamento-Italic TTF Skeleton -> Connected Cursive!", fond_bank, VIRTUAL_SCRIBES["pointed_cursive"].copy(preserve_source_radii=0.25)),
    ]

    row_h = 156
    sheet_w = 1360
    sheet = np.full((len(pairs) * row_h + 40, sheet_w, 3), 246, dtype=np.uint8)
    pil = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    dr.text(
        (14, 8),
        "QC 05 - Trigram Contextual Cursive Joining: Disconnected vs. (prev, cur, next) Neighbor-Adapted Hairline Ligatures",
        fill=(25, 25, 30),
        font=lbl_font,
    )

    for idx, (title, bank, scr) in enumerate(pairs):
        y0 = 36 + idx * row_h
        dr.line([(10, y0 - 4), (sheet_w - 10, y0 - 4)], fill=(205, 200, 190), width=1)
        for sub_i, (flag, sub_tag) in enumerate([(False, "Disconnected"), (True, "Trigram-Connected Cursive")]):
            yy = y0 + sub_i * 74
            # Use identical RNG seed per pair so the ONLY difference is trigram cursive joining!
            m, _ = render_stroke_text_line(
                sample,
                bank,
                scr,
                em_px=38,
                rng=np.random.default_rng(5100 + idx),
                fallback_banks=(alch_bank,),
                fallback_ttf=ROOT / _GLYPHFLOW_DIR / "Cardo-Regular.ttf",
                cursive_connect=flag,
            )
            bgr = _blend_on_parchment(m, seed=5200 + idx * 7 + sub_i, ink_kind="iron_gall", ca_bleed=True)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ih, iw = rgb.shape[:2]
            sc = min(1.0, 52.0 / max(1, ih), (sheet_w - 28) / max(1, iw))
            dr.text((14, yy), f"{title}  [{sub_tag}]", fill=(35, 35, 45), font=lbl_font)
            pil.paste(Image.fromarray(rgb).resize((max(20, int(iw * sc)), max(16, int(ih * sc))), Image.Resampling.LANCZOS), (14, yy + 18))

    out = out_dir / "qc_stroke_cursive_trigram_joins.jpg"
    pil.save(out, quality=92)
    return out


def build_qc_06_fake_scribal_hands(out_dir: Path) -> Path:
    """Showcase 8 distinct fake scribal hands from ONE single font + pen-lift/late-landing/dry-skip ablation."""
    lbl_font = _load_lbl_font(14)
    alch_bank = build_alchemical_stroke_bank(seed=1604)
    open_banks = load_open_stroke_banks(ROOT / "data/synth_stroke_fonts")
    by_stem = {Path(b.source_path).stem: b for b in open_banks}
    base_bank = by_stem["EMSReadabilityItalic"]

    sample = "℞ Nimb ☿, ♂ & 🜍: destillire mit Öl über gelinder Wärme!"

    # 8 completely different coherent fake scribes derived from ONE single base font!
    fake_hands = [
        (
            "Fake Hand 1: Tall Condensed Gothic Notary (aspect=0.76, tall x-h & ascenders, upright)",
            VIRTUAL_SCRIBES["kanzlei_formal"].copy(
                slant_deg=2.0, nib_angle_deg=42.0, nib_width_em=0.078, pen_lift_prob=0.06,
                identity=ScribeIdentity("hand_tall_notary", seed=101, aspect_x=0.76, x_height_scale=1.18, ascender_scale=1.36, descender_scale=0.88, loop_inflation=-0.14, crossbar_slope_deg=0.0, crossbar_reach=0.82),
            ),
        ),
        (
            "Fake Hand 2: Wide Sprawling Baroque Alchemist (aspect=1.24, puffy loops, sweeping crossbars +10 deg)",
            VIRTUAL_SCRIBES["alchemist_notebook"].copy(
                slant_deg=17.0, nib_angle_deg=32.0, nib_width_em=0.064, pen_lift_prob=0.16,
                identity=ScribeIdentity("hand_wide_baroque", seed=202, aspect_x=1.24, x_height_scale=0.88, ascender_scale=1.18, descender_scale=1.38, loop_inflation=0.18, crossbar_slope_deg=10.5, crossbar_reach=1.36),
            ),
        ),
        (
            "Fake Hand 3: Back-Slanted Cramped Apothecary (slant=-6 deg, tiny x-height, huge ascenders)",
            VIRTUAL_SCRIBES["fine_apothecary"].copy(
                slant_deg=-6.5, nib_width_em=0.052, pen_lift_prob=0.14,
                identity=ScribeIdentity("hand_backslant", seed=303, aspect_x=0.90, x_height_scale=0.80, ascender_scale=1.42, descender_scale=1.22, vertical_taper=0.16, crossbar_slope_deg=-6.0, crossbar_reach=0.78),
            ),
        ),
        (
            "Fake Hand 4: Heavy Broad-Reed Monastic (thick nib, bottom-heavy taper, compact ascenders)",
            VIRTUAL_SCRIBES["monastic_bastarda"].copy(
                slant_deg=5.0, nib_width_em=0.092, nib_angle_deg=44.0, pen_lift_prob=0.08,
                identity=ScribeIdentity("hand_broad_monastic", seed=404, aspect_x=1.06, x_height_scale=1.12, ascender_scale=0.76, descender_scale=0.78, vertical_taper=-0.18, loop_inflation=0.10, crossbar_reach=1.18),
            ),
        ),
        (
            "Fake Hand 5: Rapid Hurried Dry-Quill Cursive (slant=+23 deg, high hurry, angular joins, 34% pen skips)",
            VIRTUAL_SCRIBES["dry_hurried_hand"].copy(
                slant_deg=23.0, pen_lift_prob=0.34, pen_lift_max_frac=0.24,
                identity=ScribeIdentity("hand_hurried_dry", seed=505, aspect_x=1.12, x_height_scale=0.90, ascender_scale=1.25, descender_scale=1.30, loop_inflation=-0.12, crossbar_slope_deg=11.0, crossbar_reach=1.34),
            ),
        ),
        (
            "Fake Hand 6: Shaky Elder Physician (worn reed, tremor, top-heavy taper, 28% pen lifts)",
            VIRTUAL_SCRIBES["shaky_elder_hand"].copy(
                slant_deg=8.0, pen_lift_prob=0.28, pen_lift_max_frac=0.22,
                identity=ScribeIdentity("hand_elder", seed=606, aspect_x=0.96, x_height_scale=1.08, ascender_scale=0.92, descender_scale=0.90, vertical_taper=0.15, crossbar_slope_deg=-4.5, crossbar_reach=0.90),
            ),
        ),
        (
            "Fake Hand 7: Random Sampled Fake Author #A (sample_scribe_identity seed=707)",
            sample_virtual_scribe(np.random.default_rng(707), preset="pointed_cursive", exaggeration=1.25),
        ),
        (
            "Fake Hand 8: Random Sampled Fake Author #B (sample_scribe_identity seed=808)",
            sample_virtual_scribe(np.random.default_rng(808), preset="alchemist_notebook", exaggeration=1.25),
        ),
    ]

    # Bottom ablation: same hand & seed with pen_lift_prob = 0.0 vs 0.28 vs 0.58!
    ablation_text = "tinctura mercurii et sulphuris: destillire in balneo mariae!"
    ablation_base = VIRTUAL_SCRIBES["alchemist_notebook"].copy(
        identity=ScribeIdentity("ablation_hand", seed=909, aspect_x=1.04, crossbar_slope_deg=6.0, crossbar_reach=1.15),
    )
    ablations = [
        ("Pen-Contact Ablation [pen_lift_prob = 0.00] (continuous full ink contact)", ablation_base.copy(pen_lift_prob=0.0)),
        ("Pen-Contact Ablation [pen_lift_prob = 0.28] (realistic hurried quill skips & late touch-downs)", ablation_base.copy(pen_lift_prob=0.28, pen_lift_max_frac=0.23)),
        ("Pen-Contact Ablation [pen_lift_prob = 0.58] (heavy dry-quill pen lifts, early lift-offs & fiber skips)", ablation_base.copy(pen_lift_prob=0.58, pen_lift_max_frac=0.26)),
    ]

    row_h = 84
    sheet_w = 1360
    total_rows = len(fake_hands) + len(ablations)
    sheet = np.full((total_rows * row_h + 64, sheet_w, 3), 246, dtype=np.uint8)
    pil = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    dr.text(
        (14, 8),
        "QC 06 - 8 Distinct Fake Scribal Hands from ONE Single Base Font (EMSReadabilityItalic) + Pen-Lift / Late-Landing / Dry-Skip Ablation",
        fill=(25, 25, 30),
        font=lbl_font,
    )

    for idx, (label, scr) in enumerate(fake_hands):
        y = 34 + idx * row_h
        m, _ = render_stroke_text_line(
            sample,
            base_bank,
            scr,
            em_px=38,
            rng=np.random.default_rng(6000 + idx),
            fallback_banks=(alch_bank,),
            fallback_ttf=ROOT / _GLYPHFLOW_DIR / "Cardo-Regular.ttf",
        )
        bgr = _blend_on_parchment(m, seed=6100 + idx * 11, ink_kind="iron_gall" if idx % 3 != 2 else "dark_sepia", ca_bleed=True)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ih, iw = rgb.shape[:2]
        sc = min(1.0, 56.0 / max(1, ih), (sheet_w - 28) / max(1, iw))
        dr.text((14, y), label, fill=(30, 30, 40), font=lbl_font)
        pil.paste(Image.fromarray(rgb).resize((max(20, int(iw * sc)), max(16, int(ih * sc))), Image.Resampling.LANCZOS), (14, y + 18))

    y_sep = 34 + len(fake_hands) * row_h + 8
    dr.line([(10, y_sep), (sheet_w - 10, y_sep)], fill=(175, 165, 155), width=2)
    for ai, (label, scr) in enumerate(ablations):
        y = y_sep + 10 + ai * row_h
        m, _ = render_stroke_text_line(
            ablation_text,
            base_bank,
            scr,
            em_px=38,
            rng=np.random.default_rng(6500),  # identical seed so ONLY pen-lift contact changes!
            fallback_banks=(alch_bank,),
            fallback_ttf=ROOT / _GLYPHFLOW_DIR / "Cardo-Regular.ttf",
        )
        bgr = _blend_on_parchment(m, seed=6600, ink_kind="iron_gall", ca_bleed=False)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ih, iw = rgb.shape[:2]
        sc = min(1.0, 56.0 / max(1, ih), (sheet_w - 28) / max(1, iw))
        dr.text((14, y), label, fill=(30, 30, 40), font=lbl_font)
        pil.paste(Image.fromarray(rgb).resize((max(20, int(iw * sc)), max(16, int(ih * sc))), Image.Resampling.LANCZOS), (14, y + 18))

    out = out_dir / "qc_stroke_fake_scribal_hands.jpg"
    pil.save(out, quality=92)
    return out


def build_qc_07_multiscript_atlas(out_dir: Path) -> Path:
    """Comprehensive Multi-Script & Multi-Style Visual Atlas across all 16 Rediscover historical scripts/styles."""
    lbl_font = _load_lbl_font(14)
    alch_bank = build_alchemical_stroke_bank(seed=1604)
    open_banks = load_open_stroke_banks(ROOT / "data/synth_stroke_fonts")
    by_stem = {Path(b.source_path).stem: b for b in open_banks}
    w12 = ROOT / "data/fonts/wave12"
    gf = ROOT / _GLYPHFLOW_DIR
    win = Path("C:/Windows/Fonts")

    # (Title + Romanization + Gloss, mode, font_or_bank, text, scribe_key, rtl)
    specs = [
        (
            "1. German 18c Kurrent (Cursive Pointed Quill, +24° slant, angular joins) | 'Wermut und Öl über gelinder Wärme'",
            "plotter",
            by_stem["EMSAllure"],
            "Wermut und Öl über gelinder Wärme destillire!",
            "german_kurrent_18c",
            False,
        ),
        (
            "2. German 16c Fraktur / Kanzlei (Broad Quill 42°) | 'Österreichische Artzeney-Ordnung: Spießglaß'",
            "plotter",
            by_stem["HersheyGothGerman"],
            "Österreichische Artzeney-Ordnung: Spießglaß & Öl",
            "german_fraktur_16c",
            False,
        ),
        (
            "3. Latin Chancery + Alchemical Shorthand | 'Rx Nimb Merc & Sulf Oz.ij. in Balneo Mariae'",
            "plotter",
            by_stem["EMSDecorousScript"],
            "℞ Nimb ☿ & 🜍 ℥.ij. in Balneo Mariae calcinavimus!",
            "latin_chancery_16c",
            False,
        ),
        (
            "4. Arabic Naskh (RTL, Reed Qalam -56°, Amiri OFL) | 'fi al-tibb wa-al-kimiya' (On medicine & alchemy)",
            "multiscript",
            w12 / "amiri.ttf",
            "كتاب في الطب والكيمياء والعقاقير",
            "arabic_naskh_qalam",
            True,
        ),
        (
            "5. Arabic Ruq'ah Everyday Hand (RTL, Reed Qalam -52°, Aref Ruqaa OFL) | 'bismillah al-rahman al-rahim'",
            "multiscript",
            w12 / "aref_ruqaa.ttf",
            "بسم الله الرحمن الرحيم شفاء ودواء",
            "arabic_ruqaa_qalam",
            True,
        ),
        (
            "6. Persian / Urdu Nastaliq (RTL, Reed Qalam -60°, Noto Nastaliq OFL) | 'darman wa daru-ye giahi' (Herbal remedy)",
            "multiscript",
            w12 / "noto_nastaliq.ttf",
            "درمان و داروی گیاهی برای تندرستی",
            "persian_nastaliq_qalam",
            True,
        ),
        (
            "7. Hebrew Square Genizah (RTL, Steep Kulmus 68°, David Libre OFL) | 'refuah shelamah ve-chokhmah' (Healing & wisdom)",
            "multiscript",
            w12 / "david_libre.ttf",
            "רפואה שלמה וחכמה שמן זית ודבש",
            "hebrew_genizah_kulmus",
            True,
        ),
        (
            "8. Hebrew / Judeo-Arabic Solitreo Cursive (RTL, Pointed Quill, Solitreo OFL) | 'le-keev rosh yikach shemen'",
            "multiscript",
            w12 / "solitreo.ttf",
            "לכאב ראש יקח שמן זית ודבש",
            "hebrew_solitreo_cursive",
            True,
        ),
        (
            "9. Syriac Estrangela / Serto (RTL, Reed -50°, Segoe UI Historic) | 'b-shem aba w-bra w-ruha' (Medical treatise)",
            "multiscript",
            win / "seguihis.ttf",
            "ܒܫܡ ܐܒܐ ܘܒܪܐ ܘܪܘܚܐ ܕܩܘܕܫܐ",
            "syriac_serto_reed",
            True,
        ),
        (
            "10. Polytonic Byzantine Greek (Slanted Reed 32°, Cardo Italic OFL) | 'Sophia kai iatrike techne' (Wisdom & medicine)",
            "multiscript",
            gf / "Cardo-Italic.ttf",
            "Σοφία καὶ ἰατρικὴ τέχνη περὶ βοτανῶν",
            "greek_byzantine_reed",
            False,
        ),
        (
            "11. Coptic Sahidic & Bohairic (Uncial Reed 36°, Noto Coptic OFL, incl. ϧ) | 'Peniot et-khen ni-pheoui'",
            "multiscript",
            w12 / "noto_coptic.ttf",
            "Ⲡⲉⲛⲓⲱⲧ ⲉⲧϧⲉⲛ ⲛⲓⲫⲏⲟⲩⲓ ⲙⲁⲣⲉϥⲧⲟⲩⲃⲟ",
            "coptic_uncial_reed",
            False,
        ),
        (
            "12. Sanskrit Devanagari (Reed 38°, Kalam OFL, conjuncts + Shirorekha) | 'Ayurveda chikitsa shastra'",
            "multiscript",
            gf / "Kalam-Regular.ttf",
            "आयुर्वेद चिकित्सा शास्त्र औषधि योग",
            "devanagari_sanskrit_reed",
            False,
        ),
        (
            "13. Tibetan Uchen Pecha (Bamboo Pen 60°, Himalaya, stacked clusters) | 'Bod kyi sman rtsis rig pa' (Tibetan medicine)",
            "multiscript",
            win / "himalaya.ttf",
            "བོད་ཀྱི་སྨན་རྩིས་རིག་པ་དང་གསོ་རིག",
            "tibetan_pecha_bamboo",
            False,
        ),
        (
            "14. Ethiopic / Ge'ez (Broad Reed 34°, Ebrima) | 'Be-sime Ab we-Weld we-Menfes Qiddus' (Classical Ge'ez)",
            "multiscript",
            win / "ebrima.ttf",
            "በስመ አብ ወወልድ ወመንፈስ ቅዱስ",
            "ethiopic_geez_reed",
            False,
        ),
        (
            "15. Armenian Bolorgir / Notrgir (Broad Quill 35°, Sylfaen) | 'Hayots bzhshkakan grakanutyun' (Medical literature)",
            "multiscript",
            win / "sylfaen.ttf",
            "Հայոց բժշկական գրականութիւն",
            "armenian_bolorgir_quill",
            False,
        ),
        (
            "16. Georgian Mkhedruli & Cyrillic Slavonic | 'Kartuli samedicino' + 'Slovo o vrachebnoi mudrosti'",
            "multiscript_dual",
            (win / "sylfaen.ttf", gf / "CormorantGaramond-Italic.ttf"),
            ("ქართული სამედიცინო წიგნი", "Слово о врачебной мудрости"),
            ("georgian_mkhedruli_quill", "cyrillic_ustav_quill"),
            False,
        ),
    ]

    row_h = 84
    sheet_w = 1420
    sheet = np.full((len(specs) * row_h + 44, sheet_w, 3), 246, dtype=np.uint8)
    pil = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    dr.text(
        (14, 10),
        "QC 07 - Rediscover 16-Script & Historical-Style Vector Stroke Atlas (Script-Authentic Nib Angles, OpenType Shaping, Fake Scribes & Pen Skips)",
        fill=(22, 22, 28),
        font=lbl_font,
    )

    for idx, (title, mode, font_src, text, skey, is_rtl) in enumerate(specs):
        y = 38 + idx * row_h
        dr.text((14, y), title, fill=(32, 32, 42), font=lbl_font)

        if mode == "plotter":
            scr = SCRIPT_VIRTUAL_SCRIBES[skey]
            m, _ = render_stroke_text_line(
                text,
                font_src,
                scr,
                em_px=38,
                rng=np.random.default_rng(7000 + idx),
                fallback_banks=(alch_bank,),
                fallback_ttf=gf / "Cardo-Regular.ttf",
            )
            bgr = _blend_on_parchment(m, seed=7100 + idx * 13, ink_kind="iron_gall", ca_bleed=True)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ih, iw = rgb.shape[:2]
            sc = min(1.0, 56.0 / max(1, ih), (sheet_w - 28) / max(1, iw))
            pil.paste(Image.fromarray(rgb).resize((max(20, int(iw * sc)), max(16, int(ih * sc))), Image.Resampling.LANCZOS), (14, y + 19))
        elif mode == "multiscript_dual":
            cx = 14
            for di in range(2):
                fp_d = font_src[di]
                if not fp_d.exists():
                    continue
                scr_d = SCRIPT_VIRTUAL_SCRIBES[skey[di]].copy(
                    identity=sample_scribe_identity(np.random.default_rng(7500 + di), exaggeration=0.65)
                )
                m, _ = render_multiscript_stroke_line(text[di], fp_d, scr_d, em_px=38, rng=np.random.default_rng(7200 + di), rtl=False)
                bgr = _blend_on_parchment(m, seed=7300 + di * 17, ink_kind="iron_gall" if di == 0 else "dark_sepia", ca_bleed=True)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                ih, iw = rgb.shape[:2]
                sc = min(1.0, 54.0 / max(1, ih), 660.0 / max(1, iw))
                nw, nh = max(20, int(iw * sc)), max(16, int(ih * sc))
                pil.paste(Image.fromarray(rgb).resize((nw, nh), Image.Resampling.LANCZOS), (cx, y + 19))
                cx += nw + 24
        else:
            if not Path(font_src).exists():
                dr.text((18, y + 24), f"[font missing: {font_src}]", fill=(180, 40, 40), font=lbl_font)
                continue
            # Render 2 distinct fake scribal hands side-by-side for every script!
            cx = 14
            for hi in range(2):
                ident = sample_scribe_identity(np.random.default_rng(7400 + idx * 10 + hi), exaggeration=0.70)
                base_scr = SCRIPT_VIRTUAL_SCRIBES[skey]
                scr = base_scr.copy(
                    slant_deg=base_scr.slant_deg + (-3.0 if hi == 0 else 4.0),
                    pen_lift_prob=base_scr.pen_lift_prob * (0.6 if hi == 0 else 1.6),
                    identity=ident,
                )
                m, _ = render_multiscript_stroke_line(
                    text,
                    font_src,
                    scr,
                    em_px=38,
                    rng=np.random.default_rng(7600 + idx * 10 + hi),
                    rtl=is_rtl,
                )
                bgr = _blend_on_parchment(m, seed=7700 + idx * 19 + hi, ink_kind="iron_gall" if hi == 0 else "dark_sepia", ca_bleed=True)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                ih, iw = rgb.shape[:2]
                sc = min(1.0, 54.0 / max(1, ih), 670.0 / max(1, iw))
                nw, nh = max(20, int(iw * sc)), max(16, int(ih * sc))
                pil.paste(Image.fromarray(rgb).resize((nw, nh), Image.Resampling.LANCZOS), (cx, y + 19))
                cx += nw + 22

    out = out_dir / "qc_stroke_multiscript_atlas.jpg"
    pil.save(out, quality=92)
    return out


def build_qc_08_curvature_sculpting(out_dir: Path) -> Path:
    """Visual QC of directional curvature sculpting (convex/concave, up/down, left/right) & sharp corner shortening."""
    lbl_font = _load_lbl_font(14)
    alch_bank = build_alchemical_stroke_bank(seed=1604)
    open_banks = load_open_stroke_banks(ROOT / "data/synth_stroke_fonts")
    by_stem = {Path(b.source_path).stem: b for b in open_banks}
    bank = by_stem.get("EMSElfin") or by_stem.get("EMSAllure") or open_banks[0]

    # Zero-jitter clean scribe so ONLY the pure curvature sculpting & sharp-corner shortening change across rows!
    clean_scribe = VirtualScribe(
        name="clean_curvature_probe",
        nib_type="broad_quill",
        nib_width_em=0.060,
        nib_angle_deg=36.0,
        nib_aspect=0.34,
        slant_deg=6.0,
        baseline_drift_em=0.0,
        glyph_scale_jitter=0.0,
        glyph_tilt_deg=0.0,
        tracking_em=0.04,
        kerning_jitter_em=0.0,
        spatial_drift=0.0,
        stroke_slip=0.0,
        stroke_rot_deg=0.0,
        overshoot=0.0,
        loop_gap_prob=0.0,
        hurry=0.0,
        tremor=0.0,
        sharp_corner_jitter=0.0,
        ink_pooling=0.08,
        ink_depletion=0.0,
        edge_roughness=0.0,
        pen_lift_prob=0.0,
    )

    sample_text = "M W V A N m n u e o g d B S ☿ 🜍 ʒ ♈ ♒"
    # Rows: (label, ScribeIdentity, organic_mode)
    rows: list[tuple[str, ScribeIdentity, bool]] = [
        (
            "0. Neutral Baseline (all curvature gains = 0.0, sharp_corner_shorten = 0.0)",
            ScribeIdentity(identity_id="neutral", habit_strength=0.0),
            False,
        ),
        (
            "1. Convex Exaggerated (+0.52) — puffed outer bowls & fuller arches (o, e, d, B, Merc)",
            ScribeIdentity(identity_id="convex_plus", habit_strength=0.0, curve_convex_gain=0.52),
            False,
        ),
        (
            "2. Convex Dampened (-0.45) — flatter, squared-off outer arches & tauter bowls",
            ScribeIdentity(identity_id="convex_minus", habit_strength=0.0, curve_convex_gain=-0.45),
            False,
        ),
        (
            "3. Concave Deepened (+0.55) — deeper pinched waists & tighter inner bends (S, B, Dram, Aquar)",
            ScribeIdentity(identity_id="concave_plus", habit_strength=0.0, curve_concave_gain=0.55),
            False,
        ),
        (
            "4. Asymmetric LEFT Loop Cheek (left=+0.55, right=-0.34) — left side of loops puffed, right flattened",
            ScribeIdentity(identity_id="left_heavy", habit_strength=0.0, curve_left_gain=0.55, curve_right_gain=-0.34),
            False,
        ),
        (
            "5. Asymmetric RIGHT Loop Cheek (left=-0.34, right=+0.55) — right side of loops puffed, left flattened",
            ScribeIdentity(identity_id="right_heavy", habit_strength=0.0, curve_left_gain=-0.34, curve_right_gain=0.55),
            False,
        ),
        (
            "6. Asymmetric UP vs DOWN (up=+0.52, down=-0.38) — high vaulted top arches, flat bottom bases",
            ScribeIdentity(identity_id="up_vault", habit_strength=0.0, curve_up_gain=0.52, curve_down_gain=-0.38),
            False,
        ),
        (
            "7. Asymmetric DOWN vs UP (up=-0.38, down=+0.52) — flat top arches, deep heavy bottom bowls",
            ScribeIdentity(identity_id="down_bowl", habit_strength=0.0, curve_up_gain=-0.38, curve_down_gain=0.52),
            False,
        ),
        (
            "8. Sharp Turning-Point Shortening (sharp_corner_shorten=0.40) — clipped M / W / V / A / N / Sulf peaks",
            ScribeIdentity(identity_id="short_peaks", habit_strength=0.0, sharp_corner_shorten=0.40),
            False,
        ),
        (
            "9. Messy Turning-Point (x,y) Shift & Jitter (shift_x=+0.38, shift_y=+0.22, corner_jitter=0.50)",
            ScribeIdentity(
                identity_id="messy_corners",
                seed=777,
                habit_strength=0.0,
                sharp_corner_shift_x=0.38,
                sharp_corner_shift_y=0.22,
                sharp_corner_jitter=0.50,
            ),
            False,
        ),
        (
            "10. Organic Fake Scribe Combo (left=+0.38, down=+0.35, concave=+0.32, shorten=0.24, corner_jitter=0.35)",
            ScribeIdentity(
                identity_id="organic_combo",
                habit_strength=0.65,
                curve_concave_gain=0.32,
                curve_left_gain=0.38,
                curve_down_gain=0.35,
                sharp_corner_shorten=0.24,
                sharp_corner_jitter=0.35,
            ),
            True,
        ),
    ]

    # Pre-fetch neutral glyphs for the 4 zoomed overlay diagnostic probes ("o", "S", "M", "☿")
    probe_chars = ["o", "S", "M", "☿"]
    neutral_probes = {}
    for ch in probe_chars:
        g = bank.sample_glyph(ch, np.random.default_rng(1))
        if g is None:
            g = alch_bank.sample_glyph(ch, np.random.default_rng(1))
        if g is not None:
            neutral_probes[ch] = g

    def _draw_probe_strip(ident: ScribeIdentity) -> np.ndarray:
        """Render 4 magnified glyph overlays: light-blue neutral skeleton vs. dark-crimson sculpted strokes."""
        cell_w, cell_h = 84, 70
        strip = np.full((cell_h, cell_w * len(probe_chars), 3), (244, 240, 232), dtype=np.uint8)
        for ci, ch in enumerate(probe_chars):
            g0 = neutral_probes.get(ch)
            if g0 is None:
                continue
            g1 = apply_curvature_sculpting(g0, ident)
            ox = ci * cell_w + 18.0
            oy = 10.0
            sc = 56.0
            # Draw neutral reference strokes in crisp light-steel blue
            for st in g0.strokes:
                if len(st.points) >= 2:
                    pts = np.round(np.column_stack([ox + st.points[:, 0] * sc, oy + st.points[:, 1] * sc])).astype(np.int32)
                    cv2.polylines(strip, [pts], False, (205, 178, 130), 2, cv2.LINE_AA)
            # Draw sculpted strokes on top in dark ink / burgundy
            for st in g1.strokes:
                if len(st.points) >= 2:
                    pts = np.round(np.column_stack([ox + st.points[:, 0] * sc, oy + st.points[:, 1] * sc])).astype(np.int32)
                    cv2.polylines(strip, [pts], False, (32, 24, 150), 2, cv2.LINE_AA)
            if ci > 0:
                cv2.line(strip, (ci * cell_w, 4), (ci * cell_w, cell_h - 4), (218, 212, 200), 1)
        return strip

    row_h = 94
    sheet_w = 1440
    sheet = np.full((len(rows) * row_h + 52, sheet_w, 3), 246, dtype=np.uint8)
    pil = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    dr.text(
        (14, 10),
        "QC 08 - Directional Curvature Sculpting (Convex/Concave, Up/Down, Left/Right Loop Cheeks) & Sharp Turning-Point Shortening",
        fill=(22, 22, 28),
        font=lbl_font,
    )
    dr.text(
        (1080, 28),
        "Zoomed Overlay: Blue=Neutral, Red=Sculpted",
        fill=(90, 45, 45),
        font=_load_lbl_font(12),
    )

    for idx, (label, ident, organic) in enumerate(rows):
        y = 46 + idx * row_h
        dr.text((14, y), label, fill=(28, 28, 38), font=lbl_font)
        if organic:
            scr = VIRTUAL_SCRIBES["alchemist_notebook"].copy(identity=ident, slant_deg=11.0)
        else:
            scr = clean_scribe.copy(identity=ident)

        m, _ = render_stroke_text_line(
            sample_text,
            bank,
            scr,
            em_px=40,
            rng=np.random.default_rng(8100),  # identical seed across rows!
            fallback_banks=(alch_bank,),
            fallback_ttf=CARDO_FONT,
        )
        bgr = _blend_on_parchment(m, seed=8200, ink_kind="iron_gall", ca_bleed=organic)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ih, iw = rgb.shape[:2]
        max_w = 1040
        sc = min(1.0, 68.0 / max(1, ih), max_w / max(1, iw))
        pil.paste(
            Image.fromarray(rgb).resize((max(20, int(iw * sc)), max(16, int(ih * sc))), Image.Resampling.LANCZOS),
            (14, y + 20),
        )

        probe_bgr = _draw_probe_strip(ident)
        probe_rgb = cv2.cvtColor(probe_bgr, cv2.COLOR_BGR2RGB)
        pil.paste(Image.fromarray(probe_rgb), (1080, y + 18))

    out = out_dir / "qc_stroke_curvature_sculpting.jpg"
    pil.save(out, quality=93)
    return out


def build_qc_09_seamless_polygon_splice(out_dir: Path) -> Path:
    """Before/After visual QC of Kraken polygon-mask splice continuity (Naive vs. Paper-Inpaint vs. Unified Mask)."""
    lbl_font = _load_lbl_font(14)
    alch_bank = build_alchemical_stroke_bank(seed=1604)
    open_banks = load_open_stroke_banks(ROOT / "data/synth_stroke_fonts")
    by_stem = {Path(b.source_path).stem: b for b in open_banks}
    bank = by_stem.get("EMSAllure") or open_banks[0]
    scr = VIRTUAL_SCRIBES["alchemist_notebook"].copy(
        identity=sample_scribe_identity(np.random.default_rng(9100), exaggeration=0.6)
    )

    def _naive_concat(strips: list[np.ndarray], blend_px: int = 8) -> np.ndarray:
        th = strips[0].shape[0]
        rs = [
            cv2.resize(s, (max(8, int(round(s.shape[1] * th / s.shape[0]))), th), interpolation=cv2.INTER_AREA)
            if s.shape[0] != th
            else s
            for s in strips
        ]
        out = rs[0].astype(np.float32)
        for nxt in rs[1:]:
            nf = nxt.astype(np.float32)
            ov = min(blend_px, out.shape[1] // 4, nf.shape[1] // 4)
            w_r = np.linspace(0.0, 1.0, ov, dtype=np.float32)[None, :, None]
            out = np.concatenate([out[:, :-ov, :], out[:, -ov:, :] * (1 - w_r) + nf[:, :ov, :] * w_r, nf[:, ov:, :]], axis=1)
        return np.clip(np.round(out), 0, 255).astype(np.uint8)

    def _make_strip(txt: str, seed: int, masked: bool, ink_kind: str = "iron_gall") -> np.ndarray:
        m, _ = render_stroke_text_line(
            txt, bank, scr, em_px=38, rng=np.random.default_rng(seed), fallback_banks=(alch_bank,), fallback_ttf=CARDO_FONT
        )
        bgr = _blend_on_parchment(m, seed=seed + 50, ink_kind=ink_kind, ca_bleed=True)
        # Pad slightly top/bottom so wavy Kraken polygon mask has authentic black margin wedges!
        h, w = bgr.shape[:2]
        bg_c = np.median(bgr, axis=(0, 1)).astype(np.uint8)
        pad_im = np.tile(bg_c[None, None, :], (h + 18, w + 8, 1))
        pad_im[9 : 9 + h, 4 : 4 + w] = bgr
        if masked:
            pad_im = apply_continuous_polygon_mask(pad_im, rng=np.random.default_rng(seed + 99), waviness=1.35)
        return pad_im

    cases = [
        (
            "Case 1: Mid-Line Alchemical Splice (Kraken polygon-masked host halves + rectangular synthetic patch)",
            [
                _make_strip("Nimb darzu guet", 9101, masked=True),
                _make_strip("☿ & 🜍 ʒ.ij.", 9102, masked=False),
                _make_strip("in Balneo Mariae", 9103, masked=True),
            ],
        ),
        (
            "Case 2: Prefix Symbol Splice (rectangular synthetic prefix + polygon-masked Latin host)",
            [
                _make_strip("℞ ☉ & ☽", 9201, masked=False),
                _make_strip("Condidit et sociam vitae sibi tradidit", 9202, masked=True),
            ],
        ),
        (
            "Case 3: Suffix Formula Splice (polygon-masked host + rectangular apothecary suffix)",
            [
                _make_strip("Schwiebbogen die Abnehmung und", 9301, masked=True),
                _make_strip("℞ et 🜂 ℥.j.", 9302, masked=False),
            ],
        ),
        (
            "Case 4: Cross-Folio Tone Mismatch + Mask Seam (different substrate tints + polygon masks -> harmonized)",
            [
                _make_strip("Albert Sindt betr.", 9401, masked=True),
                _make_strip("☉ et ☿", 9402, masked=False, ink_kind="dark_sepia"),
                _make_strip("Ruhn Fritz v. Bremgarten", 9419, masked=True),
            ],
        ),
    ]

    block_h = 248
    sheet_w = 1360
    sheet = np.full((len(cases) * block_h + 52, sheet_w, 3), 246, dtype=np.uint8)
    pil = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    dr.text(
        (16, 12),
        "QC 09 - Seamless Real-Line Splicing: Eliminating Kraken Black Polygon-Mask Seams (BEFORE vs. Paper-Inpaint vs. Unified Continuous Mask)",
        fill=(22, 22, 28),
        font=lbl_font,
    )

    for ci, (title, strips) in enumerate(cases):
        y0 = 46 + ci * block_h
        dr.text((16, y0), title, fill=(24, 34, 62), font=lbl_font)

        naive = _naive_concat(strips, blend_px=8)
        inpainted, _ = seamless_splice_line(strips, blend_px=12, polygon_mode="inpaint", harmonize_paper=True, rng=np.random.default_rng(9500 + ci))
        unified, _ = seamless_splice_line(strips, blend_px=12, polygon_mode="continuous_mask", harmonize_paper=True, rng=np.random.default_rng(9600 + ci))

        sub_rows = [
            ("BEFORE (Naive feather concat — black Kraken polygon mask stops abruptly at splice!)", naive, (165, 36, 36)),
            ("AFTER Mode 1 (polygon_mode='inpaint' — exterior mask inpainted with matched local parchment + grain)", inpainted, (24, 118, 52)),
            ("AFTER Mode 2 (polygon_mode='continuous_mask' — ONE unified wavy blla polygon mask, zero seam!)", unified, (28, 72, 152)),
        ]
        for si, (sub_lbl, im_bgr, col_rgb) in enumerate(sub_rows):
            sy = y0 + 22 + si * 72
            dr.text((22, sy), sub_lbl, fill=col_rgb, font=_load_lbl_font(12))
            rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
            ih, iw = rgb.shape[:2]
            sc = min(1.0, 50.0 / max(1, ih), (sheet_w - 44) / max(1, iw))
            pil.paste(
                Image.fromarray(rgb).resize((max(24, int(iw * sc)), max(16, int(ih * sc))), Image.Resampling.LANCZOS),
                (22, sy + 17),
            )

    out = out_dir / "qc_stroke_seamless_line_splice.jpg"
    pil.save(out, quality=93)
    return out


def build_qc_10_word_gaps_and_thin_letters(out_dir: Path) -> Path:
    """Visual QC of per-writer word-gap compression/variance & thin/small-letter (yod/vav/alif/i/l) shortening+fading."""
    lbl_font = _load_lbl_font(14)
    w12 = ROOT / "data/fonts/wave12"
    open_banks = load_open_stroke_banks(ROOT / "data/synth_stroke_fonts")
    by_stem = {Path(b.source_path).stem: b for b in open_banks}
    lat_bank = by_stem.get("EMSAllure") or open_banks[0]

    heb_sq_txt = "יוסי ויונתן כתבו סיפור ויומן על יין וזית"  # heavy yod (י) + vav (ו)!
    heb_cu_txt = "לכאב ראש יקח שמן זית ודבש ויין"
    ara_txt = "كتاب في الطب والادوية والاعشاب"
    lat_txt = "in illis libris vini et olei spiritus"

    # (label, mode, font_or_bank, text, scribe_key, rtl, identity)
    rows: list[tuple[str, str, Any, str, str, bool, ScribeIdentity]] = [
        (
            "1a. Hebrew Square Baseline (word_space=1.0, thin_scale=1.0, thin_faint=0.0) | 'Yossi ve-Yonatan katvu sippur ve-yoman al yayin ve-zayit'",
            "ms", w12 / "david_libre.ttf", heb_sq_txt, "hebrew_genizah_kulmus", True,
            ScribeIdentity(identity_id="h_base", habit_strength=0.0),
        ),
        (
            "1b. Hebrew Cramped Word Gaps (word_space_scale=0.24, jitter=0.35) — neighbouring words nearly touch!",
            "ms", w12 / "david_libre.ttf", heb_sq_txt, "hebrew_genizah_kulmus", True,
            ScribeIdentity(identity_id="h_cramp", habit_strength=0.0, word_space_scale=0.24, word_space_jitter=0.35),
        ),
        (
            "1c. Hebrew Wide Airy Word Gaps (word_space_scale=1.65) — sprawling note-taker spacing",
            "ms", w12 / "david_libre.ttf", heb_sq_txt, "hebrew_genizah_kulmus", True,
            ScribeIdentity(identity_id="h_wide", habit_strength=0.0, word_space_scale=1.65),
        ),
        (
            "1d. Hebrew Short & Faint Thin Letters (thin_glyph_scale=0.60, thin_glyph_faintness=0.55) — stubby light yod (י) & vav (ו)!",
            "ms", w12 / "david_libre.ttf", heb_sq_txt, "hebrew_genizah_kulmus", True,
            ScribeIdentity(identity_id="h_thin", habit_strength=0.0, thin_glyph_scale=0.60, thin_glyph_faintness=0.55),
        ),
        (
            "1e. Hebrew Hurried Student Combo (word_space=0.32, jitter=0.40, thin_scale=0.64, thin_faint=0.48)",
            "ms", w12 / "david_libre.ttf", heb_sq_txt, "hebrew_genizah_kulmus", True,
            ScribeIdentity(identity_id="h_combo", habit_strength=0.0, word_space_scale=0.32, word_space_jitter=0.40, thin_glyph_scale=0.64, thin_glyph_faintness=0.48),
        ),
        (
            "2a. Hebrew Solitreo Cursive Baseline vs. 2b. Cramped + Short/Faint yod/vav ('le-keev rosh yikach shemen zayit u-dvash')",
            "ms_pair", w12 / "solitreo.ttf", heb_cu_txt, "hebrew_solitreo_cursive", True,
            ScribeIdentity(identity_id="sol_combo", habit_strength=0.0, word_space_scale=0.30, word_space_jitter=0.35, thin_glyph_scale=0.64, thin_glyph_faintness=0.50),
        ),
        (
            "3a. Arabic Naskh Baseline vs. 3b. Cramped + Short/Faint thin strokes ('kitab fi al-tibb wa-al-adwiya wa-al-a'shab')",
            "ms_pair", w12 / "amiri.ttf", ara_txt, "arabic_naskh_qalam", True,
            ScribeIdentity(identity_id="ara_combo", habit_strength=0.0, word_space_scale=0.32, word_space_jitter=0.35, thin_glyph_scale=0.66, thin_glyph_faintness=0.50),
        ),
        (
            "4a. Latin/German Baseline (word_space=1.0, thin_scale=1.0, thin_faint=0.0) | 'in illis libris vini et olei spiritus'",
            "plotter", lat_bank, lat_txt, "latin_chancery_16c", False,
            ScribeIdentity(identity_id="l_base", habit_strength=0.0),
        ),
        (
            "4b. Latin/German Cramped Gaps + Short/Faint i/l/r/t (word_space=0.25, jitter=0.35, thin_scale=0.62, thin_faint=0.55)",
            "plotter", lat_bank, lat_txt, "latin_chancery_16c", False,
            ScribeIdentity(identity_id="l_combo", habit_strength=0.0, word_space_scale=0.25, word_space_jitter=0.35, thin_glyph_scale=0.62, thin_glyph_faintness=0.55),
        ),
    ]

    row_h = 88
    sheet_w = 1420
    sheet = np.full((len(rows) * row_h + 46, sheet_w, 3), 246, dtype=np.uint8)
    pil = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    dr.text(
        (14, 10),
        "QC 10 - Per-Writer Word-Gap Compression/Variance & Short/Faint Thin Letters (Hebrew yod/vav, Arabic alif/dots, Latin i/l/r/t)",
        fill=(22, 22, 28),
        font=lbl_font,
    )

    for idx, (label, mode, fsrc, txt, skey, is_rtl, ident) in enumerate(rows):
        y = 40 + idx * row_h
        dr.text((14, y), label, fill=(28, 28, 38), font=lbl_font)
        base_scr = SCRIPT_VIRTUAL_SCRIBES[skey].copy(
            baseline_drift_em=0.0,
            glyph_scale_jitter=0.0,
            glyph_tilt_deg=0.0,
            spatial_drift=0.0,
            stroke_slip=0.0,
            stroke_rot_deg=0.0,
            overshoot=0.0,
            tremor=0.0,
            pen_lift_prob=0.0,
            ink_depletion=0.0,
            sharp_corner_jitter=0.0,
        )

        if mode == "ms":
            if not Path(fsrc).exists():
                continue
            scr = base_scr.copy(identity=ident)
            m, _ = render_multiscript_stroke_line(txt, fsrc, scr, em_px=40, rng=np.random.default_rng(10100), rtl=is_rtl)
            bgr = _blend_on_parchment(m, seed=10200, ink_kind="iron_gall", ca_bleed=False)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ih, iw = rgb.shape[:2]
            sc = min(1.0, 58.0 / max(1, ih), (sheet_w - 28) / max(1, iw))
            pil.paste(Image.fromarray(rgb).resize((max(24, int(iw * sc)), max(16, int(ih * sc))), Image.Resampling.LANCZOS), (14, y + 20))
        elif mode == "ms_pair":
            if not Path(fsrc).exists():
                continue
            cx = 14
            for pi, id_use in enumerate((ScribeIdentity(identity_id="neutral", habit_strength=0.0), ident)):
                scr = base_scr.copy(identity=id_use)
                m, _ = render_multiscript_stroke_line(txt, fsrc, scr, em_px=38, rng=np.random.default_rng(10300 + idx), rtl=is_rtl)
                bgr = _blend_on_parchment(m, seed=10400 + pi, ink_kind="iron_gall", ca_bleed=False)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                ih, iw = rgb.shape[:2]
                sc = min(1.0, 56.0 / max(1, ih), 660.0 / max(1, iw))
                nw, nh = max(24, int(iw * sc)), max(16, int(ih * sc))
                pil.paste(Image.fromarray(rgb).resize((nw, nh), Image.Resampling.LANCZOS), (cx, y + 20))
                cx += nw + 28
        else:
            scr = base_scr.copy(identity=ident, cursive_connect=False)
            m, _ = render_stroke_text_line(txt, fsrc, scr, em_px=40, rng=np.random.default_rng(10500), fallback_ttf=CARDO_FONT)
            bgr = _blend_on_parchment(m, seed=10600, ink_kind="iron_gall", ca_bleed=False)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ih, iw = rgb.shape[:2]
            sc = min(1.0, 58.0 / max(1, ih), (sheet_w - 28) / max(1, iw))
            pil.paste(Image.fromarray(rgb).resize((max(24, int(iw * sc)), max(16, int(ih * sc))), Image.Resampling.LANCZOS), (14, y + 20))

    out = out_dir / "qc_stroke_word_gaps_thin_letters.jpg"
    pil.save(out, quality=93)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate visual QC sheets for the Vector Stroke & Virtual Quill Engine.")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "src/rediscover/ocr/synthetic/showcase")
    ap.add_argument("--only", type=str, default="", help="Optional substring filter on QC function name (e.g. '08')")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fn in (
        build_qc_01_alchemical_topologies,
        build_qc_02_scribes_and_plotter_fonts,
        build_qc_03_ttf_skeleton_vs_nudge,
        build_qc_04_real_glyph_vectorization,
        build_qc_05_cursive_trigram_joins,
        build_qc_06_fake_scribal_hands,
        build_qc_07_multiscript_atlas,
        build_qc_08_curvature_sculpting,
        build_qc_09_seamless_polygon_splice,
        build_qc_10_word_gaps_and_thin_letters,
    ):
        if args.only and args.only not in fn.__name__:
            continue
        p = fn(args.out_dir)
        print("Wrote:", p)


if __name__ == "__main__":
    main()
