"""Early Modern Rubricated Gothic Headings, Illuminated Initials & Apothecary-Symbol Synthesizer (Apache-2.0).

Clean-room commercial-safe (`Apache-2.0` + `CC-BY-4.0` real paper swatches + OFL fonts) Synth Lab generator
targeting empirical blind spots in 15c-17c German/Latin medical, herbal, alchemical, and chancery HTR:
  1. Giant & medium vermilion/cinnabar/madder-red Gothic Textura/Fraktur display headings
     (e.g. `Bappelln.`, `Spießglaß`, `Wermut`, `Aurum potabile`, `Für die Pestelentz`).
  2. Polychrome (cobalt-blue / vermilion-red / Kadelle) enlarged initial capitals sharing a baseline
     with brown/iron-gall body text, including ruled botanical glossary entries (closing `Q/X/Y/Ä/Ö/Ü` gaps).
  3. Early Modern pharmacological & alchemical formulas combining German/Latin prose, Roman numerals,
     archival marks (`§ ¶ † ¼ ½ ¾`), and BOTH OFL-font AND procedural cursive quill-drawn apothecary
     symbols (`℞`, `ʒ`, `℥`, `℈`, `℔`).
  4. Multi-hand Early New High German & Latin medical/chancery body prose with minim-rich vocabulary,
     court provenance shorthand, ink ruling lines, CA corner ink bleed, and subtle archival patina.
"""
from __future__ import annotations

import json
import math
import random
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rediscover.ocr.synthetic.archival_artifacts import (
    apply_corner_ink_bleed,
    apply_ink_droplets,
    apply_subtle_water_and_dirt_stains,
)
from rediscover.ocr.synthetic.illuminated_initials import (
    _DEFAULT_SUBSTRATE_LIB,
    _GLYPHFLOW_DIR,
    _find_font,
    _font_covers_text,
    _organic_ink_blend,
    make_substrate_canvas,
)

# Strictly commercial-safe OFL fonts in `data/synth_glyphflow_fonts/`
GOTHIC_HEADING_FONTS: tuple[str, ...] = (
    "UnifrakturCook-Bold.ttf",
    "UnifrakturMaguntia-Regular.ttf",
    "GrenzeGotisch-Regular.ttf",
    "PirataOne-Regular.ttf",
    "MedievalSharp-Regular.ttf",
    "Almendra-Bold.ttf",
)

ILLUMINATED_CAP_FONTS: tuple[str, ...] = (
    "Almendra-Bold.ttf",
    "UnifrakturCook-Bold.ttf",
    "UnifrakturMaguntia-Regular.ttf",
    "PirataOne-Regular.ttf",
    "MedievalSharp-Regular.ttf",
    "UncialAntiqua-Regular.ttf",
    "GrenzeGotisch-Regular.ttf",
    "Cardo-Bold.ttf",
)

KANZLEI_BODY_FONTS: tuple[str, ...] = (
    "Fondamento-Italic.ttf",
    "Fondamento-Regular.ttf",
    "Almendra-Italic.ttf",
    "Almendra-Regular.ttf",
    "GrenzeGotisch-Regular.ttf",
    "Cardo-Italic.ttf",
    "Cardo-Regular.ttf",
    "EBGaramond-Italic.ttf",
    "EBGaramond-Regular.ttf",
    "IMFellEnglish-Italic.ttf",
    "IMFellEnglish-Regular.ttf",
    "UnifrakturMaguntia-Regular.ttf",
    "NotoSerif-Regular.ttf",
)

APOTHECARY_FONT_CANDIDATES: tuple[str, ...] = (
    "Cardo-Regular.ttf",
    "NotoSerif-Regular.ttf",
    "Cardo-Italic.ttf",
    "Cardo-Bold.ttf",
    "EBGaramond-Regular.ttf",
    "EBGaramond-Italic.ttf",
)

APOTHECARY_SYMBOLS: tuple[str, ...] = ("℞", "ʒ", "℥", "℈", "℔")

# Historically authentic 16c German/Latin medical, herbal, mineral & alchemical vocabulary (zero eval leakage!)
_HERBAL_HEADINGS: tuple[str, ...] = (
    "Wermut.", "Salbey.", "Rautten.", "Fenchell.", "Kamillen.", "Lavendel.",
    "Queckenwurtz.", "Quendel.", "Quittenkern.", "Rosmarin.", "Baldrian.",
    "Wacholder.", "Ehrenpreiß.", "Hysop.", "Ysop.", "Alantwurtz.", "Bibernell.",
    "Tormentill.", "Diptam.", "Liebstöckel.", "Schöllkraut.", "Wegwarte.",
    "Nesselwurtz.", "Meisterwurtz.", "Engelwurtz.", "Galgant.", "Zitwer.",
    "Saffran.", "Myrrha.", "Weyrauch.", "Kampffer.", "Schwefell.", "Quecksilber.",
    "Vitriol.", "Alaun.", "Salpeter.", "Bleyweiß.", "Zinober.", "Grünspan.",
    "Ärztney Buch.", "Öl von Rosen.", "Über die Aderlaß.", "Xylobalsamum.",
    "Von dem Fieber.", "Für das Hauptweh.", "Für den Husten.", "Für die Augen.",
    "Für das Zahnweh.", "Für die Wunden.", "Für den Stein.", "Für die Gicht.",
    "Für die Gelbsucht.", "Für die Wassersucht.", "Für vergifft.", "Für den Brand.",
    "Ein gudt Salb.", "Ein köstlich Pflaster.", "Ein edel Wasser.", "Ein gut Pulver.",
    "Ein bewert Trank.", "Ein gülden Öl.", "Aqua vite.", "Quinta essentia.",
    "Oleum tartari.", "Unguentum album.", "Emplastrum nigrum.", "Syrupus rosarum.",
    "Von der Pestilentz.", "Wie man lassen soll.", "Von den Kräutern.",
    "Für geschwulst.", "Für böß geschwer.", "Für das bluten.", "Für die rür.",
)

_GLOSSARY_PAIRS: tuple[tuple[str, str], ...] = (
    ("Quendel", "Serpillum sylvestre"),
    ("Quitten", "Cydonia malum"),
    ("Quinta essentia", "Aqua ardens"),
    ("Quecksilber", "Argentum viuum"),
    ("Quentlin", "Drachma pondus"),
    ("Xylobalsamum", "Lignum balsami"),
    ("Xylocassia", "Cassia lignea"),
    ("Xyloaloes", "Lignum aloes"),
    ("Ysop kraut", "Hyssopus officinalis"),
    ("Ypericon", "Herba sancti Johannis"),
    ("Ärztney", "Medicina probata"),
    ("Äpfelblüth", "Flores malorum"),
    ("Äschengrau", "Cinis clauellatus"),
    ("Öl von Mandeln", "Oleum amygdalarum"),
    ("Öl von Rautten", "Oleum rutaceum"),
    ("Überzuckert", "Confectio dulcis"),
    ("Übelkeit", "Nausea stomachi"),
    ("Alantwurtzell", "Enula campana"),
    ("Augentrost", "Euphrasia herba"),
    ("Baldrian", "Valeriana maior"),
    ("Beifuß", "Artemisia rubra"),
    ("Bibergeil", "Castoreum verum"),
    ("Bibernell", "Pimpinella saxifraga"),
    ("Camillen", "Chamomilla vulgaris"),
    ("Coriander", "Coriandrum satiuum"),
    ("Diptamwurtz", "Dictamnus albus"),
    ("Ehrenpreiß", "Veronica mas"),
    ("Enzian", "Gentiana lutea"),
    ("Fenchelsamen", "Semen foeniculi"),
    ("Galgant", "Galanga minor"),
    ("Gamander", "Chamaedrys herba"),
    ("Hirschzungen", "Scolopendria lingua"),
    ("Holunder", "Sambucus nigra"),
    ("Ingwer", "Zingiber album"),
    ("Johannisblumen", "Flores hyperici"),
    ("Kalmus", "Acorus calamus"),
    ("Kümmel", "Carum carui"),
    ("Lavendel", "Lauandula spica"),
    ("Liebstöckel", "Leuisticum officinale"),
    ("Majoran", "Maiorana hortensis"),
    ("Melissen", "Melissa citrata"),
    ("Nachtschatten", "Solanum nigrum"),
    ("Osterlucey", "Aristolochia longa"),
    ("Poley", "Pulegium regium"),
    ("Rittersporn", "Consolida regalis"),
    ("Rosmarin", "Rosmarinus coronarius"),
    ("Salbey", "Saluia maior"),
    ("Schlüsselblumen", "Primula veris"),
    ("Tausendgülden", "Centaurium minus"),
    ("Veilchen", "Viola purpurea"),
    ("Wacholder", "Iuniperus communis"),
    ("Wermut", "Absinthium ponticum"),
    ("Zimmetrinde", "Cinnamomum acutum"),
)

_INGREDIENTS_LAT: tuple[str, ...] = (
    "radicis liquiritie", "seminis anisi", "florum rosarum", "gariofilorum",
    "piperis longi", "zedoarie", "galange", "cinnamomi electi", "croci orientalis",
    "myrrhe rubee", "thuris albi", "camphore", "aloes hepatici", "reubarbari",
    "aque rosarum", "aque vite", "aque feniculi", "aque scabiose", "olei oliuarum",
    "mellis despumati", "sacchari albi", "aceti vini", "tucie preparate",
    "coralli rubri", "margaritarum", "bolus armenicus", "terre sigillate",
    "castorei", "spicenardi", "mastichis", "squille assate", "cassie fistule",
    "senne alexandrine", "hermodactyli", "agarici albi", "turbith", "theriace",
)

_INGREDIENTS_DE: tuple[str, ...] = (
    "gebrenten wein", "rosen wasser", "fenchell wasser", "rautten wasser",
    "salbey bletter", "wermut safft", "alant wurtzell", "bibernell wurtz",
    "diptam wurtzell", "tormentill wurtz", "langen pfeffer", "guten honig",
    "weissen zucker", "starcken essig", "baumöl", "leynöl", "frisch butter",
    "alten schmer", "schwefel blumen", "gebrant hirschhorn", "gestossen myrrhen",
    "weyrauch", "kampffer", "quecksilber", "weiß wachs", "venediger saiffen",
    "quitten kern", "wacholder beer", "holunder blüth", "kamillen blumen",
    "ehrenpreiß wasser", "ysop wasser", "galgant", "zitwer", "muscatblüth",
)

_ROMAN_QTY: tuple[str, ...] = (
    "j", "ij", "iij", "iiij", "v", "vj", "vij", "viij", "ix", "x", "xij", "xv", "xx", "s", "ss",
)

_FRAC_QTY: tuple[str, ...] = ("¼", "½", "¾", "1", "2", "3", "4", "6", "8", "12")

_DE_PROSE_TEMPLATES: tuple[str, ...] = (
    "Nim {ing1} {qty1} lot vnd {ing2} {qty2} quintlin, stoß es klain zu pulver.",
    "Siede {ing1} in {ing2} bis das dritt thaile ein seudt, saige es durch ein rein tuch.",
    "Destillir {ing1} durch balneum Marie mit sanfftem fewer zwen dage vnd zwo nacht.",
    "Mische {ing1} vnd {ing2} vnder ein ander, leg es warm pflasters weis vff den schaden.",
    "Wan einer das fieber oder hauptweh hodt, so trinck er morgens {qty1} löffel voll {ing1}.",
    "Reib {ing1} vff das aller kleinst mit {ing2}, streich es abends an die augen.",
    "Das pulver genützt in warmem wein vertreibt alle vergifft vnd sterckt das hertz.",
    "Welcher ein geschwer oder wunden hodt, der wasch es mit {ing1} vnd bind {ing2} doruff.",
    "Also bereit man das köstlich wasser, behalt es wol vermacht in einem saubern glas.",
    "Darnach thu dortzu {ing1} {frac} pfundt vnd {ing2} {qty1} lot, rür es wol zusamen.",
    "§ {sec}. Für böß augen vnd tunckel gesicht: nim {ing1} vnd {ing2}, laß es ruhen.",
    "¶ Cap. {sec}: Von der krafft des {ing1}, bewert vnd offt probirt Anno {yr}.",
    "† Nota bene: Diese artzney habe ich an mir selbst versuecht, es hodt nie gefelt.",
    "Quinta essentia aus {ing1}: decoque sub alembico ceco diebus quatuor in balneo.",
    "Provenienz: Char. G. v. Schwartzberg · Dienheim · Erpach · Cap. {sec} · fol. {yr}.",
)


def _sample_ink_color(kind: str, rng: np.random.Generator) -> tuple[int, int, int]:
    """Sample physically realistic BGR pigment color for 16c archival inks."""
    if kind == "vermilion":
        # Authentic cinnabar / vermilion / madder rubrication (BGR!)
        r = int(rng.integers(148, 212))
        g = int(rng.integers(28, 68))
        b = int(rng.integers(24, 58))
        return (b, g, r)
    if kind == "cobalt":
        # Authentic azurite / ultramarine blue rubrication (BGR!)
        b = int(rng.integers(118, 172))
        g = int(rng.integers(54, 96))
        r = int(rng.integers(24, 56))
        return (b, g, r)
    if kind == "dark_sepia":
        b = int(rng.integers(24, 52))
        g = int(rng.integers(32, 62))
        r = int(rng.integers(42, 78))
        return (b, g, r)
    # Classic iron-gall dark brown/black
    b = int(rng.integers(18, 44))
    g = int(rng.integers(24, 52))
    r = int(rng.integers(30, 62))
    return (b, g, r)


def _draw_ruling_lines(canvas: np.ndarray, rng: np.random.Generator, *, add_vertical: bool = False) -> np.ndarray:
    """Draw faint historical red/brown-ink horizontal & optional vertical ledger/codex ruling lines."""
    out = canvas.copy()
    h, w = out.shape[:2]
    is_red = bool(rng.random() < 0.45)
    col = (115, 118, 178) if is_red else (142, 152, 162)
    alpha = float(rng.uniform(0.16, 0.34))
    overlay = out.copy()
    # Baseline ruling near bottom 20-28% of crop
    by = int(h * rng.uniform(0.74, 0.84))
    cv2.line(overlay, (0, by), (w, by + int(rng.integers(-2, 3))), col, 1, cv2.LINE_AA)
    if rng.random() < 0.45:
        ty = int(h * rng.uniform(0.10, 0.22))
        cv2.line(overlay, (0, ty), (w, ty + int(rng.integers(-2, 3))), col, 1, cv2.LINE_AA)
    if add_vertical:
        vx = int(rng.integers(6, max(10, int(w * 0.08))))
        cv2.line(overlay, (vx, 0), (vx + int(rng.integers(-1, 2)), h), col, 1, cv2.LINE_AA)
        if rng.random() < 0.5:
            vx2 = int(w - rng.integers(8, max(12, int(w * 0.09))))
            cv2.line(overlay, (vx2, 0), (vx2, h), col, 1, cv2.LINE_AA)
    return cv2.addWeighted(overlay, alpha, out, 1.0 - alpha, 0.0)


def _smooth_curve(pts: list[tuple[int, int]], steps_per_seg: int = 8) -> np.ndarray:
    """Subdivide control points into a smooth quill-pen stroke via Chaikin corner-cutting."""
    arr = np.array(pts, dtype=np.float32)
    for _ in range(2):
        if len(arr) < 3:
            break
        out = [arr[0]]
        for i in range(len(arr) - 1):
            p0, p1 = arr[i], arr[i + 1]
            out.append(0.75 * p0 + 0.25 * p1)
            out.append(0.25 * p0 + 0.75 * p1)
        out.append(arr[-1])
        arr = np.array(out, dtype=np.float32)
    return np.round(arr).astype(np.int32).reshape(-1, 1, 2)


def _draw_handwritten_apothecary_glyph(
    ch: str,
    target_h: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Procedurally draw authentic 16c calligraphic quill-drawn apothecary symbol masks (`℞ ʒ ℥ ℈ ℔`).

    Returns a uint8 alpha mask `(H, W)` matching body-text quill stroke weight and subtle italic ductus.
    """
    h = max(24, int(target_h))
    w_ratio = rng.uniform(0.68, 0.86) if ch in ("℞", "℔") else rng.uniform(0.54, 0.72)
    w = max(18, int(round(h * w_ratio)))
    mask = np.zeros((h, w), dtype=np.uint8)
    t_thick = max(2, int(round(h * rng.uniform(0.044, 0.064))))
    t_thin = max(1, int(round(t_thick * 0.62)))
    jitter = lambda v, s=0.03: int(np.clip(round(v + rng.normal(0.0, h * s)), 2, h - 3))
    jx = lambda v, s=0.03: int(np.clip(round(v + rng.normal(0.0, w * s)), 2, w - 3))

    def _poly(pts: list[tuple[int, int]], thick: int) -> None:
        cv2.polylines(mask, [_smooth_curve(pts)], False, 240, thickness=thick, lineType=cv2.LINE_AA)

    if ch == "℞":
        x_stem = jx(w * 0.25)
        _poly([(x_stem, jitter(h * 0.14)), (jx(w * 0.22), jitter(h * 0.84))], t_thick)
        _poly([(jx(w * 0.12), jitter(h * 0.17)), (x_stem, jitter(h * 0.14)), (jx(w * 0.56), jitter(h * 0.14))], t_thin)
        _poly([
            (x_stem, jitter(h * 0.16)),
            (jx(w * 0.62), jitter(h * 0.18)),
            (jx(w * 0.66), jitter(h * 0.34)),
            (jx(w * 0.52), jitter(h * 0.48)),
            (x_stem, jitter(h * 0.50)),
        ], t_thick)
        _poly([(jx(w * 0.34), jitter(h * 0.49)), (jx(w * 0.58), jitter(h * 0.66)), (jx(w * 0.82), jitter(h * 0.86))], t_thick)
        _poly([
            (jx(w * 0.48), jitter(h * 0.84)),
            (jx(w * 0.68), jitter(h * 0.68)),
            (jx(w * 0.88), jitter(h * 0.56)),
        ], t_thin)

    elif ch == "ʒ":
        _poly([
            (jx(w * 0.18), jitter(h * 0.26)),
            (jx(w * 0.68), jitter(h * 0.20)),
            (jx(w * 0.30), jitter(h * 0.44)),
            (jx(w * 0.76), jitter(h * 0.54)),
            (jx(w * 0.74), jitter(h * 0.74)),
            (jx(w * 0.44), jitter(h * 0.88)),
            (jx(w * 0.18), jitter(h * 0.82)),
        ], t_thick)

    elif ch == "℥":
        _poly([
            (jx(w * 0.20), jitter(h * 0.15)),
            (jx(w * 0.66), jitter(h * 0.12)),
            (jx(w * 0.28), jitter(h * 0.30)),
            (jx(w * 0.70), jitter(h * 0.36)),
            (jx(w * 0.32), jitter(h * 0.52)),
            (jx(w * 0.78), jitter(h * 0.64)),
            (jx(w * 0.72), jitter(h * 0.82)),
            (jx(w * 0.42), jitter(h * 0.91)),
            (jx(w * 0.18), jitter(h * 0.86)),
        ], t_thick)

    elif ch == "℈":
        _poly([
            (jx(w * 0.76), jitter(h * 0.22)),
            (jx(w * 0.42), jitter(h * 0.18)),
            (jx(w * 0.22), jitter(h * 0.34)),
            (jx(w * 0.36), jitter(h * 0.50)),
            (jx(w * 0.70), jitter(h * 0.48)),
        ], t_thick)
        _poly([
            (jx(w * 0.36), jitter(h * 0.50)),
            (jx(w * 0.20), jitter(h * 0.68)),
            (jx(w * 0.44), jitter(h * 0.84)),
            (jx(w * 0.78), jitter(h * 0.78)),
        ], t_thick)
        _poly([(jx(w * 0.36), jitter(h * 0.50)), (jx(w * 0.74), jitter(h * 0.50))], t_thin)

    elif ch == "℔":
        _poly([
            (jx(w * 0.24), jitter(h * 0.14)),
            (jx(w * 0.20), jitter(h * 0.78)),
            (jx(w * 0.38), jitter(h * 0.82)),
        ], t_thick)
        _poly([
            (jx(w * 0.50), jitter(h * 0.16)),
            (jx(w * 0.48), jitter(h * 0.80)),
            (jx(w * 0.74), jitter(h * 0.78)),
            (jx(w * 0.78), jitter(h * 0.56)),
            (jx(w * 0.50), jitter(h * 0.52)),
        ], t_thick)
        _poly([
            (jx(w * 0.10), jitter(h * 0.34)),
            (jx(w * 0.86), jitter(h * 0.30)),
        ], t_thin)

    shear = float(rng.uniform(-0.18, 0.04))
    M = np.array([[1.0, shear, -shear * h * 0.5], [0.0, 1.0, 0.0]], dtype=np.float32)
    mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    return mask


def _apply_optional_archival_patina(
    img_bgr: np.ndarray,
    rng: np.random.Generator,
    seed: int,
) -> np.ndarray:
    """Apply subtle, physically grounded archival quirks (CA corner bleed, micro-droplets, mild stain)."""
    out = img_bgr
    if rng.random() < 0.45:
        out, _ = apply_corner_ink_bleed(
            out,
            steps=int(rng.integers(1, 3)),
            bleed_strength=float(rng.uniform(0.25, 0.52)),
            seed=seed + 11,
        )
    if rng.random() < 0.20:
        out, _ = apply_ink_droplets(
            out,
            n_droplets=int(rng.integers(1, 4)),
            n_blots=0,
            seed=seed + 23,
        )
    if rng.random() < 0.22:
        out, _ = apply_subtle_water_and_dirt_stains(
            out,
            n_stains=1,
            strength=float(rng.uniform(0.14, 0.28)),
            foxing_specks=int(rng.integers(2, 8)),
            seed=seed + 37,
        )
    return out


def _render_text_with_apothecary_fallback(
    text: str,
    body_font: ImageFont.FreeTypeFont,
    sym_font: ImageFont.FreeTypeFont,
    rng: np.random.Generator,
    *,
    handwritten_sym_prob: float = 0.55,
) -> tuple[np.ndarray, int]:
    """Render a line into a tight uint8 mask, substituting OFL or procedural handwritten apothecary glyphs."""
    probe = ImageDraw.Draw(Image.new("L", (16, 16), 0))
    ascent, descent = body_font.getmetrics()
    line_h = max(32, ascent + descent + 16)
    # Estimate generous canvas width
    est_w = max(120, int(probe.textlength(text, font=body_font) * 1.45) + 80)
    mask = np.zeros((line_h + 24, est_w), dtype=np.uint8)
    pil_mask = Image.fromarray(mask)
    draw = ImageDraw.Draw(pil_mask)

    base_y = 12 + ascent
    cur_x = 16.0
    for ch in text:
        if ch in APOTHECARY_SYMBOLS:
            if rng.random() < handwritten_sym_prob:
                gmask = _draw_handwritten_apothecary_glyph(ch, int(round((ascent + descent) * rng.uniform(0.95, 1.18))), rng)
                gh, gw = gmask.shape[:2]
                gy0 = max(0, min(mask.shape[0] - gh, int(base_y - gh * 0.76)))
                gx0 = int(round(cur_x))
                if gx0 + gw < mask.shape[1] - 4:
                    # Paste onto pil_mask via numpy max
                    arr = np.array(pil_mask, dtype=np.uint8)
                    arr[gy0:gy0 + gh, gx0:gx0 + gw] = np.maximum(arr[gy0:gy0 + gh, gx0:gx0 + gw], gmask)
                    pil_mask = Image.fromarray(arr)
                    draw = ImageDraw.Draw(pil_mask)
                cur_x += gw + float(rng.uniform(1.5, 4.5))
                continue
            else:
                f_use = sym_font
        else:
            f_use = body_font if _font_covers_text(body_font, ch) else sym_font

        y_jit = int(round(rng.normal(0.0, 0.55)))
        f_asc, _ = f_use.getmetrics()
        draw.text((cur_x, base_y - f_asc + y_jit), ch, font=f_use, fill=255)
        adv = probe.textlength(ch, font=f_use)
        cur_x += max(2.0, adv + float(rng.uniform(-0.3, 0.6)))

    arr = np.array(pil_mask, dtype=np.uint8)
    ys, xs = np.where(arr > 10)
    if len(xs) == 0:
        return arr[:, :120], base_y
    x1 = min(arr.shape[1], int(xs.max()) + 20)
    y0 = max(0, int(ys.min()) - 8)
    y1 = min(arr.shape[0], int(ys.max()) + 10)
    return arr[y0:y1, :x1], max(8, base_y - y0)


def synthesize_rubric_heading_line(
    text: str,
    *,
    seed: int = 42,
    use_real_swatches: bool = True,
    substrate_library_dir: Path | None = _DEFAULT_SUBSTRATE_LIB,
) -> dict[str, Any]:
    """Synthesize a giant or medium vermilion/madder-red Gothic Textura/Fraktur display heading line."""
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    # Mix giant display headings (48-76 px, like `Bappelln.`/`Spießglaß`) and medium rubric subheadings (32-48 px)
    is_giant = bool(rng.random() < 0.62)
    font_px = int(rng.integers(50, 76) if is_giant else rng.integers(34, 50))
    fonts = list(GOTHIC_HEADING_FONTS)
    py_rng.shuffle(fonts)
    font = _find_font(fonts, font_px, required_chars=text)

    probe = ImageDraw.Draw(Image.new("L", (16, 16), 0))
    bb = probe.textbbox((0, 0), text, font=font)
    tw, th = max(32, bb[2] - bb[0]), max(24, bb[3] - bb[1])

    pad_x_l = int(rng.integers(18, 56))
    pad_x_r = int(rng.integers(18, 56))
    # Simulate both generous padding and tight BLLA polygonizer vertical framing on giant headings
    pad_y_t = int(rng.integers(6, 22))
    pad_y_b = int(rng.integers(6, 22))
    w = min(1024, tw + pad_x_l + pad_x_r)
    h = max(48, th + pad_y_t + pad_y_b)

    canvas, sub_src = make_substrate_canvas(
        h, w, style="rubric_lombardic", seed=seed,
        use_real_swatches=use_real_swatches, substrate_library_dir=substrate_library_dir,
    )
    if rng.random() < 0.55:
        canvas = _draw_ruling_lines(canvas, rng, add_vertical=False)

    mask_im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask_im).text((pad_x_l - bb[0], pad_y_t - bb[1]), text, font=font, fill=255)
    mask = np.array(mask_im, dtype=np.uint8)

    # Slight boldening / broad-nib quill thickening on giant display headings
    if is_giant and rng.random() < 0.55:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)))

    ink_kind = "vermilion" if rng.random() < 0.86 else "dark_sepia"
    ink_bgr = _sample_ink_color(ink_kind, rng)
    img = _organic_ink_blend(
        canvas, mask, ink_bgr, rng,
        wobble_px=float(rng.uniform(0.55, 1.15)),
        ink_density=float(rng.uniform(0.84, 0.96)),
    )
    img = _apply_optional_archival_patina(img, rng, seed)
    return {"image": img, "text": unicodedata.normalize("NFC", text), "template": "rubric_heading", "substrate": sub_src}


def synthesize_rubric_initial_line(
    text: str,
    *,
    seed: int = 42,
    use_real_swatches: bool = True,
    substrate_library_dir: Path | None = _DEFAULT_SUBSTRATE_LIB,
) -> dict[str, Any]:
    """Synthesize a line opening with an enlarged cobalt-blue / vermilion-red / Kadelle initial capital."""
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    clean = unicodedata.normalize("NFC", text.strip())
    init_ch = clean[0]
    rest = clean[1:]

    body_px = int(rng.integers(28, 40))
    cap_px = int(round(body_px * float(rng.uniform(1.38, 1.85))))

    cap_cands = list(ILLUMINATED_CAP_FONTS)
    body_cands = list(KANZLEI_BODY_FONTS)
    py_rng.shuffle(cap_cands)
    py_rng.shuffle(body_cands)
    cap_font = _find_font(cap_cands, cap_px, required_chars=init_ch)
    body_font = _find_font(body_cands, body_px, required_chars=rest)

    probe = ImageDraw.Draw(Image.new("L", (16, 16), 0))
    cb = probe.textbbox((0, 0), init_ch, font=cap_font)
    rb = probe.textbbox((0, 0), rest, font=body_font) if rest else (0, 0, 0, body_px)
    cw, ch_px = max(18, cb[2] - cb[0]), max(24, cb[3] - cb[1])
    rw, rh_px = max(12, rb[2] - rb[0]), max(18, rb[3] - rb[1])

    pad_l = int(rng.integers(18, 42))
    pad_r = int(rng.integers(18, 44))
    gap = int(rng.integers(-1, 3))
    w = min(1024, pad_l + cw + max(0, gap) + rw + pad_r)
    h = max(56, max(ch_px, rh_px) + int(rng.integers(20, 34)))

    canvas, sub_src = make_substrate_canvas(
        h, w, style="rubric_lombardic", seed=seed,
        use_real_swatches=use_real_swatches, substrate_library_dir=substrate_library_dir,
    )
    if rng.random() < 0.70:
        canvas = _draw_ruling_lines(canvas, rng, add_vertical=bool(rng.random() < 0.65))

    # Align both capital & body onto a shared baseline!
    baseline_y = int(h * 0.74)
    cap_asc, _ = cap_font.getmetrics()
    body_asc, _ = body_font.getmetrics()

    cap_im = Image.new("L", (w, h), 0)
    cap_y = max(4, baseline_y - cap_asc + int(rng.integers(-3, 4)))
    ImageDraw.Draw(cap_im).text((pad_l - cb[0], cap_y), init_ch, font=cap_font, fill=255)
    cap_mask = np.array(cap_im, dtype=np.uint8)

    # Optional delicate contrasting penwork flourish around the capital (like cpg261 botanical glossary!)
    flourish_mask = np.zeros((h, w), dtype=np.uint8)
    if rng.random() < 0.55:
        cx, cy = pad_l + cw // 2, max(10, cap_y + ch_px // 2)
        cv2.ellipse(
            flourish_mask,
            (max(8, pad_l - 4), cy),
            (max(6, cw // 3), max(8, ch_px // 2)),
            float(rng.uniform(-18, 18)),
            80, 280, 175, 1, cv2.LINE_AA,
        )

    body_im = Image.new("L", (w, h), 0)
    body_x = pad_l + cw + gap - rb[0]
    body_y = max(4, baseline_y - body_asc)
    if rest:
        ImageDraw.Draw(body_im).text((body_x, body_y), rest, font=body_font, fill=255)
    body_mask = np.array(body_im, dtype=np.uint8)

    # Color palette: 42% cobalt blue cap, 42% vermilion red cap, 16% ornate dark sepia cap
    roll = float(rng.random())
    if roll < 0.42:
        cap_col = _sample_ink_color("cobalt", rng)
        fl_col = _sample_ink_color("vermilion", rng)
    elif roll < 0.84:
        cap_col = _sample_ink_color("vermilion", rng)
        fl_col = _sample_ink_color("cobalt", rng)
    else:
        cap_col = _sample_ink_color("dark_sepia", rng)
        fl_col = _sample_ink_color("vermilion", rng)

    body_kind = "vermilion" if (roll >= 0.42 and roll < 0.60) else "iron_gall"
    body_col = _sample_ink_color(body_kind, rng)

    img = canvas
    if flourish_mask.max() > 0:
        img = _organic_ink_blend(img, flourish_mask, fl_col, rng, wobble_px=0.45, ink_density=0.65)
    img = _organic_ink_blend(img, cap_mask, cap_col, rng, wobble_px=0.70, ink_density=0.92)
    img = _organic_ink_blend(img, body_mask, body_col, rng, wobble_px=0.65, ink_density=0.90)
    img = _apply_optional_archival_patina(img, rng, seed)
    return {"image": img, "text": clean, "template": "rubric_initial", "substrate": sub_src}


def synthesize_apothecary_formula_line(
    text: str,
    *,
    seed: int = 42,
    use_real_swatches: bool = True,
    substrate_library_dir: Path | None = _DEFAULT_SUBSTRATE_LIB,
) -> dict[str, Any]:
    """Synthesize a 16c pharmacological/alchemical line with OFL + quill-drawn apothecary symbols (`℞ ʒ ℥ ℈ ℔`)."""
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    clean = unicodedata.normalize("NFC", text.strip())

    body_px = int(rng.integers(26, 38))
    body_cands = list(KANZLEI_BODY_FONTS)
    sym_cands = list(APOTHECARY_FONT_CANDIDATES)
    py_rng.shuffle(body_cands)
    py_rng.shuffle(sym_cands)
    body_font = _find_font(body_cands, body_px)
    sym_font = _find_font(sym_cands, body_px, required_chars="℞ʒ℥℈℔")

    # Auto-shrink slightly if line exceeds 980px so we never clip characters!
    mask, _ = _render_text_with_apothecary_fallback(clean, body_font, sym_font, rng, handwritten_sym_prob=0.58)
    while mask.shape[1] > 980 and body_px > 20:
        body_px -= 3
        body_font = _find_font(body_cands, body_px)
        sym_font = _find_font(sym_cands, body_px, required_chars="℞ʒ℥℈℔")
        mask, _ = _render_text_with_apothecary_fallback(clean, body_font, sym_font, rng, handwritten_sym_prob=0.58)

    mh, mw = mask.shape[:2]
    pad_t = int(rng.integers(6, 16))
    pad_b = int(rng.integers(6, 16))
    pad_l = int(rng.integers(10, 24))
    pad_r = int(rng.integers(10, 24))
    w = min(1024, mw + pad_l + pad_r)
    h = max(44, mh + pad_t + pad_b)

    canvas, sub_src = make_substrate_canvas(
        h, w, style="kadelle_kanzlei", seed=seed,
        use_real_swatches=use_real_swatches, substrate_library_dir=substrate_library_dir,
    )
    if rng.random() < 0.60:
        canvas = _draw_ruling_lines(canvas, rng, add_vertical=False)

    full_mask = np.zeros((h, w), dtype=np.uint8)
    cw = min(mw, w - pad_l)
    ch = min(mh, h - pad_t)
    full_mask[pad_t:pad_t + ch, pad_l:pad_l + cw] = mask[:ch, :cw]

    ink_kind = "vermilion" if rng.random() < 0.12 else ("dark_sepia" if rng.random() < 0.50 else "iron_gall")
    img = _organic_ink_blend(
        canvas, full_mask, _sample_ink_color(ink_kind, rng), rng,
        wobble_px=float(rng.uniform(0.55, 0.95)),
        ink_density=float(rng.uniform(0.84, 0.94)),
    )
    img = _apply_optional_archival_patina(img, rng, seed)
    return {"image": img, "text": clean, "template": "apothecary_formula", "substrate": sub_src}


def _build_corpus_texts(n_total: int, seed: int = 42) -> list[tuple[str, str]]:
    """Deterministically generate balanced `(template_kind, text)` pairs covering ALL gap characters & styles."""
    rng = random.Random(seed)
    items: list[tuple[str, str]] = []

    n_headings = int(round(n_total * 0.23))
    n_initials = int(round(n_total * 0.25))
    n_apoth = int(round(n_total * 0.31))
    n_prose = max(0, n_total - n_headings - n_initials - n_apoth)

    # 1. Rubricated Gothic headings (including every uppercase letter A-Z Ä Ö Ü!)
    for i in range(n_headings):
        if i < len(_HERBAL_HEADINGS) * 2:
            txt = _HERBAL_HEADINGS[i % len(_HERBAL_HEADINGS)]
        else:
            kind = rng.choice(["herb", "remedy", "latin", "chapter"])
            if kind == "herb":
                txt = rng.choice(_GLOSSARY_PAIRS)[0] + rng.choice([".", "", ":"])
            elif kind == "remedy":
                txt = f"Für {rng.choice(['das Haupt', 'die Augen', 'den Husten', 'das Fieber', 'die Pestilentz', 'den Stein', 'böß Geschwer', 'vergifft', 'das Zahnweh'])}"
            elif kind == "latin":
                txt = rng.choice(["Aurum potabile", "Aqua vite", "Quinta essentia", "Oleum rosarum", "Unguentum album", "Pulvis mirabilis", "Emplastrum optimum", "Xylobalsamum", "Elixir vite"])
            else:
                txt = f"Cap. {rng.choice(['I', 'IV', 'IX', 'XII', 'XVI', 'XXIV', 'XLII'])} · {rng.choice(['Ärztney', 'Öl', 'Über die Wunden', 'Quidten', 'Ysop'])}"
        items.append(("rubric_heading", txt))

    # 2. Blue/Red Rubricated & Illuminated Initial lines (saturating Q, X, Y, Ä, Ö, Ü + all A-Z)
    rare_init_pool = [p for p in _GLOSSARY_PAIRS if p[0][0] in "QXYÄÖÜ"]
    for i in range(n_initials):
        if i % 3 == 0:
            de_t, lat_t = rng.choice(rare_init_pool)
        else:
            de_t, lat_t = rng.choice(_GLOSSARY_PAIRS)
        fmt = rng.choice(["de_only", "lat_only", "pair", "recipe_open"])
        if fmt == "de_only":
            txt = de_t
        elif fmt == "lat_only":
            txt = lat_t
        elif fmt == "pair":
            txt = f"{de_t} — {lat_t}" if rng.random() < 0.3 else f"{de_t} · {lat_t}"
        else:
            txt = f"{de_t} gestossen mit {rng.choice(_INGREDIENTS_DE)} ist gar gudt."
        items.append(("rubric_initial", txt))

    # 3. Apothecary formulas & weights (guarantees heavy coverage of ℞, ʒ, ℥, ℈, ℔, q, Q, ¼, ½, ¾, §, ¶, †)
    apoth_patterns = [
        lambda: f"℞ {rng.choice(_INGREDIENTS_LAT)} ʒ {rng.choice(_ROMAN_QTY)}, {rng.choice(_INGREDIENTS_LAT)} ℥ {rng.choice(_ROMAN_QTY)} ana ℈ {rng.choice(_ROMAN_QTY)}",
        lambda: f"Postea ℞ {rng.choice(_INGREDIENTS_LAT)} ʒ {rng.choice(_ROMAN_QTY)} et {rng.choice(_INGREDIENTS_LAT)} ana ʒ s",
        lambda: f"℞ {rng.choice(_INGREDIENTS_LAT)} ℔ {rng.choice(_FRAC_QTY)}, {rng.choice(_INGREDIENTS_LAT)} ℥ {rng.choice(_ROMAN_QTY)}, misce.",
        lambda: f"Nim {rng.choice(_INGREDIENTS_DE)} ℥ {rng.choice(_ROMAN_QTY)} vnd {rng.choice(_INGREDIENTS_DE)} ʒ {rng.choice(_ROMAN_QTY)}, ℈ {rng.choice(_ROMAN_QTY)}.",
        lambda: f"℞ aque vite ℔ {rng.choice(_FRAC_QTY)}, {rng.choice(_INGREDIENTS_LAT)} ʒ {rng.choice(_ROMAN_QTY)}, decoque in balneo.",
        lambda: f"Quinta essentia: ℞ {rng.choice(_INGREDIENTS_LAT)} ℈ {rng.choice(_ROMAN_QTY)}, {rng.choice(_INGREDIENTS_LAT)} ℥ {rng.choice(_ROMAN_QTY)}, ℔ {rng.choice(_FRAC_QTY)}.",
        lambda: f"Dos. ʒ {rng.choice(_ROMAN_QTY)} vel ℈ {rng.choice(_ROMAN_QTY)} in aqua rosarum; ℞ {rng.choice(_INGREDIENTS_LAT)} ℥ {rng.choice(_FRAC_QTY)}.",
        lambda: f"§ {rng.randint(1, 48)} · ℞ {rng.choice(_INGREDIENTS_DE)} {rng.choice(_FRAC_QTY)} lot, ʒ {rng.choice(_ROMAN_QTY)}, ℥ {rng.choice(_ROMAN_QTY)}, ℔ {rng.choice(_ROMAN_QTY)}.",
    ]
    for i in range(n_apoth):
        txt = apoth_patterns[i % len(apoth_patterns)]()
        items.append(("apothecary_formula", txt))

    # 4. Medical/chancery body prose with minim-rich German/Latin + archival symbols
    for i in range(n_prose):
        tmpl = _DE_PROSE_TEMPLATES[i % len(_DE_PROSE_TEMPLATES)]
        txt = tmpl.format(
            ing1=rng.choice(_INGREDIENTS_DE),
            ing2=rng.choice(_INGREDIENTS_DE),
            qty1=rng.choice(_ROMAN_QTY[:-2]),
            qty2=rng.choice(_ROMAN_QTY[:-2]),
            frac=rng.choice(["¼", "½", "¾"]),
            sec=rng.randint(1, 99),
            yr=rng.randint(1526, 1598),
        )
        items.append(("apothecary_formula", txt))

    rng.shuffle(items)
    return items


def build_kanzlei_rubric_apothecary_dataset(
    out_dir: Path,
    *,
    n_lines: int = 2600,
    seed: int = 1526,
    use_real_swatches: bool = True,
    substrate_library_dir: Path | None = _DEFAULT_SUBSTRATE_LIB,
) -> dict[str, Any]:
    """Generate a deterministic commercial-safe synthetic line dataset + visual QC contact sheet."""
    out_dir = Path(out_dir)
    lines_dir = out_dir / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)

    spec_items = _build_corpus_texts(n_lines, seed=seed)
    qc_buckets: dict[str, list[tuple[np.ndarray, str]]] = {
        "rubric_heading": [],
        "rubric_initial": [],
        "apothecary_formula": [],
    }
    char_counts: Counter[str] = Counter()
    template_counts: Counter[str] = Counter()
    manifest_paths: list[str] = []

    for idx, (kind, text) in enumerate(spec_items):
        s_i = seed * 100 + idx
        if kind == "rubric_heading":
            res = synthesize_rubric_heading_line(
                text, seed=s_i, use_real_swatches=use_real_swatches, substrate_library_dir=substrate_library_dir
            )
        elif kind == "rubric_initial":
            res = synthesize_rubric_initial_line(
                text, seed=s_i, use_real_swatches=use_real_swatches, substrate_library_dir=substrate_library_dir
            )
        else:
            res = synthesize_apothecary_formula_line(
                text, seed=s_i, use_real_swatches=use_real_swatches, substrate_library_dir=substrate_library_dir
            )

        img = res["image"]
        gt = res["text"]
        stem = f"kra_{idx:05d}_{kind[:4]}"
        img_p = lines_dir / f"{stem}.jpg"
        cv2.imwrite(str(img_p), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        img_p.with_suffix(".gt.txt").write_text(gt + "\n", encoding="utf-8")
        manifest_paths.append(str(img_p))
        char_counts.update(gt)
        template_counts[kind] += 1

        if len(qc_buckets[kind]) < 8:
            qc_buckets[kind].append((img, gt))

    # Render visual QC contact sheet
    qc_path = out_dir / "qc_rubric_apothecary.jpg"
    _save_qc_sheet(qc_buckets, qc_path)

    summary = {
        "n_lines": len(manifest_paths),
        "seed": seed,
        "license": "CC-BY-4.0 (real CC-BY paper swatches + OFL fonts + Apache-2.0 generator)",
        "template_counts": dict(template_counts),
        "qc_sheet": str(qc_path),
        "gap_char_counts": {
            ch: int(char_counts[ch])
            for ch in ("℞", "ʒ", "℥", "℈", "℔", "Q", "q", "X", "Y", "Ä", "Ö", "Ü", "§", "¶", "†", "¼", "½", "¾", "ß")
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _save_qc_sheet(buckets: dict[str, list[tuple[np.ndarray, str]]], out_path: Path) -> None:
    """Build a crisp readable visual QC contact sheet showing each template family + exact GT."""
    sheet_w = 1280
    rows: list[np.ndarray] = []
    titles = {
        "rubric_heading": "1. Red Gothic Textura / Fraktur Display Headings",
        "rubric_initial": "2. Blue / Red Rubricated & Illuminated Initials (Botanical / Medical)",
        "apothecary_formula": "3. Apothecary Symbols (℞ ʒ ℥ ℈ ℔) & Early Modern Medical Prose",
    }
    for key in ("rubric_heading", "rubric_initial", "apothecary_formula"):
        banner = np.full((38, sheet_w, 3), (34, 40, 52), dtype=np.uint8)
        cv2.putText(banner, titles[key], (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 244, 250), 2, cv2.LINE_AA)
        rows.append(banner)
        for img, gt in buckets.get(key, []):
            ih, iw = img.shape[:2]
            max_w = 900
            if iw > max_w:
                scale = max_w / float(iw)
                vis = cv2.resize(img, (max_w, max(24, int(round(ih * scale)))), interpolation=cv2.INTER_AREA)
            else:
                vis = img
            vh, vw = vis.shape[:2]
            row_h = max(46, vh + 12)
            strip = np.full((row_h, sheet_w, 3), (246, 245, 242), dtype=np.uint8)
            strip[6:6 + vh, 10:10 + vw] = vis
            # Put ASCII-safe GT preview on right using PIL so Unicode ℞ ʒ ℥ ℈ ℔ Ä Ö Ü render cleanly!
            pil_s = Image.fromarray(cv2.cvtColor(strip, cv2.COLOR_BGR2RGB))
            fnt = _find_font(["Cardo-Regular.ttf", "NotoSerif-Regular.ttf", "arial.ttf"], 16, required_chars=gt)
            ImageDraw.Draw(pil_s).text((924, max(8, (row_h - 20) // 2)), gt[:48], font=fnt, fill=(35, 42, 54))
            rows.append(cv2.cvtColor(np.array(pil_s), cv2.COLOR_RGB2BGR))
    sheet = np.vstack(rows) if rows else np.zeros((120, sheet_w, 3), dtype=np.uint8)
    cv2.imwrite(str(out_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
