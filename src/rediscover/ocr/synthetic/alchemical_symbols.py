"""Early Modern Alchemical, Planetary, Element & Apothecary Symbol Synthesizer (Apache-2.0).

Clean-room, 100% commercial-safe (`Apache-2.0` + `CC-BY-4.0` real paper swatches + `OFL-1.1` fonts including
`NotoSansSymbols2-Regular.ttf`) Synth Lab generator closing the empirical 0% planetary/alchemical symbol
recall gap discovered on Landgrave Moritz of Hesse-Kassel's *Alchemica* (`2°/4°/8° Ms. chem. et alchem.`):

  - Planetary metals & weekdays: `☉` (gold/Sol), `☽` (silver/Luna), `☾`, `☿` (mercury), `♀` (copper/Venus),
    `♂` (iron/Mars), `♃` (tin/Jupiter), `♄` (lead/Saturn), `♁` (antimony), `♉` (Taurus).
  - Four elements: `🜁` (air), `🜂` (fire Δ), `🜃` (earth), `🜄` (water ∇).
  - Reagents & substances: `🜍` (sulfur), `🜔` (salt), `🜕` (nitre/saltpeter), `🜖` (vitriol),
    `🜗` (aqua fortis), `🜊` (vinegar/acetum), `🝆` (oil/oleum), `✶` (sal ammoniac).
  - Apothecary weights & recipe marks: `℞`, `℔`, `℥`, `ʒ`, `℈`, `¼`, `½`, `¾`, `§`, `¶`, `†`.

Every target glyph is rendered via BOTH:
  1. Procedural calligraphic quill-pen strokes (Chaikin-smoothed polylines, natural iron-gall width
     variation, cursive italic shear, authentic 16c-17c hand variants like open-loop `☿`, crossed-circle
     `🜔`/`🜖`, dotted cross `🜊`, triangle-on-cross `🜍`, three-orb `🝆`), AND
  2. `NotoSansSymbols2-Regular.ttf` (`OFL-1.1`) blended seamlessly into body text with matching stroke
     weight, baseline alignment, organic ink-on-parchment blending, and subtle archival patina.
"""
from __future__ import annotations

import json
import math
import random
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rediscover.ocr.synthetic.alchemical_strokes import (
    ALL_STROKE_SYMBOLS,
    build_alchemical_stroke_bank,
    render_alchemical_symbol_mask,
)
from rediscover.ocr.synthetic.archival_artifacts import (
    apply_corner_ink_bleed,
    apply_ink_droplets,
    apply_subtle_water_and_dirt_stains,
)
from rediscover.ocr.synthetic.illuminated_initials import (
    _DEFAULT_SUBSTRATE_LIB,
    _GLYPHFLOW_DIR,
    _find_font,
    _organic_ink_blend,
    make_substrate_canvas,
)
from rediscover.ocr.synthetic.rubric_apothecary import (
    APOTHECARY_FONT_CANDIDATES,
    APOTHECARY_SYMBOLS,
    KANZLEI_BODY_FONTS,
    _draw_handwritten_apothecary_glyph,
    _draw_ruling_lines,
    _sample_ink_color,
    _smooth_curve,
)
from rediscover.ocr.synthetic.stroke_engine import (
    _DEFAULT_STROKE_FONT_DIR,
    StrokeFontBank,
    VirtualScribe,
    load_open_stroke_banks,
    render_nudged_ttf_line,
    render_stroke_text_line,
    sample_virtual_scribe,
    vectorize_allograph_bank,
    vectorize_glyph_directory,
)

# All 45 empirically Kassel-verified alchemical, planetary, element, reagent, apparatus, zodiac & apothecary glyphs
ALCHEMICAL_SYMBOLS: tuple[str, ...] = (
    # Planetary metals & antimony / quicklime (10)
    "☉", "☽", "☾", "☿", "♀", "♂", "♃", "♄", "♁", "🝁",
    # Four elements (4)
    "🜁", "🜂", "🜃", "🜄",
    # Reagents, salts, minerals & crucible (14 — verified across 5 Kassel Chemische Zeichen tables!)
    "🜍", "🜔", "🜕", "🜖", "🜗", "🜊", "🝆", "✶", "🜿", "🜺", "🜓", "🜞", "🜸", "🜮",
    # Apparatus & operations (5)
    "🝉", "🝊", "🝤", "🝮", "🝯",
    # Zodiac / alchemical operations (7 — Libra/Sublimation & Aquarius/Water appear in 3-4/5 Kassel tables!)
    "♈", "♉", "♋", "♌", "♎", "♑", "♒",
)
ALL_TARGET_SYMBOLS: tuple[str, ...] = ALCHEMICAL_SYMBOLS + APOTHECARY_SYMBOLS

# Empirically core Early Modern alchemical/apothecary workhorse symbols (22) vs rarer/lookalike marks (23).
# Weighting core symbols (~80%) while maintaining a clean coverage floor on secondary marks prevents
# lookalike cannibalization (e.g. rare 🜗 Aqua Fortis stealing 🜄 Water, or 🜁 Air stealing 🜂 Fire).
CORE_ALCHEMICAL_SYMBOLS: tuple[str, ...] = (
    "☉", "☽", "☾", "☿", "♀", "♂", "♃", "♄", "♁",
    "🜂", "🜄",
    "🜍", "🜔", "🜕", "🜖", "🜊", "🝆",
    "℞", "ʒ", "℥", "℈", "℔",
)
SECONDARY_ALCHEMICAL_SYMBOLS: tuple[str, ...] = tuple(
    s for s in ALL_TARGET_SYMBOLS if s not in CORE_ALCHEMICAL_SYMBOLS
)
_CORE_SET: frozenset[str] = frozenset(CORE_ALCHEMICAL_SYMBOLS)

# Strictly OFL-1.1 cursive & humanist body fonts (zero eval leakage!)
ALCHEM_BODY_FONTS: tuple[str, ...] = KANZLEI_BODY_FONTS + (
    "Caveat-Regular.ttf",
    "Kalam-Regular.ttf",
    "PatrickHand-Regular.ttf",
    "CormorantGaramond-Italic.ttf",
    "CormorantGaramond-Regular.ttf",
    "Lora-Italic.ttf",
)

NOTO_SYMBOLS2_FONT = "NotoSansSymbols2-Regular.ttf"

# Authentic Early Modern Latin + German chymical vocabulary (zero overlap with Kassel held-out GT lines!)
_LAT_VERBS: tuple[str, ...] = (
    "calcinavimus", "sublimavimus", "destillavimus", "coagulavimus", "dissolvimus",
    "separavimus", "digessimus", "abstraximus", "rectificavimus", "projecimus",
    "amalgamavimus", "pulveravimus", "imbibimus", "cohobavimus", "fixavimus",
    "precipitavimus", "filtravimus", "evaporavimus", "exsiccavimus", "miscuimus",
)
_LAT_VESSELS: tuple[str, ...] = (
    "in B.M.", "in B.S.", "per retortam", "in arena", "in furno philosophico",
    "in cucurbita vitrea", "sub alembico", "in pigro Henrico", "in balneo roris",
    "in cineribus calidis", "in crucibulo", "in vase circulatorio", "lento igne",
    "igne reverberii", "per triduum", "per dies septem", "per mensem philosophicum",
)
_LAT_MATTERS: tuple[str, ...] = (
    "spiritu vini", "oleo tartari", "aque fortis", "lixivio cinerum", "calce viva",
    "alumine plumoso", "borace veneto", "cinnabari nativa", "antimonio crudo",
    "croco martis", "regulo antimonii", "capite mortuo", "terra foliata", "spiritu nitri",
    "phlegmate", "tinctura rubea", "magisterio", "quinta essentia", "elixire albo",
)
_DE_VERBS: tuple[str, ...] = (
    "destillire", "sublimire", "calcinire", "solvire", "coagulire", "digerire",
    "schmelze", "treibe ab", "gieße darauff", "reibe klein", "ziehe ab", "setze ein",
    "lasse stehen", "verlutire wol", "filtrir durch", "siede gelinde", "glühe aus",
)
_DE_VESSELS: tuple[str, ...] = (
    "im Balneo Mariae", "im Sandbad", "durch die Retorten", "im Kolben mit Helm",
    "im Windofen", "im Athanor", "im Tiegel", "auff der Capellen", "in gelinder Wärme",
    "in starkem Fewer", "drey Tage und Nächte", "über Nacht", "biß zur Trockne",
)
_DE_MATTERS: tuple[str, ...] = (
    "Weingeist", "Scheidewasser", "Regenwasser", "Weinsteinöl", "Spießglas",
    "Ungarischem Vitriol", "Salpeter", "Salmiak", "Alaun", "Bleyweiß", "Zinnober",
    "Schwefelblumen", "Kupferwasser", "Goldglätte", "Silberglätte", "Borax", "Weinessig",
)
_QTY_LAT: tuple[str, ...] = (
    "℔.j.", "℔.ij.", "℔.j. ss.", "℔. ½", "℥.j.", "℥.ij.", "℥.iij.", "℥.iv.", "℥.vj.",
    "℥.viij.", "℥.j. ss.", "ʒ.j.", "ʒ.ij.", "ʒ.iij.", "ʒ.iv.", "℈.j.", "℈.ij.",
    "pt. j.", "part. 2.", "part. 3.", "part. 4.", "ana ℥.ij.", "ana ℔.j.", "¼", "½", "¾",
)
_QTY_DE: tuple[str, ...] = (
    "1 Lot", "2 Lot", "3 Lot", "½ Pfund", "¼ Pfund", "¾ Pfund", "℔.j.", "℔.ij.",
    "℥.ij.", "℥.iv.", "ʒ.ij.", "ʒ.iij.", "℈.ij.", "2 Quentlin", "4 Unzen", "ana",
)
_PLANET_SYMS: tuple[str, ...] = ("☉", "☽", "☾", "☿", "♀", "♂", "♃", "♄", "♁", "🝁", "♈", "♉", "♋", "♌", "♎", "♑", "♒")
_ELEM_SYMS: tuple[str, ...] = ("🜁", "🜂", "🜃", "🜄", "♒")
_REAGENT_SYMS: tuple[str, ...] = (
    "🜍", "🜔", "🜕", "🜖", "🜗", "🜊", "🝆", "✶", "🜿", "🜺", "🜓", "🜞", "🜸", "🜮",
    "🝉", "🝊", "🝤", "🝮", "🝯",
)
_INFLECT_PAIRS: tuple[tuple[str, str], ...] = (
    ("☿", "ij"), ("☿", "us"), ("☿", "m"), ("☿", "o"), ("☿", "ii"),
    ("🜔", "is"), ("🜔", "e"), ("🜔", "i"), ("🜍", "is"), ("🜍", "e"),
    ("🜖", "is"), ("🜖", "i"), ("🜕", "i"), ("🜊", "to"), ("🜊", "ti"),
    ("☉", "i"), ("☉", "o"), ("☽", "ae"), ("♀", "is"), ("♂", "is"), ("♄", "i"),
    ("♁", "ij"), ("♃", "is"), ("🜿", "i"), ("🜺", "i"), ("🜞", "is"),
)


def _draw_handwritten_alchemical_glyph(
    ch: str,
    target_h: int,
    rng: np.random.Generator,
    *,
    scribe: VirtualScribe | None = None,
    use_stroke_engine: bool = True,
) -> np.ndarray:
    """Procedurally draw authentic 16c-17c quill-pen alchemical/planetary/element/apothecary glyphs.

    By default routes through the multi-topology Virtual-Quill stroke engine (`alchemical_strokes.py`
    + `stroke_engine.py`, 2-4 distinct historical ductus topologies per symbol across all 48 marks).
    """
    if use_stroke_engine and ch in ALL_STROKE_SYMBOLS:
        return render_alchemical_symbol_mask(ch, target_h=target_h, rng=rng, scribe=scribe)
    if ch in APOTHECARY_SYMBOLS:
        return _draw_handwritten_apothecary_glyph(ch, target_h, rng)

    h = max(26, int(target_h))
    w_ratio = rng.uniform(0.72, 0.96) if ch in ("🜗", "🝆", "✶", "🜊") else rng.uniform(0.62, 0.86)
    w = max(20, int(round(h * w_ratio)))
    mask = np.zeros((h, w), dtype=np.uint8)
    t_thick = max(2, int(round(h * rng.uniform(0.048, 0.072))))
    t_thin = max(1, int(round(t_thick * 0.68)))

    def jx(v: float, s: float = 0.028) -> int:
        return int(np.clip(round(v + rng.normal(0.0, w * s)), 2, w - 3))

    def jy(v: float, s: float = 0.028) -> int:
        return int(np.clip(round(v + rng.normal(0.0, h * s)), 2, h - 3))

    def _poly(pts: list[tuple[int, int]], thick: int) -> None:
        cv2.polylines(mask, [_smooth_curve(pts)], False, 240, thickness=thick, lineType=cv2.LINE_AA)

    def _circ(cx: float, cy: float, rx: float, ry: float, thick: int) -> None:
        pts = []
        n = 14
        a0 = float(rng.uniform(0, 2 * math.pi))
        for i in range(n + 1):
            ang = a0 + 2 * math.pi * (i / n)
            pts.append((jx(cx + rx * math.cos(ang), 0.018), jy(cy + ry * math.sin(ang), 0.018)))
        _poly(pts, thick)

    if ch == "☉":
        # Sun / Gold: circle with central dot
        cx, cy = w * 0.50, h * 0.52
        rx, ry = w * rng.uniform(0.32, 0.38), h * rng.uniform(0.26, 0.32)
        _circ(cx, cy, rx, ry, t_thick)
        cv2.circle(mask, (jx(cx, 0.015), jy(cy, 0.015)), max(2, int(round(t_thick * 0.95))), 245, -1, cv2.LINE_AA)

    elif ch in ("☽", "☾"):
        # Crescent moon / Silver
        sign = 1.0 if ch == "☽" else -1.0
        cx, cy = w * 0.50, h * 0.52
        r = min(w, h) * 0.34
        outer = [
            (jx(cx - sign * r * 0.25), jy(cy - r * 0.95)),
            (jx(cx + sign * r * 0.72), jy(cy - r * 0.52)),
            (jx(cx + sign * r * 0.82), jy(cy)),
            (jx(cx + sign * r * 0.72), jy(cy + r * 0.52)),
            (jx(cx - sign * r * 0.25), jy(cy + r * 0.95)),
        ]
        inner = [
            (jx(cx - sign * r * 0.25), jy(cy - r * 0.92)),
            (jx(cx + sign * r * 0.28), jy(cy - r * 0.40)),
            (jx(cx + sign * r * 0.32), jy(cy)),
            (jx(cx + sign * r * 0.28), jy(cy + r * 0.40)),
            (jx(cx - sign * r * 0.25), jy(cy + r * 0.92)),
        ]
        _poly(outer, t_thick)
        _poly(inner, t_thin)

    elif ch == "☿":
        # Mercury: horns on top + circle + cross below (classic Kassel 1604 ductus!)
        cx, cy = w * 0.50, h * 0.44
        rx, ry = w * 0.24, h * 0.16
        _circ(cx, cy, rx, ry, t_thick)
        # Horns (top arc)
        _poly([
            (jx(cx - rx * 1.15), jy(cy - ry * 1.85)),
            (jx(cx - rx * 0.55), jy(cy - ry * 0.98)),
            (jx(cx), jy(cy - ry * 0.95)),
            (jx(cx + rx * 0.55), jy(cy - ry * 0.98)),
            (jx(cx + rx * 1.15), jy(cy - ry * 1.85)),
        ], t_thick)
        # Vertical stem + crossbar below
        _poly([(jx(cx), jy(cy + ry)), (jx(cx), jy(h * 0.90))], t_thick)
        _poly([(jx(cx - rx * 1.1), jy(h * 0.74)), (jx(cx + rx * 1.1), jy(h * 0.74))], t_thin)

    elif ch == "♀":
        # Venus / Copper: circle + cross below
        cx, cy = w * 0.50, h * 0.36
        rx, ry = w * 0.27, h * 0.20
        _circ(cx, cy, rx, ry, t_thick)
        _poly([(jx(cx), jy(cy + ry)), (jx(cx), jy(h * 0.88))], t_thick)
        _poly([(jx(cx - rx * 1.05), jy(h * 0.71)), (jx(cx + rx * 1.05), jy(h * 0.71))], t_thin)

    elif ch == "♁":
        # Antimony: cross on top + circle below
        cx, cy = w * 0.50, h * 0.64
        rx, ry = w * 0.27, h * 0.20
        _circ(cx, cy, rx, ry, t_thick)
        _poly([(jx(cx), jy(h * 0.12)), (jx(cx), jy(cy - ry))], t_thick)
        _poly([(jx(cx - rx * 1.05), jy(h * 0.28)), (jx(cx + rx * 1.05), jy(h * 0.28))], t_thin)

    elif ch == "♂":
        # Mars / Iron: 55% classic upper-right arrow, 45% Kassel 16c downward-spear variant!
        if rng.random() < 0.55:
            cx, cy = w * 0.40, h * 0.62
            rx, ry = w * 0.25, h * 0.20
            _circ(cx, cy, rx, ry, t_thick)
            ax0, ay0 = cx + rx * 0.70, cy - ry * 0.70
            ax1, ay1 = w * 0.84, h * 0.18
            _poly([(jx(ax0), jy(ay0)), (jx(ax1), jy(ay1))], t_thick)
            _poly([(jx(ax1 - w * 0.22), jy(ay1 + h * 0.03)), (jx(ax1), jy(ay1)), (jx(ax1 - w * 0.03), jy(ay1 + h * 0.22))], t_thin)
        else:
            cx, cy = w * 0.50, h * 0.34
            rx, ry = w * 0.26, h * 0.19
            _circ(cx, cy, rx, ry, t_thick)
            _poly([(jx(cx), jy(cy + ry)), (jx(cx), jy(h * 0.88))], t_thick)
            _poly([(jx(cx - rx * 0.85), jy(h * 0.70)), (jx(cx), jy(h * 0.88)), (jx(cx + rx * 0.85), jy(h * 0.70))], t_thin)

    elif ch == "♃":
        # Jupiter / Tin: curved 4-like glyph
        _poly([
            (jx(w * 0.20), jy(h * 0.30)),
            (jx(w * 0.36), jy(h * 0.16)),
            (jx(w * 0.54), jy(h * 0.28)),
            (jx(w * 0.42), jy(h * 0.54)),
            (jx(w * 0.20), jy(h * 0.62)),
            (jx(w * 0.82), jy(h * 0.60)),
        ], t_thick)
        _poly([(jx(w * 0.64), jy(h * 0.26)), (jx(w * 0.62), jy(h * 0.88))], t_thick)

    elif ch == "♄":
        # Saturn / Lead: cross-top vertical stem curving right into h-hook
        _poly([(jx(w * 0.32), jy(h * 0.14)), (jx(w * 0.30), jy(h * 0.72))], t_thick)
        _poly([(jx(w * 0.14), jy(h * 0.28)), (jx(w * 0.54), jy(h * 0.26))], t_thin)
        _poly([
            (jx(w * 0.31), jy(h * 0.54)),
            (jx(w * 0.58), jy(h * 0.42)),
            (jx(w * 0.76), jy(h * 0.54)),
            (jx(w * 0.66), jy(h * 0.82)),
            (jx(w * 0.80), jy(h * 0.88)),
        ], t_thick)

    elif ch == "♉":
        # Taurus: circle with top horns
        cx, cy = w * 0.50, h * 0.62
        rx, ry = w * 0.26, h * 0.20
        _circ(cx, cy, rx, ry, t_thick)
        _poly([
            (jx(cx - rx * 1.15), jy(h * 0.16)),
            (jx(cx - rx * 0.55), jy(cy - ry)),
            (jx(cx), jy(cy - ry * 0.95)),
            (jx(cx + rx * 0.55), jy(cy - ry)),
            (jx(cx + rx * 1.15), jy(h * 0.16)),
        ], t_thick)

    elif ch in ("🜂", "🜁"):
        # Fire (upward triangle Δ) / Air (upward triangle with horizontal bar)
        p_top = (jx(w * 0.50), jy(h * 0.16))
        p_bl = (jx(w * 0.14), jy(h * 0.82))
        p_br = (jx(w * 0.86), jy(h * 0.82))
        _poly([p_bl, p_top, p_br, p_bl], t_thick)
        if ch == "🜁":
            _poly([(jx(w * 0.12), jy(h * 0.44)), (jx(w * 0.88), jy(h * 0.44))], t_thin)

    elif ch in ("🜄", "🜃"):
        # Water (downward triangle ∇) / Earth (downward triangle with horizontal bar)
        p_tl = (jx(w * 0.14), jy(h * 0.20))
        p_tr = (jx(w * 0.86), jy(h * 0.20))
        p_bot = (jx(w * 0.50), jy(h * 0.86))
        _poly([p_tl, p_tr, p_bot, p_tl], t_thick)
        if ch == "🜃":
            _poly([(jx(w * 0.14), jy(h * 0.58)), (jx(w * 0.86), jy(h * 0.58))], t_thin)

    elif ch == "🜍":
        # Sulfur: upward triangle over single or double cross (both appear in Kassel 1493107578880!)
        p_top = (jx(w * 0.50), jy(h * 0.14))
        p_bl = (jx(w * 0.20), jy(h * 0.50))
        p_br = (jx(w * 0.80), jy(h * 0.50))
        _poly([p_bl, p_top, p_br, p_bl], t_thick)
        _poly([(jx(w * 0.50), jy(h * 0.50)), (jx(w * 0.50), jy(h * 0.90))], t_thick)
        _poly([(jx(w * 0.22), jy(h * 0.68)), (jx(w * 0.78), jy(h * 0.68))], t_thin)
        if rng.random() < 0.35:
            _poly([(jx(w * 0.28), jy(h * 0.80)), (jx(w * 0.72), jy(h * 0.80))], t_thin)

    elif ch in ("🜔", "🜕", "🜖"):
        # Salt (circle + horizontal), Nitre (circle + vertical), Vitriol (circle + plus OR diagonal-X!)
        cx, cy = w * 0.50, h * 0.52
        rx, ry = w * 0.34, h * 0.28
        _circ(cx, cy, rx, ry, t_thick)
        if ch == "🜖" and rng.random() < 0.38:
            _poly([(jx(cx - rx * 0.82), jy(cy - ry * 0.82)), (jx(cx + rx * 0.82), jy(cy + ry * 0.82))], t_thin)
            _poly([(jx(cx - rx * 0.82), jy(cy + ry * 0.82)), (jx(cx + rx * 0.82), jy(cy - ry * 0.82))], t_thin)
        else:
            if ch in ("🜔", "🜖"):
                _poly([(jx(cx - rx * 1.08), jy(cy)), (jx(cx + rx * 1.08), jy(cy))], t_thin)
            if ch in ("🜕", "🜖"):
                _poly([(jx(cx), jy(cy - ry * 1.12)), (jx(cx), jy(cy + ry * 1.12))], t_thin)

    elif ch == "🜊":
        # Vinegar / Acetum: cross with 4 corner dots (classic Kassel 1604 `⁜` / `+` sign!)
        cx, cy = w * 0.50, h * 0.52
        r = min(w, h) * 0.32
        _poly([(jx(cx - r), jy(cy)), (jx(cx + r), jy(cy))], t_thick)
        _poly([(jx(cx), jy(cy - r)), (jx(cx), jy(cy + r))], t_thick)
        dr = max(2, int(round(t_thick * 0.75)))
        for sx in (-0.58, 0.58):
            for sy in (-0.58, 0.58):
                cv2.circle(mask, (jx(cx + sx * r), jy(cy + sy * r)), dr, 240, -1, cv2.LINE_AA)

    elif ch == "🝆":
        # Oil / Oleum: 3 small circles arranged in inverted triangle (o°o)
        r_orb = max(4, int(round(min(w, h) * 0.14)))
        _circ(w * 0.28, h * 0.36, r_orb, r_orb, t_thin)
        _circ(w * 0.72, h * 0.36, r_orb, r_orb, t_thin)
        _circ(w * 0.50, h * 0.68, r_orb, r_orb, t_thin)

    elif ch == "✶":
        # Sal ammoniac: 6- or 8-spoke star
        cx, cy = w * 0.50, h * 0.52
        r = min(w, h) * 0.34
        n_spokes = 3 if rng.random() < 0.65 else 4
        for k in range(n_spokes):
            ang = k * math.pi / n_spokes + float(rng.uniform(-0.08, 0.08))
            _poly([
                (jx(cx - r * math.cos(ang)), jy(cy - r * math.sin(ang))),
                (jx(cx + r * math.cos(ang)), jy(cy + r * math.sin(ang))),
            ], t_thin)

    elif ch == "🜗":
        # Aqua fortis (stylized V/F ligature)
        _poly([(jx(w * 0.14), jy(h * 0.22)), (jx(w * 0.42), jy(h * 0.84)), (jx(w * 0.68), jy(h * 0.22))], t_thick)
        _poly([(jx(w * 0.52), jy(h * 0.22)), (jx(w * 0.88), jy(h * 0.20))], t_thin)
        _poly([(jx(w * 0.46), jy(h * 0.52)), (jx(w * 0.82), jy(h * 0.50))], t_thin)

    elif ch == "🜿":
        # Tartar / Weinstein: square sitting on top of a cross (Kassel 1493107578880 p.7 line 1!)
        x0, x1, y0, y1 = w * 0.22, w * 0.78, h * 0.16, h * 0.52
        _poly([(jx(x0), jy(y0)), (jx(x1), jy(y0)), (jx(x1), jy(y1)), (jx(x0), jy(y1)), (jx(x0), jy(y0))], t_thick)
        _poly([(jx(w * 0.50), jy(y1)), (jx(w * 0.50), jy(h * 0.90))], t_thick)
        _poly([(jx(w * 0.24), jy(h * 0.72)), (jx(w * 0.76), jy(h * 0.72))], t_thin)

    elif ch == "🜮":
        # Crucible / Tiegel: square with bottom stem or cross inside (Kassel 1493107578880 p.7 line 2!)
        x0, x1, y0, y1 = w * 0.20, w * 0.80, h * 0.22, h * 0.76
        _poly([(jx(x0), jy(y0)), (jx(x1), jy(y0)), (jx(x1), jy(y1)), (jx(x0), jy(y1)), (jx(x0), jy(y0))], t_thick)
        _poly([(jx(w * 0.50), jy(y0)), (jx(w * 0.50), jy(y1))], t_thin)
        _poly([(jx(x0), jy(h * 0.49)), (jx(x1), jy(h * 0.49))], t_thin)

    elif ch == "🜺":
        # Arsenic / Arsenicum: horizontal spectacles / twin connected ovals (oo, in 4/5 Kassel tables!)
        r_x, r_y = w * 0.20, h * 0.18
        _circ(w * 0.30, h * 0.54, r_x, r_y, t_thick)
        _circ(w * 0.70, h * 0.54, r_x, r_y, t_thick)
        _poly([(jx(w * 0.48), jy(h * 0.54)), (jx(w * 0.52), jy(h * 0.54))], t_thick)

    elif ch == "🜓":
        # Cinnabar / Zinnober: Kassel crossed-3 / stacked loop glyph
        _poly([(jx(w * 0.22), jy(h * 0.22)), (jx(w * 0.76), jy(h * 0.22)), (jx(w * 0.34), jy(h * 0.48)), (jx(w * 0.78), jy(h * 0.56)), (jx(w * 0.22), jy(h * 0.82))], t_thick)
        _poly([(jx(w * 0.50), jy(h * 0.16)), (jx(w * 0.50), jy(h * 0.86))], t_thin)

    elif ch == "🜞":
        # Alum / Alaun: open-bottom arch/circle with horizontal feet (Kassel 1493107578880 p.6!)
        _poly([
            (jx(w * 0.12), jy(h * 0.74)), (jx(w * 0.30), jy(h * 0.74)),
            (jx(w * 0.24), jy(h * 0.34)), (jx(w * 0.50), jy(h * 0.20)),
            (jx(w * 0.76), jy(h * 0.34)), (jx(w * 0.70), jy(h * 0.74)),
            (jx(w * 0.88), jy(h * 0.74)),
        ], t_thick)

    elif ch == "🜸":
        # Verdigris / Grünspan: circle with top-cross & side dots or cross-on-orb
        cx, cy = w * 0.50, h * 0.62
        rx, ry = w * 0.26, h * 0.20
        _circ(cx, cy, rx, ry, t_thick)
        _poly([(jx(cx), jy(h * 0.16)), (jx(cx), jy(cy + ry))], t_thin)
        _poly([(jx(cx - rx), jy(cy)), (jx(cx + rx), jy(cy))], t_thin)
        _poly([(jx(cx - rx * 0.9), jy(h * 0.26)), (jx(cx + rx * 0.9), jy(h * 0.26))], t_thin)

    elif ch == "🝁":
        # Quicklime / Calx viva: C-arch with inner crossbar (warm in pp-ocrv6-medium!)
        _poly([
            (jx(w * 0.78), jy(h * 0.24)), (jx(w * 0.44), jy(h * 0.18)),
            (jx(w * 0.20), jy(h * 0.48)), (jx(w * 0.44), jy(h * 0.82)),
            (jx(w * 0.78), jy(h * 0.76)),
        ], t_thick)
        _poly([(jx(w * 0.22), jy(h * 0.50)), (jx(w * 0.82), jy(h * 0.50))], t_thin)

    elif ch == "🝉":
        # Alembic / Alembicus: tilted oval body with long diagonal spout (in 3/5 Kassel tables!)
        _circ(w * 0.34, h * 0.62, w * 0.20, h * 0.20, t_thick)
        _poly([(jx(w * 0.48), jy(h * 0.48)), (jx(w * 0.86), jy(h * 0.22))], t_thick)
        _poly([(jx(w * 0.34), jy(h * 0.42)), (jx(w * 0.76), jy(h * 0.16))], t_thin)

    elif ch == "🝊":
        # Balneum Mariae: MB ligature (Kassel 1493107578880 p.7 & Figulus D1!)
        _poly([(jx(w * 0.12), jy(h * 0.82)), (jx(w * 0.16), jy(h * 0.20)), (jx(w * 0.38), jy(h * 0.56)), (jx(w * 0.58), jy(h * 0.20)), (jx(w * 0.56), jy(h * 0.82))], t_thick)
        _poly([(jx(w * 0.58), jy(h * 0.22)), (jx(w * 0.82), jy(h * 0.28)), (jx(w * 0.76), jy(h * 0.48)), (jx(w * 0.57), jy(h * 0.50)), (jx(w * 0.84), jy(h * 0.62)), (jx(w * 0.76), jy(h * 0.82)), (jx(w * 0.56), jy(h * 0.82))], t_thin)

    elif ch == "🝤":
        # Day & Night / Tag und Nacht: twin small circles joined by horizontal bar (Kassel 1493107578880 p.7!)
        r_orb = max(4, int(round(min(w, h) * 0.14)))
        _circ(w * 0.24, h * 0.52, r_orb, r_orb, t_thin)
        _circ(w * 0.76, h * 0.52, r_orb, r_orb, t_thin)
        _poly([(jx(w * 0.36), jy(h * 0.52)), (jx(w * 0.64), jy(h * 0.52))], t_thick)

    elif ch == "🝮":
        # Sublimate: upward arrow/triangle with double crossbar
        _poly([(jx(w * 0.50), jy(h * 0.86)), (jx(w * 0.50), jy(h * 0.18))], t_thick)
        _poly([(jx(w * 0.24), jy(h * 0.40)), (jx(w * 0.50), jy(h * 0.18)), (jx(w * 0.76), jy(h * 0.40))], t_thick)
        _poly([(jx(w * 0.24), jy(h * 0.66)), (jx(w * 0.76), jy(h * 0.66))], t_thin)

    elif ch == "🝯":
        # Precipitate: downward arrow with crossbar
        _poly([(jx(w * 0.50), jy(h * 0.16)), (jx(w * 0.50), jy(h * 0.84))], t_thick)
        _poly([(jx(w * 0.24), jy(h * 0.62)), (jx(w * 0.50), jy(h * 0.84)), (jx(w * 0.76), jy(h * 0.62))], t_thick)
        _poly([(jx(w * 0.24), jy(h * 0.36)), (jx(w * 0.76), jy(h * 0.36))], t_thin)

    elif ch == "♈":
        # Aries / Calcination: twin ram horns meeting down center stem
        _poly([(jx(w * 0.14), jy(h * 0.34)), (jx(w * 0.26), jy(h * 0.18)), (jx(w * 0.46), jy(h * 0.34)), (jx(w * 0.50), jy(h * 0.86))], t_thick)
        _poly([(jx(w * 0.86), jy(h * 0.34)), (jx(w * 0.74), jy(h * 0.18)), (jx(w * 0.54), jy(h * 0.34)), (jx(w * 0.50), jy(h * 0.86))], t_thick)

    elif ch == "♋":
        # Cancer / Solution: 69-like opposing horizontal loops
        r_c = max(4, int(round(min(w, h) * 0.14)))
        _circ(w * 0.28, h * 0.36, r_c, r_c, t_thin)
        _poly([(jx(w * 0.36), jy(h * 0.24)), (jx(w * 0.68), jy(h * 0.24)), (jx(w * 0.84), jy(h * 0.36))], t_thick)
        _circ(w * 0.72, h * 0.66, r_c, r_c, t_thin)
        _poly([(jx(w * 0.64), jy(h * 0.78)), (jx(w * 0.32), jy(h * 0.78)), (jx(w * 0.16), jy(h * 0.66))], t_thick)

    elif ch == "♌":
        # Leo / Digestion: small circle with sweeping arch tail (Kassel 1493107578880 p.6!)
        r_l = max(4, int(round(min(w, h) * 0.14)))
        _circ(w * 0.26, h * 0.62, r_l, r_l, t_thin)
        _poly([(jx(w * 0.34), jy(h * 0.52)), (jx(w * 0.48), jy(h * 0.22)), (jx(w * 0.72), jy(h * 0.26)), (jx(w * 0.66), jy(h * 0.76)), (jx(w * 0.84), jy(h * 0.82))], t_thick)

    elif ch == "♎":
        # Libra / Sublimation: omega-arch over horizontal baseline (APPEARS IN 4/5 KASSEL TABLES!)
        _poly([(jx(w * 0.14), jy(h * 0.80)), (jx(w * 0.86), jy(h * 0.80))], t_thick)
        _poly([
            (jx(w * 0.14), jy(h * 0.62)), (jx(w * 0.34), jy(h * 0.62)),
            (jx(w * 0.28), jy(h * 0.34)), (jx(w * 0.50), jy(h * 0.22)),
            (jx(w * 0.72), jy(h * 0.34)), (jx(w * 0.66), jy(h * 0.62)),
            (jx(w * 0.86), jy(h * 0.62)),
        ], t_thick)

    elif ch == "♑":
        # Capricorn / Fermentation: V-hook into looped tail
        _poly([(jx(w * 0.14), jy(h * 0.28)), (jx(w * 0.34), jy(h * 0.74)), (jx(w * 0.54), jy(h * 0.28)), (jx(w * 0.68), jy(h * 0.62)), (jx(w * 0.82), jy(h * 0.54)), (jx(w * 0.74), jy(h * 0.84)), (jx(w * 0.52), jy(h * 0.86))], t_thick)

    elif ch == "♒":
        # Aquarius / Water wavy double-zigzags (APPEARS IN 3/5 KASSEL TABLES as Aqua/Wasser!)
        for y_off in (h * 0.38, h * 0.64):
            _poly([
                (jx(w * 0.12), jy(y_off + h * 0.06)),
                (jx(w * 0.28), jy(y_off - h * 0.08)),
                (jx(w * 0.44), jy(y_off + h * 0.06)),
                (jx(w * 0.60), jy(y_off - h * 0.08)),
                (jx(w * 0.76), jy(y_off + h * 0.06)),
                (jx(w * 0.88), jy(y_off - h * 0.06)),
            ], t_thick)

    shear = float(rng.uniform(-0.18, 0.08))
    M = np.array([[1.0, shear, -shear * h * 0.5], [0.0, 1.0, 0.0]], dtype=np.float32)
    mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    return mask


def _generate_alchemical_line_text(
    rng: random.Random,
    forced_sym: str | None = None,
    *,
    core_bias: float = 0.82,
) -> tuple[str, str]:
    """Generate authentic 16c-17c Latin/German/Kurrent alchemical & apothecary formula lines."""
    mode = rng.choices(
        ["lat_diary", "lat_recipe", "de_recipe", "de_kurrent_diary", "symbol_key", "gap_closer"],
        weights=[0.30, 0.25, 0.20, 0.12, 0.08, 0.05],
        k=1,
    )[0]

    def pick_aux(pool: tuple[str, ...]) -> str:
        core_in = [s for s in pool if s in _CORE_SET]
        sec_in = [s for s in pool if s not in _CORE_SET]
        if core_in and sec_in:
            return rng.choice(core_in) if rng.random() < core_bias else rng.choice(sec_in)
        return rng.choice(pool)

    def pick_sym(pool: tuple[str, ...]) -> str:
        if forced_sym and (forced_sym in pool or rng.random() < 0.7):
            return forced_sym
        return pick_aux(pool)

    if mode == "lat_diary":
        s1 = pick_sym(_PLANET_SYMS + _REAGENT_SYMS)
        s2 = pick_aux(_ELEM_SYMS + _REAGENT_SYMS)
        inf_sym, inf_end = rng.choice(_INFLECT_PAIRS)
        if forced_sym and forced_sym in _REAGENT_SYMS + _PLANET_SYMS:
            inf_sym = forced_sym
        v = rng.choice(_LAT_VERBS)
        ves = rng.choice(_LAT_VESSELS)
        q1 = rng.choice(_QTY_LAT)
        day = rng.randint(1, 28)
        templates = [
            f"{day}. Ex {s1} et {inf_sym}{inf_end} {q1} {ves} {v}.",
            f"A {s1} et {s2} tinctura {inf_sym}{inf_end} {ves} {v}.",
            f"Sp. {s2} cum resina {inf_sym}{inf_end} {q1} {ves} {v}.",
            f"{inf_sym}{inf_end} pulverato {q1} {s2} affudimus, et {ves} {v}.",
            f"Ex {s2} {q1} et {s1} {rng.choice(_QTY_LAT)} cum {rng.choice(_LAT_MATTERS)} {v}.",
        ]
        return rng.choice(templates), "lat_diary"

    if mode == "lat_recipe":
        s1 = pick_sym(ALCHEMICAL_SYMBOLS)
        s2 = pick_aux(ALCHEMICAL_SYMBOLS)
        q1, q2 = rng.choice(_QTY_LAT), rng.choice(_QTY_LAT)
        m1 = rng.choice(_LAT_MATTERS)
        v = rng.choice(_LAT_VERBS)
        ves = rng.choice(_LAT_VESSELS)
        templates = [
            f"℞ {s1} purgati {q1}, {s2} calcinati {q2}, misce cum {m1}.",
            f"℞ istius {s1} {q1}, {s2} {q2} ana; {ves} {v}.",
            f"Item: accipe {s1} {q1} & {s2} {q2}, solve in {pick_aux(_ELEM_SYMS)} {ves}.",
            f"Secretum magnum: {s1} fixus cum {s2} & {m1}, {q1} {ves}.",
        ]
        return rng.choice(templates), "lat_recipe"

    if mode == "de_recipe":
        s1 = pick_sym(ALCHEMICAL_SYMBOLS)
        s2 = pick_aux(ALCHEMICAL_SYMBOLS)
        q1, q2 = rng.choice(_QTY_DE), rng.choice(_QTY_DE)
        m1 = rng.choice(_DE_MATTERS)
        v = rng.choice(_DE_VERBS)
        ves = rng.choice(_DE_VESSELS)
        templates = [
            f"℞ Nimb {s1} {q1} und {s2} {q2}, {v} es wol mit {m1} {ves}.",
            f"Von dem {s1}: thu darzu {s2} {q1} und {m1} {q2}, {v} {ves}.",
            f"Proceß auff {s1}: solvire {s2} in {pick_aux(_ELEM_SYMS)} {ves} mit {q1}.",
            f"§ {rng.randint(1, 24)}. Ein bewert Stück von {s1} und {s2}, {q1} {ves}.",
        ]
        return rng.choice(templates), "de_recipe"

    if mode == "de_kurrent_diary":
        wk = rng.choice(("☉", "☽", "♂", "☿", "♃", "♀", "♄"))
        s1 = pick_sym(_ELEM_SYMS + _REAGENT_SYMS + _PLANET_SYMS)
        s2 = pick_aux(_ELEM_SYMS + _REAGENT_SYMS)
        day = rng.randint(1, 30)
        templates = [
            f"{wk}. {day}. früh das {s1} mit destill. {s2} {rng.choice(_DE_VESSELS)} angesetzet.",
            f"ist weiß wie {s2} gewesen, habe {s1} {rng.choice(_QTY_DE)} zugegoßen.",
            f"Solutionem {s1}is communis mit {s2} und {rng.choice(_DE_MATTERS)} gemacht.",
        ]
        return rng.choice(templates), "de_kurrent_diary"

    if mode == "symbol_key":
        syms = [forced_sym] if forced_sym else []
        while len(syms) < 5:
            syms.append(pick_aux(ALL_TARGET_SYMBOLS))
        rng.shuffle(syms)
        templates = [
            f"Nota Signa: {' · '.join(syms)} — 7 Planeten & 4 Elementa.",
            f"Clavis: {syms[0]} = Gold, {syms[1]} = Silber, {syms[2]} = Mercurius, {syms[3]} & {syms[4]}.",
            f"1. {syms[0]}  2. {syms[1]}  3. {syms[2]}  4. {syms[3]}  5. {syms[4]}",
        ]
        return rng.choice(templates), "symbol_key"

    # gap_closer: X, Ä, Ö, Ü, §, ¶, †, ¼, ½, ¾ + forced symbol
    s1 = pick_sym(ALCHEMICAL_SYMBOLS)
    s2 = rng.choice(APOTHECARY_SYMBOLS)
    templates = [
        f"¶ Xyloaloes & Öl von {s1}: Äschengrau ¼, Überzuckert ½, {s2} ¾ †.",
        f"§ {rng.randint(1, 30)}. Ärztney aus {s1} & {pick_aux(ALCHEMICAL_SYMBOLS)} — Öl {s2} ½.",
        f"† Nota: Extractum {s1} (X. grana), Öl & Äther {s2} ¼–¾.",
    ]
    return rng.choice(templates), "gap_closer"


def _font_has_real_glyph(font: ImageFont.FreeTypeFont, ch: str) -> bool:
    """Return True iff `font` renders a real non-.notdef (non-tofu) glyph for `ch`."""
    try:
        m_ch = np.asarray(font.getmask(ch), dtype=np.uint8)
        if m_ch.size == 0 or int(m_ch.max()) < 20:
            return False
        m_notdef = np.asarray(font.getmask("\uffff"), dtype=np.uint8)
        if m_ch.shape == m_notdef.shape and np.array_equal(m_ch, m_notdef):
            return False
        return True
    except Exception:
        return False


def _render_alchemical_line(
    text: str,
    body_font: ImageFont.FreeTypeFont,
    sym_font: ImageFont.FreeTypeFont,
    apoth_font: ImageFont.FreeTypeFont,
    rng: np.random.Generator,
    *,
    handwritten_sym_prob: float = 0.88,
) -> tuple[np.ndarray, int]:
    """Render a line mixing body font, procedural quill-drawn alchemical glyphs, and verified non-tofu OFL glyphs."""
    probe = ImageDraw.Draw(Image.new("L", (16, 16), 0))
    ascent, descent = body_font.getmetrics()
    line_h = max(36, ascent + descent + 18)
    est_w = max(160, int(probe.textlength(text, font=body_font) * 1.55) + 120)
    arr = np.zeros((line_h + 26, est_w), dtype=np.uint8)
    pil_mask = Image.fromarray(arr)
    draw = ImageDraw.Draw(pil_mask)

    base_y = 14 + ascent
    cur_x = 18.0
    sym_set = set(ALL_TARGET_SYMBOLS)

    for ch in text:
        if ch in sym_set:
            f_cand = apoth_font if ch in APOTHECARY_SYMBOLS else sym_font
            can_use_font = _font_has_real_glyph(f_cand, ch)
            if (not can_use_font) or (rng.random() < handwritten_sym_prob):
                g_h = int(round((ascent + descent) * rng.uniform(0.95, 1.24)))
                gmask = _draw_handwritten_alchemical_glyph(ch, g_h, rng)
                gh, gw = gmask.shape[:2]
                gy0 = max(0, min(arr.shape[0] - gh, int(base_y - gh * 0.78)))
                gx0 = int(round(cur_x))
                if gx0 + gw < arr.shape[1] - 4:
                    cur_arr = np.array(pil_mask, dtype=np.uint8)
                    cur_arr[gy0 : gy0 + gh, gx0 : gx0 + gw] = np.maximum(
                        cur_arr[gy0 : gy0 + gh, gx0 : gx0 + gw], gmask
                    )
                    pil_mask = Image.fromarray(cur_arr)
                    draw = ImageDraw.Draw(pil_mask)
                cur_x += gw + float(rng.uniform(1.0, 4.5))
                continue
            sa, _sd = f_cand.getmetrics()
            draw.text((cur_x, base_y - sa), ch, font=f_cand, fill=242)
            adv = float(probe.textlength(ch, font=f_cand))
            cur_x += max(10.0, adv) + float(rng.uniform(0.5, 2.5))
        else:
            f_use = body_font if _font_has_real_glyph(body_font, ch) else apoth_font
            a_u, _ = f_use.getmetrics()
            draw.text((cur_x, base_y - a_u), ch, font=f_use, fill=242)
            adv = float(probe.textlength(ch, font=f_use))
            cur_x += adv

    out = np.array(pil_mask, dtype=np.uint8)
    ys, xs = np.where(out > 12)
    if len(xs) < 10:
        return out[:, : min(est_w, 200)], base_y
    x1 = min(out.shape[1], int(xs.max()) + 20)
    y0 = max(0, int(ys.min()) - 10)
    y1 = min(out.shape[0], int(ys.max()) + 12)
    return out[y0:y1, :x1], max(8, base_y - y0)


def build_kassel_alchemica_synth_dataset(
    out_dir: Path,
    *,
    n_lines: int = 3200,
    seed: int = 1604,
    use_real_swatches: bool = True,
    render_mode: str = "hybrid_stroke",
    stroke_font_dir: Path | str | None = None,
    real_glyph_bank_dir: Path | str | None = None,
    real_glyph_weight: float = 0.50,
    real_glyph_min_clarity: float = 0.45,
    core_weight_share: float = 0.80,
) -> dict[str, Any]:
    """Generate commercial-safe alchemical/apothecary synthetic line crops + `.gt.txt` + QC contact sheet.

    `render_mode` options:
      - `"hybrid_stroke"` (default): Mixes 35% Open Plotter SVG Stroke Fonts (Hershey PD + EMS OFL)
        with Virtual Scribe quill kinematics, 30% Native TrueType Vector Outline Nudging, 20%
        Universal TTF-to-Skeleton Virtual Quill re-stroking, and 15% PIL bookhand + Virtual-Quill
        multi-topology alchemical symbols.
      - `"plotter_stroke"`: 100% open single-line plotter SVG fonts + Virtual Scribe.
      - `"outline_nudge"`: 100% native TTF vector outline nudging + Virtual-Quill symbols.
      - `"ttf_skeleton"`: 100% TTF centerline skeletonization + Virtual Scribe.
      - `"legacy_pil"`: Classic PIL body fonts + upgraded multi-topology Virtual-Quill symbols.

    When `real_glyph_bank_dir` is provided (either an `AllographBank` directory or a `UXXXX`/`U+XXXX`
    folder of verified real manuscript symbol crops), clear real glyphs (`clarity >= real_glyph_min_clarity`)
    are vectorized into 1D strokes and blended at probability `real_glyph_weight` alongside the
    procedural multi-topology alchemical bank so real historical ductus shapes get infinite
    Virtual-Scribe variation.
    """
    out_dir = Path(out_dir)
    lines_dir = out_dir / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Resolve OFL fonts directly from _GLYPHFLOW_DIR
    body_paths = [(_GLYPHFLOW_DIR / fn) for fn in ALCHEM_BODY_FONTS if (_GLYPHFLOW_DIR / fn).exists()]
    apoth_paths = [(_GLYPHFLOW_DIR / fn) for fn in APOTHECARY_FONT_CANDIDATES if (_GLYPHFLOW_DIR / fn).exists()]
    noto_sym2 = (_GLYPHFLOW_DIR / NOTO_SYMBOLS2_FONT) if (_GLYPHFLOW_DIR / NOTO_SYMBOLS2_FONT).exists() else None
    if not body_paths or noto_sym2 is None:
        raise FileNotFoundError(f"Missing required OFL fonts in {_GLYPHFLOW_DIR} (body={len(body_paths)}, noto_sym2={noto_sym2})")

    substrate_lib = _DEFAULT_SUBSTRATE_LIB if (use_real_swatches and _DEFAULT_SUBSTRATE_LIB.exists()) else None
    font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}

    def _get_font(path: Path, sz: int) -> ImageFont.FreeTypeFont:
        key = (str(path), int(sz))
        if key not in font_cache:
            font_cache[key] = ImageFont.truetype(str(path), int(sz))
        return font_cache[key]

    # Prepare Vector Stroke Engine resources (multi-topology alchemical bank + open plotter SVG fonts + optional real vectorized glyphs)
    alch_stroke_bank = build_alchemical_stroke_bank(seed=seed)
    sf_dir = Path(stroke_font_dir) if stroke_font_dir is not None else _DEFAULT_STROKE_FONT_DIR
    plotter_banks: list[StrokeFontBank] = load_open_stroke_banks(sf_dir) if sf_dir.exists() else []

    real_sym_bank: StrokeFontBank | None = None
    real_vec_stats: dict[str, Any] | None = None
    if real_glyph_bank_dir is not None:
        rg_path = Path(real_glyph_bank_dir)
        if rg_path.exists():
            if (rg_path / "bank_index.json").exists():
                real_sym_bank, real_vec_stats = vectorize_allograph_bank(
                    rg_path, min_clarity=real_glyph_min_clarity, max_variants_per_char=12
                )
            else:
                real_sym_bank, real_vec_stats = vectorize_glyph_directory(
                    rg_path, min_clarity=real_glyph_min_clarity, max_variants_per_char=12
                )
            if len(real_sym_bank) == 0:
                real_sym_bank = None

    # Pre-skeletonize 4 diverse OFL body fonts once over the Early Modern Latin/German charset for fast ttf_skeleton rendering
    skel_body_banks: list[StrokeFontBank] = []
    if render_mode in ("hybrid_stroke", "ttf_skeleton"):
        skel_charset = (
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
            "ÄÖÜäöüßſ0123456789.,;:!?-&()/·—=¼½¾ "
        )
        skel_candidates = (
            "Fondamento-Italic.ttf",
            "Caveat-Regular.ttf",
            "UnifrakturMaguntia-Regular.ttf",
            "Cardo-Italic.ttf",
        )
        for fn in skel_candidates:
            fp = _GLYPHFLOW_DIR / fn
            if fp.exists():
                try:
                    sb = StrokeFontBank.from_ttf(fp, skel_charset, render_px=112)
                    if len(sb) >= 40:
                        skel_body_banks.append(sb)
                except Exception:
                    continue

    def _pick_symbol_fallbacks() -> tuple[StrokeFontBank, ...]:
        if real_sym_bank is not None and np_rng.random() < real_glyph_weight:
            return (real_sym_bank, alch_stroke_bank)
        return (alch_stroke_bank,)

    template_counts: Counter[str] = Counter()
    render_mode_counts: Counter[str] = Counter()
    symbol_counts: Counter[str] = Counter()
    qc_samples: list[tuple[str, np.ndarray]] = []
    fallback_body_ttf = (_GLYPHFLOW_DIR / "Cardo-Regular.ttf") if (_GLYPHFLOW_DIR / "Cardo-Regular.ttf").exists() else body_paths[0]

    # Build core-weighted anti-cannibalization schedule:
    # Guarantees full coverage across all 45 symbols (zero missing marks) while allocating ~core_weight_share
    # (default 80%) to the 22 workhorse symbols so rare lookalikes (🜗/🜁/🜃/♈) do not cannibalize 🜄/🜂/☿!
    cw = float(np.clip(core_weight_share, 0.30, 0.95))
    n_sec_budget = int(round(n_lines * (1.0 - cw)))
    sec_per_sym = max(1, n_sec_budget // max(1, len(SECONDARY_ALCHEMICAL_SYMBOLS))) if n_lines >= len(ALL_TARGET_SYMBOLS) else 0
    sec_schedule: list[str] = []
    if sec_per_sym > 0:
        for s in SECONDARY_ALCHEMICAL_SYMBOLS:
            sec_schedule.extend([s] * sec_per_sym)
        py_rng.shuffle(sec_schedule)
    n_core_rem = max(0, n_lines - len(sec_schedule))
    core_schedule: list[str] = [
        CORE_ALCHEMICAL_SYMBOLS[k % len(CORE_ALCHEMICAL_SYMBOLS)] for k in range(n_core_rem)
    ]
    py_rng.shuffle(core_schedule)
    forced_schedule: list[str] = (sec_schedule + core_schedule)[:n_lines]
    py_rng.shuffle(forced_schedule)

    for i in range(n_lines):
        forced_sym = forced_schedule[i] if i < len(forced_schedule) else py_rng.choice(CORE_ALCHEMICAL_SYMBOLS)
        text, bucket = _generate_alchemical_line_text(py_rng, forced_sym=forced_sym, core_bias=cw)
        text = unicodedata.normalize("NFC", text).strip()

        f_size = int(np_rng.integers(26, 40))

        # Select rendering mode for this line
        if render_mode == "hybrid_stroke":
            choices = ["outline_nudge", "legacy_pil"]
            weights = [0.30, 0.15]
            if plotter_banks:
                choices.append("plotter_stroke")
                weights.append(0.35)
            if skel_body_banks:
                choices.append("ttf_skeleton")
                weights.append(0.20)
            line_mode = py_rng.choices(choices, weights=weights, k=1)[0]
        else:
            line_mode = render_mode

        scribe = sample_virtual_scribe(np_rng)
        sym_fbs = _pick_symbol_fallbacks()

        if line_mode == "plotter_stroke" and plotter_banks:
            bank = py_rng.choice(plotter_banks)
            mask, _by = render_stroke_text_line(
                text,
                bank,
                scribe,
                em_px=int(round(f_size * 1.15)),
                rng=np_rng,
                fallback_banks=sym_fbs,
                fallback_ttf=fallback_body_ttf,
            )
            used_mode = "plotter_stroke"
        elif line_mode == "ttf_skeleton" and skel_body_banks:
            bank = py_rng.choice(skel_body_banks)
            scr_sk = scribe.copy(preserve_source_radii=float(np_rng.uniform(0.15, 0.45)))
            mask, _by = render_stroke_text_line(
                text,
                bank,
                scr_sk,
                em_px=int(round(f_size * 1.15)),
                rng=np_rng,
                fallback_banks=sym_fbs,
                fallback_ttf=fallback_body_ttf,
            )
            used_mode = "ttf_skeleton"
        elif line_mode == "outline_nudge":
            body_p = py_rng.choice(body_paths)
            try:
                mask, _by = render_nudged_ttf_line(
                    text,
                    body_p,
                    em_px=int(round(f_size * 1.15)),
                    rng=np_rng,
                    drift_amplitude=float(np_rng.uniform(0.015, 0.028)),
                    edge_jitter=float(np_rng.uniform(0.0025, 0.0055)),
                    slant_deg=float(np_rng.uniform(-4.0, 10.0)),
                    fallback_banks=sym_fbs,
                    scribe=scribe,
                )
                used_mode = "outline_nudge"
            except Exception:
                body_f = _get_font(body_p, f_size)
                sym_f = _get_font(noto_sym2, int(round(f_size * np_rng.uniform(0.95, 1.12))))
                apoth_f = _get_font(py_rng.choice(apoth_paths or [noto_sym2]), int(round(f_size * np_rng.uniform(0.95, 1.10))))
                mask, _by = _render_alchemical_line(text, body_f, sym_f, apoth_f, np_rng, handwritten_sym_prob=0.92)
                used_mode = "legacy_pil"
        else:
            body_f = _get_font(py_rng.choice(body_paths), f_size)
            sym_f = _get_font(noto_sym2, int(round(f_size * np_rng.uniform(0.95, 1.12))))
            apoth_f = _get_font(py_rng.choice(apoth_paths or [noto_sym2]), int(round(f_size * np_rng.uniform(0.95, 1.10))))
            mask, _by = _render_alchemical_line(text, body_f, sym_f, apoth_f, np_rng, handwritten_sym_prob=0.92)
            used_mode = "legacy_pil"

        render_mode_counts[used_mode] += 1
        mh, mw = mask.shape[:2]
        # Respect PP-OCRv6 max-width <= 1024 px rule
        if mw > 980:
            sc = 980.0 / float(mw)
            mask = cv2.resize(mask, (980, max(28, int(round(mh * sc)))), interpolation=cv2.INTER_AREA)
            mh, mw = mask.shape[:2]

        canvas, _sub_src = make_substrate_canvas(
            max(44, mh + 12),
            max(120, mw + 16),
            style="rubric_lombardic",
            seed=seed + i * 3,
            use_real_swatches=use_real_swatches,
            substrate_library_dir=substrate_lib,
        )
        ch_h, ch_w = canvas.shape[:2]
        full_mask = np.zeros((ch_h, ch_w), dtype=np.uint8)
        y0 = max(0, (ch_h - mh) // 2)
        x0 = max(0, (ch_w - mw) // 2)
        full_mask[y0 : y0 + mh, x0 : x0 + mw] = mask

        ink_kind = "vermilion" if (bucket == "gap_closer" and np_rng.random() < 0.25) else ("dark_sepia" if np_rng.random() < 0.55 else "iron_gall")
        ink_bgr = _sample_ink_color(ink_kind, np_rng)
        img = _organic_ink_blend(
            canvas,
            full_mask,
            ink_bgr,
            np_rng,
            wobble_px=float(np_rng.uniform(0.32, 0.72)),
            ink_density=float(np_rng.uniform(0.84, 0.96)),
        )

        if np_rng.random() < 0.25:
            img = _draw_ruling_lines(img, np_rng, add_vertical=(np_rng.random() < 0.2))
        if np_rng.random() < 0.45:
            img, _ = apply_corner_ink_bleed(img, steps=int(np_rng.integers(1, 3)), bleed_strength=float(np_rng.uniform(0.22, 0.48)), seed=seed + i * 7)
        if np_rng.random() < 0.18:
            img, _ = apply_ink_droplets(img, n_droplets=int(np_rng.integers(1, 4)), n_blots=0, seed=seed + i * 13)
        if np_rng.random() < 0.22:
            img, _ = apply_subtle_water_and_dirt_stains(img, n_stains=1, strength=float(np_rng.uniform(0.12, 0.26)), foxing_specks=int(np_rng.integers(2, 7)), seed=seed + i * 19)

        stem = f"alch_{i:05d}_{bucket}"
        img_fp = lines_dir / f"{stem}.jpg"
        gt_fp = lines_dir / f"{stem}.gt.txt"
        cv2.imwrite(str(img_fp), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        gt_fp.write_text(text + "\n", encoding="utf-8", newline="\n")

        template_counts[bucket] += 1
        for ch_c in text:
            if ch_c in ALL_TARGET_SYMBOLS:
                symbol_counts[ch_c] += 1

        if len(qc_samples) < 28 and (i % max(1, n_lines // 28) == 0):
            qc_samples.append((f"[{bucket}|{used_mode}] {text}", img))

    # Build visual QC contact sheet (mandatory Recipe D visual QC gate!)
    qc_path = out_dir / "qc_alchemical_symbols_sheet.jpg"
    row_h = 84
    sheet_w = 1280
    sheet = np.full((max(1, len(qc_samples)) * row_h + 24, sheet_w, 3), 245, dtype=np.uint8)
    pil_sheet = Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil_sheet)
    lbl_font = _get_font(fallback_body_ttf, 15)
    for idx, (lbl, im_bgr) in enumerate(qc_samples):
        y = 12 + idx * row_h
        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        ih, iw = im_rgb.shape[:2]
        sc = min(1.0, 56.0 / max(1, ih), (sheet_w - 30) / max(1, iw))
        nw, nh = max(20, int(round(iw * sc))), max(18, int(round(ih * sc)))
        im_rs = Image.fromarray(im_rgb).resize((nw, nh), Image.Resampling.LANCZOS)
        dr.text((14, y), lbl[:115], fill=(30, 30, 35), font=lbl_font)
        pil_sheet.paste(im_rs, (14, y + 22))
    pil_sheet.save(qc_path, quality=88)

    summary = {
        "n_lines": n_lines,
        "seed": seed,
        "render_mode": render_mode,
        "render_mode_counts": dict(render_mode_counts),
        "plotter_stroke_fonts_loaded": len(plotter_banks),
        "skeleton_body_fonts_loaded": len(skel_body_banks),
        "vectorized_real_glyph_stats": real_vec_stats,
        "license": "Apache-2.0 / CC-BY-4.0 swatches / Public-Domain Hershey / OFL-1.1 EMS & Google fonts (100% commercial-safe)",
        "template_counts": dict(template_counts),
        "symbol_counts": dict(symbol_counts.most_common()),
        "missing_target_symbols": [s for s in ALL_TARGET_SYMBOLS if symbol_counts.get(s, 0) == 0],
        "qc_sheet": str(qc_path),
    }
    (out_dir / "training_mix_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
