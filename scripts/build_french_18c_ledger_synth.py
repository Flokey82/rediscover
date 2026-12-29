#!/usr/bin/env python3
"""Generate 2,200 targeted Synth Lab lines for 18th-Century French Maritime Cursive & Old Regime Ledgers.

Directly targets the empirical blind spots spotted on `pp_fre_a60f313f-b_p01.jpg` (1744 French Prize Papers
cargo sales ledger) and 18c maritime records:
  1. Handwritten Old Regime ledger amounts & currency spacers (`67625 lt`, `1397 ,, 10`, `887 ,, 16 9`,
     `7584 17 4`, `2650 ,, 12 ,, 10`, `154594 lt 1 / 8 d`, `28139 ,, 7 ,, 6`, `182733 lt 9 / 2 d`,
     mixed fractions `653 ¾`, `12 ½`, `45 ¼`, `£ 14 5s 6d`, `fl 320 : 15 : 8`).
  2. 18th-century French maritime cargo entries heavy on French `r` clusters (`baril`, `Farinne`,
     `Frontignan`, `graves`, `argenterie`, `Chaudiere`, `miroirs`, `marchandises`, `navire`, `corsaire`,
     `Saint-Domingue`, `Bordeaux`, `Le Havre`, `Nantes`, `Marseille`).
  3. Subtle dotted leaders, faint vertical ledger rules, real CC-BY-4.0 Hann-quilted paper swatches,
     and physics-grounded ink aging (`archival_artifacts.py`).
"""
from __future__ import annotations

import json
import random
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.synthetic.archival_artifacts import (
    apply_corner_ink_bleed,
    apply_ink_droplets,
    apply_subtle_water_and_dirt_stains,
)
from rediscover.ocr.synthetic.illuminated_initials import (
    _DEFAULT_SUBSTRATE_LIB,
    _GLYPHFLOW_DIR,
    make_substrate_canvas,
)
from wave6_ppocrv6_engine import run_wsl, win_to_wsl

OUT_DIR = ROOT / "data/ft_french_18c_maritime/synth_ledger_2200"
ARROW_OUT = ROOT / "data/ft_french_18c_maritime/french_18c_ledger_synth.arrow"

_UNITS_FR = [
    "bques", "baril", "barils", "demy barils", "btles", "caisses", "Caisses",
    "Paniers", "Freguins", "demy Freguins", "ancres", "Flacons", "Pieces",
    "Caves", "demy Caves", "douzaines", "balles", "sacs", "tonneaux", "quintaux", "lt",
]

_GOODS_FR = [
    "vin Rouge", "Farinne", "vin Blanc", "Frontignan", "vin Blanc de graves",
    "Liqueurs", "vin St Laurans", "anizette", "boeuf sallé", "chandelle",
    "Petit sallé", "Larder", "Plancher Lard", "artichaux", "bougie",
    "boeure", "Cervelat", "Eau de vie", "Fruit a LEau de vie",
    "Fromage de gruyere", "Ferements", "huille d'olive", "Jambons",
    "Langues Fourees", "Langues de boeuf", "Saumon", "Suif", "Savon",
    "Amandes", "argenterie", "bagues Dor", "etuits de Chagrin",
    "Manchettes brodées", "Parasols de damas garnys en or", "Souliers",
    "bas de treme pour homme", "Castors pour D'espagne", "cuilleres a Caffé",
    "Colliers Grenat", "miroirs", "Serviettes avec Leur Nappe",
    "allambics & Leur Chaudiere", "Sucre brut", "Caffé de St Domingue",
    "Indigo fin", "Cacao de Caraque", "Toiles de Bretagne", "Draps d'Elbeuf",
    "Cordages & Goudron", "Poudre a Canon", "Fers & Ancres",
]

_PROSE_FR = [
    "Estat De La vente que Jay Faite Jusques a ce Jour,",
    "Vente De La Pacotille embarquée sur le navire Le Saint-Pierre",
    "Extrait des Registres d'Enterrement de la paroisse Ste Rose de Léogâne",
    "Facture des marchandises chargées à Bordeaux pour le Cap Français",
    "Connoissement pour compte & risque de Messieurs les armateurs de Nantes",
    "Le capitaine déclare avoir reçu sous le franc tillac de son navire",
    "Suivant le compte arrêté ce jour en livres tournois, sols et deniers",
    "Pour solde de tout compte entre le sieur Dupré et le capitaine Moreau",
    "Déclaration faite au greffe de l'Amirauté de Marseille le 14 juillet 1744",
    "Marchandises sauvées du naufrage et vendues à l'encan par ordre du Roi",
    "A Monsieur Jean-Louis Abeille négociant au Cap Français Isle St Domingue",
    "Roll of Equipage of the Galliot la Louise Angelique of Havre built in 1739",
    "Cattoene Lywaten, Baftas divers, Cassa Bengale, Gingans divers, Amsterdam",
    "y procurar su venta a dinero de contado y nada fiado en la Primera flota",
]

_FRACTIONS = ["¼", "½", "¾"]


def _discover_cursive_fonts() -> list[Path]:
    fonts: list[Path] = []
    # Strictly commercial-safe OFL cursive/italic/serif fonts from our Synth Lab font library
    preferred_keys = (
        "fell", "garamond", "fondamento", "almendra", "cardo", "cormorant",
        "dancing", "greatvibes", "parisienne", "sacramento", "tangerine",
        "allura", "alexbrush", "caveat", "kalam", "satisfy", "courgette",
        "marck", "badscript", "petit", "italianno", "herr", "monsieur",
        "pinyon", "rouge", "noto", "italic",
    )
    for d in (_GLYPHFLOW_DIR, ROOT / "data/fonts"):
        if not d.exists():
            continue
        for fp in list(d.rglob("*.ttf")) + list(d.rglob("*.otf")):
            nm = fp.stem.lower()
            if any(k in nm for k in preferred_keys) and "unifraktur" not in nm and "gotisch" not in nm:
                fonts.append(fp)
    if not fonts:
        fonts = list(_GLYPHFLOW_DIR.glob("*.ttf"))
    return sorted(set(fonts))


def _gen_amount_text(rng: random.Random) -> str:
    mode = rng.random()
    major = rng.choice([
        rng.randint(12, 999),
        rng.randint(1000, 9999),
        rng.randint(10000, 99999),
        rng.randint(100000, 299999),
    ])
    minor = rng.randint(1, 19)
    sub = rng.randint(1, 11)
    if mode < 0.25:
        suffix = rng.choice(["", " lt", " ₶", ".", " ."])
        return f"{major}{suffix}"
    elif mode < 0.55:
        sep = rng.choice([" ,, ", "..", " . ", " ", ",, "])
        end = rng.choice(["", ".", "..", "—"])
        return f"{major}{sep}{minor}{end}"
    elif mode < 0.82:
        sep = rng.choice([" ,, ", " ", "..", " . "])
        sep2 = rng.choice([" ", " ,, ", " / ", "."])
        return f"{major}{sep}{minor}{sep2}{sub}"
    elif mode < 0.92:
        # Grand total / brace style (`154594 lt 1 / 8 d`, `182733 lt 9 / 2 d`)
        return f"{major} lt {minor} / {sub} d"
    else:
        # English/Dutch maritime currency style
        if rng.random() < 0.5:
            return f"£ {major} : {minor} : {sub}"
        return f"fl {major} : {minor} : {rng.randint(1, 15)}"


def _gen_cargo_line(rng: random.Random) -> str:
    qty = rng.choice([
        str(rng.randint(1, 99)),
        str(rng.randint(100, 2999)),
        f"{rng.randint(10, 999)} {rng.choice(_FRACTIONS)}",
    ])
    unit = rng.choice(_UNITS_FR)
    good = rng.choice(_GOODS_FR)
    sep = rng.choice([" ", ". ", " "])
    return f"{qty}{sep}{unit} {good}"


def _render_line(
    text: str,
    font_path: Path,
    rng: random.Random,
    *,
    add_faint_rule: bool = False,
    add_trailing_dots: bool = False,
) -> np.ndarray:
    font_size = rng.randint(28, 44)
    try:
        font = ImageFont.truetype(str(font_path), font_size)
    except Exception:
        font = ImageFont.load_default()

    # Measure text
    dummy = Image.new("L", (16, 16), 255)
    dr0 = ImageDraw.Draw(dummy)
    bb = dr0.textbbox((0, 0), text, font=font)
    tw = max(40, bb[2] - bb[0])
    th = max(22, bb[3] - bb[1])

    pad_l = rng.randint(14, 34)
    pad_r = rng.randint(18, 64) if add_trailing_dots else rng.randint(14, 36)
    pad_t = rng.randint(12, 22)
    pad_b = rng.randint(12, 22)
    W = min(1024, tw + pad_l + pad_r)
    H = max(48, th + pad_t + pad_b)

    # Real CC-BY-4.0 Hann-quilted paper substrate!
    bg_bgr, _ = make_substrate_canvas(
        H,
        W,
        style=rng.choice(["kadelle_kanzlei", "latin_parchment"]),
        seed=rng.randint(1, 999999),
        use_real_swatches=True,
    )
    img = Image.fromarray(cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB), mode="RGB")
    dr = ImageDraw.Draw(img)

    # Optional faint ledger vertical rule or horizontal guide line
    if add_faint_rule:
        rc = (rng.randint(155, 195), rng.randint(145, 185), rng.randint(135, 175))
        if rng.random() < 0.6:
            rx = rng.randint(int(W * 0.72), max(int(W * 0.73), W - 8))
            dr.line([(rx, 0), (rx, H)], fill=rc, width=1)
        else:
            ry = H - pad_b + rng.randint(2, 6)
            dr.line([(0, ry), (W, ry)], fill=rc, width=1)

    # Authentic iron-gall sepia / charcoal ink
    ink = (
        rng.randint(28, 68),
        rng.randint(22, 56),
        rng.randint(18, 46),
    )
    x_pos = pad_l - bb[0]
    y_pos = pad_t - bb[1]
    dr.text((x_pos, y_pos), text, font=font, fill=ink)

    # Optional faint dotted leader trail to the right (NOT included in GT text!)
    if add_trailing_dots and (pad_l + tw + 12) < (W - 8):
        dot_y = pad_t + int(th * 0.78)
        for dx in range(pad_l + tw + 6, W - 4, rng.randint(4, 6)):
            dr.point((dx, dot_y), fill=(ink[0] + 45, ink[1] + 45, ink[2] + 45))

    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # Mild cursive slant shear (authentic 18c right-leaning italic/cursive hands)
    if rng.random() < 0.55:
        shear = rng.uniform(-0.18, 0.04)
        M = np.array([[1.0, shear, -shear * H * 0.5], [0.0, 1.0, 0.0]], dtype=np.float32)
        bgr = cv2.warpAffine(bgr, M, (W, H), borderMode=cv2.BORDER_REPLICATE)

    # Physics-grounded ink aging (CA corner ink bleed + subtle archival patina)
    if rng.random() < 0.70:
        bgr, _ = apply_corner_ink_bleed(bgr, steps=rng.choice([2, 3]), bleed_strength=rng.uniform(0.35, 0.65), seed=rng.randint(1, 999999))
    if rng.random() < 0.35:
        bgr, _ = apply_subtle_water_and_dirt_stains(bgr, n_stains=1, strength=rng.uniform(0.15, 0.32), foxing_specks=rng.randint(4, 12), seed=rng.randint(1, 999999))
    return bgr


def main() -> int:
    t0 = time.time()
    rng = random.Random(174407)
    lines_dir = OUT_DIR / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)
    fonts = _discover_cursive_fonts()
    print(f"[SYNTH] Discovered {len(fonts)} calligraphic/cursive/serif fonts", flush=True)

    n_total = 2200
    paths_wsl: list[str] = []
    counts = Counter()

    for idx in range(n_total):
        r = rng.random()
        if r < 0.44:
            txt = _gen_amount_text(rng)
            bucket = "amount_ledger"
            add_rule = rng.random() < 0.45
            add_dots = False
        elif r < 0.84:
            txt = _gen_cargo_line(rng)
            bucket = "cargo_item"
            add_rule = rng.random() < 0.25
            add_dots = rng.random() < 0.35
        else:
            base = rng.choice(_PROSE_FR)
            # Random 4-9 word window for line-length diversity
            toks = base.split()
            if len(toks) > 7 and rng.random() < 0.4:
                st = rng.randint(0, max(0, len(toks) - 5))
                txt = " ".join(toks[st : st + rng.randint(4, 8)])
            else:
                txt = base
            bucket = "maritime_prose"
            add_rule = False
            add_dots = False

        txt = unicodedata.normalize("NFC", txt.strip())
        fp = rng.choice(fonts)
        bgr = _render_line(txt, fp, rng, add_faint_rule=add_rule, add_trailing_dots=add_dots)
        out_p = lines_dir / f"fr18_synth_{idx:05d}.png"
        cv2.imencode(".png", bgr)[1].tofile(str(out_p))
        out_p.with_suffix(".gt.txt").write_text(txt, encoding="utf-8")
        paths_wsl.append(win_to_wsl(out_p))
        counts[bucket] += 1

    print(f"[SYNTH] Generated {n_total} lines in {time.time()-t0:.1f}s: {dict(counts)}", flush=True)
    list_file = OUT_DIR / "synth_paths.txt"
    list_file.write_text("\n".join(paths_wsl) + "\n", encoding="utf-8")
    cmd = f"~/kraken-cuda-venv/bin/ketos compile -f path -F '{win_to_wsl(list_file)}' -o '{win_to_wsl(ARROW_OUT)}'"
    print(f"[COMPILE] Compiling -> {ARROW_OUT.name}...", flush=True)
    run_wsl(cmd)
    print(f"DONE -> {ARROW_OUT} ({ARROW_OUT.stat().st_size/1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
