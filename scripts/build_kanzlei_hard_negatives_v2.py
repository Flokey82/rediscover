#!/usr/bin/env python3
"""Generate 1,200 targeted Synth Lab v2 Hard-Negative lines closing empirical 1500-1580 HTR blind spots.

Directly calibrated from `data/eval/cross_corpus_htr_error_audit.json` across Ludwig V. (1526-1544),
Fuggerzeitungen (1568-1580), and Bavarikon (1598-1799):
  1. Arcless-`u` vs. `n` minim pairs (`kraut`, `rauten`, `augen`, `aus`, `thu`, `dovon`, `bulluer`,
     `feucht`, `brauchen`, `leuten`, `haupt`, `auch`, `nit` — rendered across diverse OFL cursive/Bastarda fonts).
  2. 16c short/round `r` after `u/ü` (`für`, `wurtz`, `wurtzell`, `schelwurtz`, `schwartzen`, `drei`).
  3. Roman numeral `j / ij / iij / iiij / vj / vij / ix` + units (`j lot`, `j hantuoll`, `j qt`, `ij moß`).
  4. Initial `s`/`d` (`so soll`, `soll man`) + medical/botanical capitals (`Electuarium`, `Gipffell`, `Quennell`).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.synthetic.rubric_apothecary import (
    synthesize_apothecary_formula_line,
    synthesize_rubric_heading_line,
    synthesize_rubric_initial_line,
)
from wave6_ppocrv6_engine import run_wsl, win_to_wsl

OUT_DIR = ROOT / "data/ft_kanzlei_comm_v2/hard_negatives_1200"
ARROW_PATH = ROOT / "data/ft_kanzlei_comm_v2/kanzlei_arcless_u_short_r_synth.arrow"

_UNITS = ["lot", "hantuoll", "handtuoll", "qt", "qtl", "quintlin", "moß", "mos", "löffell voll", "firtell", "pfundt"]
_ROMANS = ["j", "ij", "iij", "iiij", "v", "vj", "vij", "viij", "ix", "x"]
_HERBS_MINIM = [
    "rauten", "rauten wasser", "kraut", "schelwurtz", "alant wurtzell", "bappell wurtzell",
    "rettich wurtz", "bibernell wurtzell", "diptam wurtzell", "tormentill wurtzell",
    "weckolter gipffell", "schwartzen pfeffer", "schwartze wurtz", "salbey bletter",
    "augen trost", "fenchell kraut", "wermut kraut", "guten wein", "baumöl", "rosen wasser",
]
_AILMENTS = [
    "für die augen", "für böß augen", "für fell in augen", "für das haupt", "für den husten",
    "für die pestelentz", "für das fieber", "für böß geschwer", "für vergifft", "für das bluten",
    "für den schmertzen", "für die wunden", "für den stein", "für die gicht",
]

_HARD_TEMPLATES = [
    # Arcless-u + für + wurtzell + Roman j
    "Für {ail}: nim {r1} {u1} {h1} vnd {r2} {u2} {h2}, thu es zusamen in ein glas.",
    "So soll man nehmen {r1} {u1} {h1}, stoß es klain zu bulluer vnd brauch es aus wein.",
    "Diese wurtzell vnd das kraut soll man brauchen für alle gebresten der augen.",
    "Nim rauten vnd schelwurtz, jedes {r1} {u1}, siede es bis der dritte thaile aus gehet.",
    "Dovon gib dem siechen menschen {r1} {u1} zu trincken, es hilfft auch alten leuten gar wol.",
    "Mache das ertrich feucht mit rauten wasser, thu es in ein glaß vnd behalt es sauber.",
    "Ein gudt bulluer für die augen: nim {h1} {r1} {u1} vnd {h2} {r2} {u2}, reib es klain.",
    "So soll der mensch nit kalten wein trincken, sondern warmes kraut wasser brauchen.",
    "Aus dieser wurtzell macht man ein edel Electuarium, dovon nim morgens {r1} {u1}.",
    "Bren ein schwartze wurtz zu bulluer, blos es in die augen, das fell vergeth dovon.",
    "Für das haupt vnd die augen: {h1} mit {h2} gestossen, leg es feucht vff den schaden.",
    "Welcher das fieber hodt, der thu {r1} {u1} {h1} in guten wein vnd brauch es drei dage.",
    "Vnd was dovon über bleibt, das thu in ein sauber büchsen, es hilfft nit allein dem haupt.",
    "Nim weckolter gipffell {r1} {u1}, schelwurtz, rauten, salbe bade vnd ein Electuarium zusamen.",
    "℞ {h1} ʒ {r1}, {h2} ℥ {r2}, ana ℈ {r1}; dovon thu {r1} {u1} aus warmem rosen wasser.",
    "Quennell, Quidten, Wasserpfeffer, Rittersporn, Hirß Zungenn — jedes {r1} {u1} für den husten.",
]

_HEADINGS = [
    "Für die Augen.", "Für das Haupt.", "Für die Pestelentz.", "Für den Husten.",
    "Für böß Geschwer.", "Electuarium.", "Schelwurtz.", "Rauten kraut.", "Alantwurtzell.",
    "Bappelln.", "Spießglaß.", "Quidten.", "Quennell.", "Weckolter gipffell.",
    "Ein gudt bulluer für die augen", "Wie man lassen soll für die Pestelentz",
]


def main() -> int:
    t0 = time.time()
    lines_dir = OUT_DIR / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(1544)

    n_total = 1200
    paths_wsl: list[str] = []
    counts = Counter()

    for idx in range(n_total):
        s_i = 90000 + idx
        if idx % 10 == 0:
            txt = _HEADINGS[idx // 10 % len(_HEADINGS)]
            res = synthesize_rubric_heading_line(txt, seed=s_i, use_real_swatches=True)
            counts["heading"] += 1
        elif idx % 8 == 0:
            txt = f"{rng.choice(['Electuarium', 'Gipffell', 'Quennell', 'Quidten', 'Schelwurtz', 'Rauten', 'Wurtzell', 'Augentrost'])} · {rng.choice(_AILMENTS)}"
            res = synthesize_rubric_initial_line(txt, seed=s_i, use_real_swatches=True)
            counts["initial"] += 1
        else:
            tmpl = _HARD_TEMPLATES[idx % len(_HARD_TEMPLATES)]
            txt = tmpl.format(
                ail=rng.choice([a.replace("für ", "") for a in _AILMENTS]),
                r1=rng.choice(_ROMANS),
                r2=rng.choice(_ROMANS),
                u1=rng.choice(_UNITS),
                u2=rng.choice(_UNITS),
                h1=rng.choice(_HERBS_MINIM),
                h2=rng.choice(_HERBS_MINIM),
            )
            res = synthesize_apothecary_formula_line(txt, seed=s_i, use_real_swatches=True)
            counts["hard_prose"] += 1

        img = res["image"]
        gt = unicodedata.normalize("NFC", res["text"])
        fp = lines_dir / f"hn2_{idx:04d}.jpg"
        cv2.imwrite(str(fp), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        fp.with_suffix(".gt.txt").write_text(gt + "\n", encoding="utf-8")
        paths_wsl.append(win_to_wsl(fp))

    print(f"Generated {len(paths_wsl)} hard-negative lines ({dict(counts)}) in {time.time()-t0:.1f}s", flush=True)
    lst = OUT_DIR / "files_wsl.txt"
    lst.write_text("\n".join(paths_wsl) + "\n", encoding="utf-8", newline="\n")
    rc, out = run_wsl(
        f"~/kraken-venv/bin/ketos -v --workers 4 compile -f path -o {win_to_wsl(ARROW_PATH)!r} -F {win_to_wsl(lst)!r}",
        timeout=600,
    )
    if rc != 0 or not ARROW_PATH.exists():
        raise RuntimeError(f"ketos compile failed (rc={rc}):\n{out[-1200:]}")
    print(f"DONE! {ARROW_PATH.name} ({ARROW_PATH.stat().st_size/1e6:.1f} MB, {len(paths_wsl)} lines) in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
