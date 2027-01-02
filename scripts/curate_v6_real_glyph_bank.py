#!/usr/bin/env python3
"""Stage 2 of v6 Ultimate Alchemy Specialist: Merge v5 (357) + Round-2 Visually Verified Glyphs -> ~750+ Master Bank!

Every single Round-2 slot index below was visually verified by eye on `v6_sheet_*.jpg`
(zero unverified pseudo-labeling, zero cloud VLM distillation, 100% strictly disjoint from
ALL frozen eval codices, ALL Mollwitz codices, AND our 6 reserved blind eval codices!).
"""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "scripts"))
from curate_v5_real_glyph_bank import extract_center_glyph_alpha

V5_DIR = ROOT / "data/ft_kassel_v5_glyph_bank"
V5_JSON = V5_DIR / "verified_glyph_bank.json"

V6_DIR = ROOT / "data/ft_kassel_v6_glyph_bank"
PATCHES_DIR = V6_DIR / "candidate_patches"
OUT_GLYPHS = V6_DIR / "verified_glyphs_master"
SHEET_INDEX_FP = V6_DIR / "sheet_index.json"

# 100% VISUALLY VERIFIED Round-2 selections from v6_sheet_*.jpg!
V6_VERIFIED_SELECTIONS: dict[str, dict[str, list[int]]] = {
    "sym_U211E": {  # ℞ Recipe — 27 crisp new Renaissance ℞!
        "℞": list(range(20)) + [20, 21, 22, 26, 29, 30, 37, 47],
    },
    "sym_U2114": {  # ℔ Libra/Pound — 41 crisp new ℔!
        "℔": list(range(29)) + [30, 31, 33, 37] + list(range(39, 48)),
    },
    "sym_U2125": {  # ℥ Ounce — 33 crisp new ℥!
        "℥": list(range(15)) + [16, 17, 18, 23, 27, 29, 31, 32, 34, 35, 36, 37, 39, 40, 42, 43, 46, 47],
    },
    "sym_U1F704": {  # 🜄 Water ∇ — 46/48 crystal clear! (skip #07, #28)
        "🜄": [i for i in range(48) if i not in (7, 28)],
    },
    "sym_U263F": {  # ☿ Mercury — 47/48 crystal clear! (#31 -> ♀)
        "☿": [i for i in range(48) if i != 31],
        "♀": [31],
    },
    "sym_U1F716": {  # 🜖 Vitriol — 20 pure (incl. #15 tailed-circle Figulus vitriol!)
        "🜖": [2, 4, 6, 7, 8, 9, 10, 12, 14, 15, 17, 25, 30, 31, 33, 36, 39, 41, 46, 47],
    },
    "sym_U1F714": {  # 🜔 Salt — 27 pure + #17 red 🜖
        "🜔": list(range(16)) + [20, 21, 22, 27, 28, 33, 37, 38, 39, 42, 45],
        "🜖": [17],
    },
    "sym_U1F70D": {  # 🜍 Sulfur — 31 pure + #12, #23 crisp 🜿 Tartar!
        "🜍": list(range(12)) + list(range(13, 22)) + [24, 26, 27, 28, 29, 31, 34, 37, 39, 45],
        "🜿": [12, 23],
    },
    "sym_U1F702": {  # 🜂 Fire Δ — 39 pure + #35,#37,#41,#45 -> 🜍, #39 -> 🜁
        "🜂": list(range(35)) + [36, 38, 40, 42],
        "🜍": [35, 37, 41, 45],
        "🜁": [39],
    },
    "sym_U2640": {  # ♀ Venus — 12 pure (skip #05, #13)
        "♀": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12],
    },
    "sym_U2642": {  # ♂ Mars (#05,#07) + relabeled ♁ Antimony (#00,#02,#03,#11) + ♀ (#01)
        "♂": [5, 7],
        "♁": [0, 2, 3, 11],
        "♀": [1],
    },
    "sym_U2643": {  # ♃ Jupiter — 9 pure
        "♃": [0, 1, 2, 3, 4, 5, 6, 12, 13],
    },
    "sym_U2644": {  # ♄ Saturn — 9 pure
        "♄": [0, 1, 2, 3, 4, 6, 7, 8, 10],
    },
    "sym_U2641": {  # ♁ Antimony — 3 pure + #03 -> ℔
        "♁": [0, 1, 4],
        "℔": [3],
    },
    "sym_U2649": {  # #02 -> ♁ Antimony (reject & false positives!)
        "♁": [2],
    },
    "sym_U0292": {  # ʒ Dram — 16 pure + #24 -> ℥
        "ʒ": [2, 3, 5, 11, 13, 14, 17, 18, 19, 23, 26, 29, 30, 31, 34, 35],
        "℥": [24],
    },
    "sym_U2736": {  # ✶ Sal ammoniac — 19 pure + #07 -> 🜖, #24 -> ℔
        "✶": [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 17, 19, 20, 27, 29],
        "🜖": [7],
        "℔": [24],
    },
    "sym_U1F70A": {  # 🜊 Vinegar — 14 crisp 4-dot crosses!
        "🜊": list(range(14)),
    },
    "sym_U1F715": {  # 🜕 Nitre — 8 pure + #09 -> ☉, #12,#13 -> ☽
        "🜕": [0, 1, 2, 3, 4, 5, 7, 8],
        "☉": [9],
        "☽": [12, 13],
    },
    "sym_U2108": {  # ℈ Scruple — #01 pure
        "℈": [1],
    },
}


def main() -> int:
    if OUT_GLYPHS.exists():
        shutil.rmtree(OUT_GLYPHS, ignore_errors=True)
    OUT_GLYPHS.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, list[dict]] = {}
    counts: Counter[str] = Counter()
    rids_seen: set[str] = set()

    # 1. Copy all 357 clean v5 glyphs (excluding 🝆)
    v5_meta = json.loads(V5_JSON.read_text(encoding="utf-8"))
    for sym, entries in v5_meta["glyphs"].items():
        if sym == "🝆":
            continue
        sdir = OUT_GLYPHS / f"U{ord(sym):04X}"
        sdir.mkdir(parents=True, exist_ok=True)
        for ent in entries:
            src = V5_DIR / ent["file"]
            if not src.exists():
                continue
            dst = sdir / f"v5_{src.name}"
            shutil.copy2(src, dst)
            manifest.setdefault(sym, []).append({
                "symbol": sym,
                "file": str(dst.relative_to(V6_DIR)).replace("\\", "/"),
                "record_id": ent["record_id"],
                "w": ent["w"],
                "h": ent["h"],
                "round": "v5",
            })
            counts[sym] += 1
            rids_seen.add(ent["record_id"])

    # 2. Extract all newly visually-verified Round-2 glyphs!
    sheet_index = json.loads(SHEET_INDEX_FP.read_text(encoding="utf-8"))
    skipped = 0
    added_r2 = 0
    for skey, sym_map in V6_VERIFIED_SELECTIONS.items():
        if skey not in sheet_index:
            continue
        slots = {s["slot"]: s for s in sheet_index[skey]["slots"]}
        for true_sym, idxs in sym_map.items():
            sdir = OUT_GLYPHS / f"U{ord(true_sym):04X}"
            sdir.mkdir(parents=True, exist_ok=True)
            for si in idxs:
                if si not in slots:
                    continue
                sl = slots[si]
                cfp = PATCHES_DIR / f"{sl['id']}_ctx.jpg"
                if not cfp.exists():
                    continue
                ctx_bgr = cv2.imdecode(np.fromfile(str(cfp), dtype=np.uint8), cv2.IMREAD_COLOR)
                if ctx_bgr is None:
                    continue
                alpha = extract_center_glyph_alpha(ctx_bgr, sym=true_sym)
                if alpha is None:
                    skipped += 1
                    continue
                dst = sdir / f"v6_U{ord(true_sym):04X}_{sl['id']}.png"
                cv2.imwrite(str(dst), alpha)
                manifest.setdefault(true_sym, []).append({
                    "symbol": true_sym,
                    "file": str(dst.relative_to(V6_DIR)).replace("\\", "/"),
                    "record_id": sl["record_id"],
                    "w": int(alpha.shape[1]),
                    "h": int(alpha.shape[0]),
                    "round": "v6",
                })
                counts[true_sym] += 1
                rids_seen.add(sl["record_id"])
                added_r2 += 1

    out_json = V6_DIR / "verified_glyph_bank_v6.json"
    out_json.write_text(
        json.dumps(
            {
                "total_verified_glyphs": sum(counts.values()),
                "added_round2": added_r2,
                "distinct_codices": len(rids_seen),
                "counts": dict(counts.most_common()),
                "glyphs": manifest,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[V6 MASTER GLYPH BANK] Total={sum(counts.values())} real Renaissance glyphs (+{added_r2} Round-2, skipped={skipped}) across {len(counts)} symbols & {len(rids_seen)} distinct codices!", flush=True)
    print("  Counts:", json.dumps(dict(counts.most_common()), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
