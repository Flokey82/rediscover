#!/usr/bin/env python3
"""Stage 2 of v5 Ultimate Alchemy Specialist: Build 100%-Visually-Verified Real-Ink Glyph Patch Bank.

Uses ONLY the exact slot indices visually verified by eye on the Stage 1 contact sheets
(zero unverified pseudo-labeling, zero cloud VLM distillation, 100% strictly disjoint codices).
Extracts each real Renaissance glyph cleanly from the center of its `*_ctx.jpg` using RGB-distance
from local paper tone (preserving both dark iron-gall AND vermilion red rubrication!) + centered
multi-component grouping (keeping dots/bars/horns while rejecting neighboring letters & line-above
descenders). Saves a mandatory visual QC sheet `qc_extracted_real_glyph_bank.jpg`.
"""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
BANK_DIR = ROOT / "data/ft_kassel_v5_glyph_bank"
PATCHES_DIR = BANK_DIR / "candidate_patches"
OUT_GLYPHS_DIR = BANK_DIR / "verified_glyphs"
SHEET_INDEX_FP = BANK_DIR / "sheet_index.json"

# 100% VISUALLY VERIFIED slot selections from review_sheets/*.jpg!
# Format: sheet_key -> {true_unicode_symbol: [verified_slot_indices]}
VERIFIED_SELECTIONS: dict[str, dict[str, list[int]]] = {
    "sym_U2609": {  # ☉ Gold/Sun — 40/40 crystal clear!
        "☉": list(range(40)),
    },
    "sym_U263F": {  # ☿ Mercury — 37/40 crystal clear (skip #26, #37, #38)
        "☿": [i for i in range(40) if i not in (26, 37, 38)],
    },
    "sym_U1F704": {  # 🜄 Water ∇ — 29/29 crystal clear!
        "🜄": list(range(29)),
    },
    "sym_U1F702": {  # 🜂 Fire Δ — 31 pure Δ + relabeled #35 -> 🜍, #33 -> 🝆
        "🜂": [i for i in range(40) if i not in (22, 25, 28, 30, 31, 33, 35, 36, 37)],
        "🜍": [35],
        "🝆": [33],
    },
    "sym_U1F714": {  # 🜔 Salt ─○─ — 23 pure + relabeled #19 -> ☉, #24 -> 🜖, #28 -> ℞, #29 -> ✶
        "🜔": list(range(18)) + [20, 21, 22, 25, 27],
        "☉": [19],
        "🜖": [24],
        "℞": [28],
        "✶": [29],
    },
    "sym_U1F70D": {  # 🜍 Sulfur — 22 pure + relabeled #21 -> 🜿
        "🜍": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 15, 17, 18, 20, 24, 25, 26, 27, 28, 29],
        "🜿": [21],
    },
    "sym_U1F716": {  # 🜖 Vitriol — 34 pure + relabeled #18, #38 -> 🜕
        "🜖": [i for i in range(40) if i not in (7, 11, 18, 32, 33, 38)],
        "🜕": [18, 38],
    },
    "sym_U211E": {  # ℞ Recipe — 14 crisp real Renaissance ℞!
        "℞": [0, 1, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16],
    },
    "sym_U263D": {  # ☽ Silver/Moon — 31 pure real crescents!
        "☽": [i for i in range(34) if i not in (5, 16, 21)],
    },
    "sym_U2114": {  # ℔ Libra/Pound — 20 crisp real ℔!
        "℔": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 21, 25],
    },
    "sym_U1F70A": {  # 🜊 Vinegar/Acetum — 16 crisp 4-dot crosses!
        "🜊": list(range(14)) + [19, 20],
    },
    "sym_U1F715": {  # 🜕 Nitre — 10 pure + relabeled moons -> ☽, #18 -> ♁, #20 -> ☉
        "🜕": [0, 1, 2, 3, 4, 5, 6, 7, 8, 10],
        "☽": [9, 12, 14, 15, 16, 17, 19],
        "♁": [18],
        "☉": [20],
    },
    "sym_U0292": {  # ʒ Dram — 12 crisp real ʒ!
        "ʒ": [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14],
    },
    "sym_U2736": {  # ✶ Sal ammoniac — 9 pure + relabeled #10, #14 -> 🜊
        "✶": [0, 1, 3, 4, 5, 6, 9, 11, 13],
        "🜊": [10, 14],
    },
    "sym_U2644": {  # ♄ Saturn/Lead — 8 pure real ♄!
        "♄": [0, 1, 2, 3, 6, 7, 8, 10],
    },
    "sym_U2125": {  # ℥ Ounce — 9 crisp real ℥!
        "℥": [0, 1, 2, 4, 5, 6, 7, 8, 9],
    },
    "sym_U2642": {  # Visually verified: these 6 are actually crisp ♁ (Antimony, cross-on-top)!
        "♁": [0, 1, 2, 3, 5, 6],
    },
    "sym_U2108": {  # Visually verified: #00 & #03 are crisp ☿ Mercury!
        "☿": [0, 3],
    },
    "sym_U2640": {  # ♀ Venus/Copper — 4/4 pure!
        "♀": [0, 1, 2, 3],
    },
    "sym_U2643": {  # ♃ Jupiter/Tin — 3/3 pure!
        "♃": [0, 1, 2],
    },
}


def extract_center_glyph_alpha(ctx_bgr: np.ndarray, sym: str = "") -> np.ndarray | None:
    """Extract clean foreground ink alpha mask (uint8 0..255) for the glyph centered in `ctx_bgr`.

    Works on BOTH dark iron-gall ink AND vermilion red rubrication by measuring RGB distance
    from the local paper color, then selecting ONLY the central glyph's connected components while
    strictly rejecting adjacent letters and upper/lower line descenders.
    """
    h, w = ctx_bgr.shape[:2]
    if h < 18 or w < 24:
        return None
    gray = cv2.cvtColor(ctx_bgr, cv2.COLOR_BGR2GRAY)
    hi = gray >= np.percentile(gray, 65)
    paper = np.array([np.median(ctx_bgr[:, :, c][hi]) for c in range(3)], dtype=np.float32)

    diff = ctx_bgr.astype(np.float32) - paper[None, None, :]
    dist = np.sqrt(np.sum(diff * diff, axis=2))

    bg_noise = float(np.percentile(dist, 55))
    fg_peak = float(np.percentile(dist, 98.5))
    if fg_peak - bg_noise < 28.0:
        return None

    thr_lo = bg_noise + 0.26 * (fg_peak - bg_noise)
    thr_hi = bg_noise + 0.84 * (fg_peak - bg_noise)
    alpha = np.clip((dist - thr_lo) / max(10.0, thr_hi - thr_lo), 0.0, 1.0)
    bw = (alpha > 0.28).astype(np.uint8)

    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n_lbl <= 1:
        return None

    cx_mid, cy_mid = w * 0.50, h * 0.50
    best_lbl = -1
    best_score = 1e9
    for lbl in range(1, n_lbl):
        x, y, cw, ch, area = stats[lbl]
        if area < 14:
            continue
        if (y == 0 and (y + ch) < h * 0.34) or ((y + ch) >= h - 1 and y > h * 0.68):
            continue
        ccx, ccy = centroids[lbl]
        dx = abs(ccx - cx_mid)
        dy = abs(ccy - cy_mid)
        if x <= cx_mid <= (x + cw):
            dx *= 0.20
        score = dx + 0.45 * dy - min(area, 220) * 0.03
        if dx <= max(20.0, h * 0.42) and score < best_score:
            best_score = score
            best_lbl = lbl

    if best_lbl < 0:
        return None

    ax, ay, aw, ah, a_area = stats[best_lbl]
    ax0, ay0, ax1, ay1 = ax, ay, ax + aw, ay + ah

    # Strict sibling rule: only merge dots/bars/twin-stems that belong to THIS glyph, NEVER neighbor letters!
    keep_mask = np.zeros_like(bw, dtype=np.uint8)
    keep_mask[labels == best_lbl] = 1
    is_multi = sym in ("℔", "℞", "🜊", "🝆", "☉", "☿", "🜍")
    pad_x = max(4, int(h * (0.12 if is_multi else 0.05)))
    pad_y = max(5, int(h * 0.18))
    max_w_ratio = 1.15 if sym in ("℔", "℞", "🜊", "🝆") else 0.96

    for lbl in range(1, n_lbl):
        if lbl == best_lbl:
            continue
        x, y, cw, ch, area = stats[lbl]
        if area < 3:
            continue
        if (y == 0 and (y + ch) < h * 0.28) or ((y + ch) >= h - 1 and y > h * 0.72):
            continue
        ccx, ccy = centroids[lbl]
        # Inside anchor bbox (e.g. dot inside ☉, bar inside 🜔/🜖/🜕) -> ALWAYS keep!
        inside_anchor = (ax0 - 2 <= ccx <= ax1 + 2) and (ay0 - 2 <= ccy <= ay1 + 2)
        near_box = (x <= ax1 + pad_x) and (x + cw >= ax0 - pad_x) and (y <= ay1 + pad_y) and (y + ch >= ay0 - pad_y)
        new_w = max(ax1, x + cw) - min(ax0, x)
        # For non-inside siblings, require small dot/stroke OR multi-part glyph tightly centered
        size_ok = (area <= a_area * (0.85 if is_multi else 0.42))
        if inside_anchor or (near_box and size_ok and new_w <= max(38, int(h * max_w_ratio)) and abs(ccx - cx_mid) <= max(20.0, h * 0.40)):
            keep_mask[labels == lbl] = 1
            ax0, ay0 = min(ax0, x), min(ay0, y)
            ax1, ay1 = max(ax1, x + cw), max(ay1, y + ch)

    keep_dil = cv2.dilate(keep_mask, np.ones((3, 3), np.uint8), iterations=1)
    clean_alpha = (alpha * keep_dil * 255.0).clip(0, 255).astype(np.uint8)

    ys, xs = np.where(clean_alpha > 18)
    if len(xs) < 15:
        return None
    x0, x1 = max(0, int(xs.min()) - 2), min(w, int(xs.max()) + 3)
    y0, y1 = max(0, int(ys.min()) - 2), min(h, int(ys.max()) + 3)
    crop = clean_alpha[y0:y1, x0:x1]
    ch_o, cw_o = crop.shape[:2]
    # Reject any accidental neighbor-letter merge (too wide) or tiny speck
    max_ar = 1.65 if sym in ("℔", "℞", "🜔", "🜊", "🝆") else 1.42
    if ch_o < 12 or cw_o < 8 or (cw_o / max(1.0, float(ch_o))) > max_ar:
        return None
    return crop


def main() -> int:
    if OUT_GLYPHS_DIR.exists():
        shutil.rmtree(OUT_GLYPHS_DIR, ignore_errors=True)
    OUT_GLYPHS_DIR.mkdir(parents=True, exist_ok=True)

    sheet_index = json.loads(SHEET_INDEX_FP.read_text(encoding="utf-8"))
    manifest: dict[str, list[dict]] = {}
    counts: Counter[str] = Counter()
    qc_items: list[tuple[str, np.ndarray, np.ndarray]] = []
    skipped = 0

    for sheet_key, sym_map in VERIFIED_SELECTIONS.items():
        if sheet_key not in sheet_index:
            continue
        slots_by_idx = {s["slot"]: s for s in sheet_index[sheet_key]["slots"]}
        for true_sym, slot_idxs in sym_map.items():
            sym_dir = OUT_GLYPHS_DIR / f"U{ord(true_sym):04X}"
            sym_dir.mkdir(parents=True, exist_ok=True)
            for si in slot_idxs:
                if si not in slots_by_idx:
                    continue
                slot = slots_by_idx[si]
                ctx_fp = PATCHES_DIR / f"{slot['id']}_ctx.jpg"
                if not ctx_fp.exists():
                    continue
                ctx_bgr = cv2.imdecode(np.fromfile(str(ctx_fp), dtype=np.uint8), cv2.IMREAD_COLOR)
                if ctx_bgr is None:
                    continue
                alpha = extract_center_glyph_alpha(ctx_bgr, sym=true_sym)
                if alpha is None:
                    skipped += 1
                    continue
                out_name = f"U{ord(true_sym):04X}_{slot['id']}.png"
                out_fp = sym_dir / out_name
                cv2.imwrite(str(out_fp), alpha)
                manifest.setdefault(true_sym, []).append({
                    "symbol": true_sym,
                    "file": str(out_fp.relative_to(BANK_DIR)).replace("\\", "/"),
                    "record_id": slot["record_id"],
                    "w": int(alpha.shape[1]),
                    "h": int(alpha.shape[0]),
                })
                counts[true_sym] += 1
                if len(qc_items) < 88:
                    qc_items.append((f"U+{ord(true_sym):04X} ({slot['record_id'][-4:]})", alpha, ctx_bgr))

    (BANK_DIR / "verified_glyph_bank.json").write_text(
        json.dumps({"total_verified_glyphs": sum(counts.values()), "counts": dict(counts.most_common()), "glyphs": manifest}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Build visual QC sheet comparing extracted alpha mask (black on white) vs original context!
    # Pick balanced sample across all symbols
    balanced_qc: list[tuple[str, np.ndarray, np.ndarray]] = []
    for sym, entries in manifest.items():
        for ent in entries[:5]:
            af = cv2.imread(str(BANK_DIR / ent["file"]), cv2.IMREAD_GRAYSCALE)
            orig_id = Path(ent["file"]).stem.split("_", 1)[1]
            cfp = PATCHES_DIR / f"{orig_id}_ctx.jpg"
            cb = cv2.imdecode(np.fromfile(str(cfp), dtype=np.uint8), cv2.IMREAD_COLOR)
            if af is not None and cb is not None:
                balanced_qc.append((f"U+{ord(sym):04X} ({ent['record_id'][-4:]})", af, cb))

    cols = 4
    rows = (len(balanced_qc) + cols - 1) // cols
    cw, ch = 320, 96
    sheet = Image.new("RGB", (cols * cw, rows * ch + 28), (242, 242, 242))
    dr = ImageDraw.Draw(sheet)
    dr.text((10, 6), f"QC Extracted Real-Ink Glyph Bank: {sum(counts.values())} verified glyphs across {len(counts)} symbols (skipped={skipped})", fill=(10, 10, 10))
    for i, (lbl, alpha, ctx_bgr) in enumerate(balanced_qc):
        r, c = i // cols, i % cols
        x0, y0 = c * cw + 6, 28 + r * ch + 4
        dr.rectangle([x0 - 2, y0 - 2, x0 + cw - 10, y0 + ch - 6], outline=(190, 190, 190))
        dr.text((x0 + 2, y0), lbl, fill=(20, 20, 140))
        # Left: extracted ink mask rendered dark on cream!
        inv = 255 - alpha
        pim = Image.fromarray(inv).convert("RGB")
        pim.thumbnail((72, 64))
        sheet.paste(pim, (x0 + 4, y0 + 20))
        dr.rectangle([x0 + 3, y0 + 19, x0 + 4 + pim.width, y0 + 20 + pim.height], outline=(30, 150, 50))
        # Right: original context
        cim = Image.fromarray(cv2.cvtColor(ctx_bgr, cv2.COLOR_BGR2RGB))
        cim.thumbnail((216, 64))
        sheet.paste(cim, (x0 + 88, y0 + 20))

    qc_fp = BANK_DIR / "qc_extracted_real_glyph_bank.jpg"
    sheet.save(qc_fp, quality=88)
    print(f"[VERIFIED GLYPH BANK] Extracted {sum(counts.values())} real glyphs (skipped={skipped}) across {len(counts)} symbols!", flush=True)
    print("  Counts:", json.dumps(dict(counts.most_common()), ensure_ascii=False), flush=True)
    print(f"  QC Sheet: {qc_fp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
