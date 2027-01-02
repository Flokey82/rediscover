#!/usr/bin/env python3
"""Phase 0 Stratified Visual Sampling, Page-Masker v3 Audit & Script-Router v5 Check for UB Kassel Alchemica.

Downloads 23 stratified pages across 9 volumes covering all 5 required strata:
  - Stratum A: Early Modern German Kurrent / lab notebooks (Moritz Lab Diary 1604 + Mollwitz Diary 1728-34)
  - Stratum B: Latin alchemical treatises (Ripley/Lullus + Figulus/Hartmann/Maier bilingual)
  - Stratum C: Landgrave Moritz's Chemische Korrespondenz
  - Stratum D: Heavy alchemical-symbol & apothecary-weight recipe books (Figulus Spagyric + Tech/Gold Recipes)
  - Stratum E: Illustrated Splendor Solis, Alchemical Furnaces (Alchemistische Öfen), & Elector August's Probirbuch

Usage:
  .venv\\Scripts\\python.exe scripts/sample_kassel_alchemica_phase0.py --download-only
  .venv\\Scripts\\python.exe scripts/sample_kassel_alchemica_phase0.py --audit-only
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MANIFEST_DIR = ROOT / "data/corpora_htr/kassel_alchemica/manifests"
QC_DIR = ROOT / "data/eval/kassel_alchemica_qc"
SAMPLES_DIR = QC_DIR / "samples"
AUDIT_JSON = QC_DIR / "phase0_visual_audit.json"
AUDIT_MD = QC_DIR / "PHASE0_AUDIT.md"
CONTACT_SHEET = QC_DIR / "contact_sheet_phase0.jpg"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; RediscoverArchivalResearch/1.0; +https://github.com/frohrweck/Rediscover)",
}

# (sample_id, record_id, stratum, vol_short, 1-based page_num, rationale)
STRATIFIED_PLAN: list[tuple[str, str, str, str, int, str]] = [
    # Stratum A — Early Modern German Lab Notebooks (1604 & 1728-34)
    ("A1_lab_diary_1604_p009", "1377092862760", "A_german_lab_notebook", "Diarium Lab. Mauritiano (1604)", 9, "Early 1604 daily lab report"),
    ("A2_lab_diary_1604_p015", "1377092862760", "A_german_lab_notebook", "Diarium Lab. Mauritiano (1604)", 15, "Mid 1604 daily lab report"),
    ("A3_lab_diary_1604_p021", "1377092862760", "A_german_lab_notebook", "Diarium Lab. Mauritiano (1604)", 21, "Late 1604 daily lab report"),
    ("A4_mollwitz_1729_p016", "1555405058032", "A_german_lab_notebook", "Mollwitz Chym. Diarium (1728-34)", 16, "18c Kurrent lab entry (1729)"),
    ("A5_mollwitz_1734_p075", "1555405058032", "A_german_lab_notebook", "Mollwitz Chym. Diarium (1728-34)", 75, "18c Kurrent lab entry (1734)"),

    # Stratum B — Latin Alchemical Treatises
    ("B1_ripley_lat_p008", "1549892239526", "B_latin_treatise", "Ripley / Lullus Lat. Traktate", 8, "Latin Ripley De mercurio"),
    ("B2_ripley_lat_p018", "1549892239526", "B_latin_treatise", "Ripley / Lullus Lat. Traktate", 18, "Latin Oleum vitrioli"),
    ("B3_ripley_lat_p120", "1549892239526", "B_latin_treatise", "Ripley / Lullus Lat. Traktate", 120, "Mid-codex Latin treatise"),
    ("B4_hartmann_biling_p010", "1538653007088", "B_latin_treatise", "Figulus/Egli/Maier/Hartmann", 10, "Saltpeter recipes / bilingual"),
    ("B5_hartmann_biling_p035", "1538653007088", "B_latin_treatise", "Figulus/Egli/Maier/Hartmann", 35, "Secretum Lullij bilingual"),

    # Stratum C — Landgrave Moritz's Chemische Korrespondenz
    ("C1_moritz_korr_p015", "1381745635760", "C_moritz_correspondence", "Chem. Korrespondenz Moritz", 15, "Early correspondence letter"),
    ("C2_moritz_korr_p095", "1381745635760", "C_moritz_correspondence", "Chem. Korrespondenz Moritz", 95, "Mid correspondence letter"),
    ("C3_moritz_korr_p200", "1381745635760", "C_moritz_correspondence", "Chem. Korrespondenz Moritz", 200, "Late correspondence letter"),

    # Stratum D — Heavy Alchemical-Symbol & Apothecary-Weight Recipe Pages
    ("D1_figulus_spag_p012", "1562675476559", "D_symbol_heavy_recipes", "Figulus Spagyrische Rezepte", 12, "Paracelsian Mercurius text"),
    ("D2_figulus_spag_p180", "1562675476559", "D_symbol_heavy_recipes", "Figulus Spagyrische Rezepte", 180, "Mid spagyric recipes"),
    ("D3_figulus_spag_p340", "1562675476559", "D_symbol_heavy_recipes", "Figulus Spagyrische Rezepte", 340, "Late spagyric recipes"),
    ("D4_chem_rezepte_p010", "1543393818582", "D_symbol_heavy_recipes", "Chem. & tech. Rezepte", 10, "Early chemical recipe page"),
    ("D5_chem_rezepte_p055", "1543393818582", "D_symbol_heavy_recipes", "Chem. & tech. Rezepte", 55, "Mid chemical recipe page"),
    ("D6_goldrezept_p096", "1543393818582", "D_symbol_heavy_recipes", "Chem. & tech. Rezepte", 96, "Goldrezept recipe folio"),

    # Stratum E — Illustrated Splendor Solis & Furnace / Apparatus Folios
    ("E1_alch_oefen_p120", "1295522935687", "E_illustrated_apparatus", "Lux lucens / Öfen / Splendor Solis", 120, "Alchemistische Öfen (furnace diagram)"),
    ("E2_splendor_solis_p135", "1295522935687", "E_illustrated_apparatus", "Lux lucens / Öfen / Splendor Solis", 135, "Splendor Solis opening/plate"),
    ("E3_splendor_solis_p160", "1295522935687", "E_illustrated_apparatus", "Lux lucens / Öfen / Splendor Solis", 160, "Splendor Solis interior folio"),
    ("E4_probirbuch_p055", "1383292977476", "E_illustrated_apparatus", "Probirbuch Kurfürst August", 55, "Capellen zu schlahenn / assaying"),
    ("E5_probirbuch_p068", "1383292977476", "E_illustrated_apparatus", "Probirbuch Kurfürst August", 68, "Gewichte zum Probieren / weights"),
]


def _get_canvas_info(rec_id: str, page_1based: int) -> dict[str, Any]:
    mf = json.loads((MANIFEST_DIR / f"{rec_id}.json").read_text(encoding="utf-8"))
    canvases = mf["sequences"][0]["canvases"]
    idx = max(0, min(len(canvases) - 1, page_1based - 1))
    c = canvases[idx]
    res = (c.get("images") or [{}])[0].get("resource") or {}
    svc = res.get("service") or {}
    if isinstance(svc, list):
        svc = svc[0] if svc else {}
    service_id = str(svc.get("@id") or svc.get("id") or "")
    img_url = f"{service_id.rstrip('/')}/full/1600,/0/default.jpg" if service_id else str(res.get("@id", ""))
    return {
        "canvas_idx": idx,
        "page_1based": idx + 1,
        "canvas_id": str(c.get("@id") or ""),
        "canvas_label": str(c.get("label") or ""),
        "service_id": service_id,
        "image_url": img_url,
        "orig_w": int(c.get("width") or 0),
        "orig_h": int(c.get("height") or 0),
        "viewer_url": f"https://orka.bibliothek.uni-kassel.de/viewer/image/{rec_id}/{idx + 1}/",
    }


def _download_one(item: tuple[str, str, str, str, int, str], sleep_sec: float) -> dict[str, Any]:
    sid, rec_id, stratum, vol_short, page_num, rationale = item
    info = _get_canvas_info(rec_id, page_num)
    dst = SAMPLES_DIR / f"{sid}.jpg"
    if not dst.exists() or dst.stat().st_size < 5000:
        time.sleep(sleep_sec)
        delay = 2.0
        for attempt in range(5):
            try:
                req = urllib.request.Request(info["image_url"], headers=HEADERS)
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = resp.read()
                if len(data) < 2000 or data[:2] != b"\xff\xd8":
                    raise RuntimeError(f"Non-JPEG response ({len(data)} bytes) for {sid}")
                tmp = dst.with_suffix(".jpg.tmp")
                tmp.write_bytes(data)
                tmp.replace(dst)
                break
            except Exception as exc:
                if attempt == 4:
                    raise RuntimeError(f"Download failed for {sid}: {exc}") from exc
                time.sleep(delay)
                delay *= 2.0
    print(f"  [DL OK] {sid:26s} | {dst.stat().st_size // 1024:4d} KB | p.{info['page_1based']}", flush=True)
    return {
        "sample_id": sid,
        "record_id": rec_id,
        "stratum": stratum,
        "vol_short": vol_short,
        "rationale": rationale,
        **info,
        "image_rel": str(dst.relative_to(ROOT)).replace("\\", "/"),
    }


def _overlay_mask(bgr: np.ndarray, class_map: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    cm = cv2.resize(class_map, (w, h), interpolation=cv2.INTER_NEAREST)
    palette = np.array([
        [40, 40, 40],      # 0: background (dark gray)
        [60, 210, 80],     # 1: primary_page (green)
        [40, 60, 240],     # 2: facing_bleed (red)
        [240, 180, 30],    # 3: archive_artifact (cyan/yellow)
        [220, 40, 220],    # 4: spine_gutter (magenta)
    ], dtype=np.uint8)
    color = palette[np.clip(cm, 0, 4)]
    return cv2.addWeighted(bgr, 0.68, color, 0.32, 0.0)


def run_download(sleep_sec: float = 0.22) -> list[dict[str, Any]]:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[PHASE 0 DL] Fetching {len(STRATIFIED_PLAN)} stratified pages across 9 codices (max_workers=2)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        rows = list(ex.map(lambda it: _download_one(it, sleep_sec), STRATIFIED_PLAN))
    (QC_DIR / "samples_manifest.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def run_audit() -> list[dict[str, Any]]:
    from rediscover.ocr.page_masker import ArchivalPageMasker
    from rediscover.ocr.script_router import load_best_router

    rows = json.loads((QC_DIR / "samples_manifest.json").read_text(encoding="utf-8"))
    masker = ArchivalPageMasker()
    try:
        router = load_best_router(prefer_cnn=True)
    except Exception as exc:
        print(f"[WARN] Could not load visual router: {exc}", flush=True)
        router = None

    audited: list[dict[str, Any]] = []
    thumbs: list[tuple[str, Image.Image]] = []

    for r in rows:
        sid = r["sample_id"]
        fp = ROOT / r["image_rel"]
        raw = np.fromfile(str(fp), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        med = float(np.median(gray))
        ink_frac = float((gray < max(60.0, med - 35.0)).mean())
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        sat_frac = float((hsv[:, :, 1] > 75).mean())  # rough proxy for colored illustrations/rubrication

        pred = masker.predict(bgr)
        ov = _overlay_mask(bgr, pred.class_map)
        mask_fp = SAMPLES_DIR / f"{sid}_mask.jpg"
        cv2.imwrite(str(mask_fp), ov, [int(cv2.IMWRITE_JPEG_QUALITY), 82])

        route_top1 = ""
        route_conf = 0.0
        route_top2 = ""
        if router is not None:
            try:
                rt = router.route_page(str(fp))
                route_top1 = str(getattr(rt, "route_id", "") or getattr(rt, "top_route", "") or "")
                route_conf = round(float(getattr(rt, "confidence", 0.0) or 0.0), 3)
                top_k = getattr(rt, "top_k", None) or getattr(rt, "candidates", None) or []
                if len(top_k) >= 2:
                    c2 = top_k[1]
                    route_top2 = f"{c2[0]}({c2[1]:.2f})" if isinstance(c2, (list, tuple)) else str(c2)
            except Exception as exc:
                route_top1 = f"err:{exc}"

        entry = {
            **r,
            "dl_w": w,
            "dl_h": h,
            "aspect": round(w / max(1, h), 3),
            "median_luma": round(med, 1),
            "ink_frac": round(ink_frac, 4),
            "color_sat_frac": round(sat_frac, 4),
            "masker_layout": pred.layout_type,
            "masker_has_bleed": bool(pred.has_bleed),
            "masker_safe_strip_bleed": bool(pred.safe_to_strip_bleed),
            "masker_bleed_side": pred.bleed_side,
            "masker_spine_x": pred.spine_x_norm,
            "masker_has_artifact": bool(pred.has_artifact),
            "masker_fracs": pred.class_fractions,
            "router_top1": route_top1,
            "router_conf": route_conf,
            "router_top2": route_top2,
        }
        audited.append(entry)

        # Build thumbnail for contact sheet
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        im.thumbnail((360, 480))
        thumbs.append((f"{sid} [{pred.layout_type}]", im))
        print(
            f"  [AUDIT] {sid:24s} | {w}x{h} | ink={ink_frac:.3f} sat={sat_frac:.3f} | "
            f"mask={pred.layout_type:17s} bleed={int(pred.safe_to_strip_bleed)}({pred.bleed_side or '-'}) | "
            f"route={route_top1}({route_conf:.2f})",
            flush=True,
        )

    # Save contact sheet (4 columns)
    cols = 4
    rows_n = (len(thumbs) + cols - 1) // cols
    cell_w, cell_h = 380, 510
    sheet = Image.new("RGB", (cols * cell_w, rows_n * cell_h), (24, 24, 28))
    dr = ImageDraw.Draw(sheet)
    for idx, (lbl, im) in enumerate(thumbs):
        rr, cc = divmod(idx, cols)
        x0, y0 = cc * cell_w + 10, rr * cell_h + 26
        sheet.paste(im, (x0, y0))
        dr.text((cc * cell_w + 10, rr * cell_h + 6), lbl[:48], fill=(245, 245, 245))
    sheet.save(CONTACT_SHEET, quality=84)

    AUDIT_JSON.write_text(json.dumps(audited, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Phase 0 Stratified Visual & Page-Masker Audit — UB Kassel *Alchemica*",
        "",
        f"- **Generated:** `{time.strftime('%Y-%m-%d %H:%M:%S')}` · **Samples:** `{len(audited)}` pages across `9` codices / `5` strata",
        "- **Page Masker:** `archival_page_masker_v3.onnx` (CPU) · **Visual Router:** `script_router_cnn_v5.onnx` (CPU)",
        "",
        "| Sample | Stratum | Dim | Ink | Sat | Masker Layout | Bleed Strip | Artifact | Router Top-1 |",
        "|---|---|---|---:|---:|---|---|---|---|",
    ]
    for a in audited:
        md.append(
            f"| `{a['sample_id']}` | `{a['stratum']}` | {a['dl_w']}×{a['dl_h']} | {a['ink_frac']:.3f} | {a['color_sat_frac']:.3f} | "
            f"`{a['masker_layout']}` | `{a['masker_safe_strip_bleed']}` ({a['masker_bleed_side'] or '-'}) | `{a['masker_has_artifact']}` | `{a['router_top1']}` ({a['router_conf']:.2f}) |"
        )
    AUDIT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved {AUDIT_JSON}, {AUDIT_MD}, and {CONTACT_SHEET}", flush=True)
    return audited


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--sleep", type=float, default=0.20)
    args = ap.parse_args()

    if not args.audit_only:
        run_download(sleep_sec=args.sleep)
    if not args.download_only:
        run_audit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
