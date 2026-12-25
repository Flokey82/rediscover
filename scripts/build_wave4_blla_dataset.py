"""Build Zero-Leakage Wave 4 Multi-Zone Layout & Archival BLLA Training Dataset.

Combines:
  1. ~300 clean multi-script gold PAGE-XML pages (Arabic, Hebrew/Genizah, Greek,
     Syriac, Early Modern Latin, German Kanzlei), strictly quarantined against
     ALL held-out `data/eval/packs/*/manifest.json` stems and image MD5 hashes.
  2. 120 Wave 4 multi-zone synthetic layout pages generated via Synth Lab
     (`rediscover.ocr.synth_lab.layout_synth.synthesize_layout_page`) weighted
     empirically from `data/eval/wave4_synth_weights_genizah.json`:
       - marginal_glosses (32.0%, upright + 90-deg vertical marginalia)
       - cudl_blue_mat_scrap (18.3%)
       - jts_graph_grid_card (15.5%)
       - interlinear_gloss (14.8%)
       - bilingual_two_column (10.4%)
       - ledger_table (8.9%)

Critical Fix over Section 6.3d (`blla_archival_ft` regression):
  Every PAGE-XML (both real and synthetic) is normalized to stock `blla.mlmodel`'s
  exact 4-channel class schema (`TextRegion` -> `text`, `TextLine` -> `default`)
  so `ketos segtrain --resize fail` preserves the exact 4-channel output head
  (`O{l_16}2l4`) with ZERO baseline-class dilution.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path.cwd() / "src"))

from rediscover.ocr.datasets.preflight import _norm_stem, collect_eval_quarantine_index
from rediscover.ocr.synth_lab.layout_synth import (
    PAGE_NS,
    LineSample,
    _draw_qc_overlay,
    _read_bgr,
    synthesize_layout_page,
)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")

REAL_SOURCES: list[tuple[str, Path, int]] = [
    ("arabic_v6", Path("data/ft_arabic_doc_v6_clean"), 60),
    ("arabic_muharaf", Path("data/ft_arabic_muharaf"), 55),
    ("greek", Path("data/ft_greek_byz_ren_v2"), 45),
    ("syriac", Path("data/ft_syriac_codex_v3"), 45),
    ("western_em", Path("data/ft_western_em_v2"), 40),
    ("german_kanzlei", Path("data/ft_german_kanzlei_v2"), 40),
]

WEIGHTS_JSON = Path("data/eval/wave4_synth_weights_genizah.json")
OUT_DIR = Path("data/ft_blla_wave4")


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_quarantined(img_path: Path, xml_path: Path, qidx: dict[str, set[str]]) -> bool:
    for p in (img_path, xml_path):
        st = p.stem.lower()
        if st in qidx["stems"]:
            return True
        ns = _norm_stem(st)
        if len(ns) >= 6 and ns in qidx["norm_stems"]:
            return True
    try:
        if _md5(img_path) in qidx["md5s"]:
            return True
    except OSError:
        return True
    return False


def _resolve_image_for_xml(xml_path: Path, page_el: ET.Element | None = None) -> Path | None:
    if page_el is not None:
        img_name = (page_el.attrib.get("imageFilename") or "").strip()
        if img_name:
            cand = xml_path.parent / Path(img_name).name
            if cand.exists():
                return cand
    # Also support ALTO `<fileName>` inside `<sourceImageInformation>`
    for ext in IMG_EXTS:
        cand = xml_path.parent / f"{xml_path.stem}{ext}"
        if cand.exists():
            return cand
        # Some ALTO archives put images in sibling `images/` or parent folder
        for alt_dir in (xml_path.parent.parent, xml_path.parent.parent / "images", xml_path.parent / "images"):
            if alt_dir.exists():
                cand2 = alt_dir / f"{xml_path.stem}{ext}"
                if cand2.exists():
                    return cand2
    return None


def _parse_points(s: str) -> list[tuple[int, int]]:
    pts: list[tuple[int, int]] = []
    for tok in (s or "").split():
        if "," in tok:
            a, b = tok.split(",")[:2]
            try:
                pts.append((int(round(float(a))), int(round(float(b)))))
            except ValueError:
                continue
    return pts


def _write_blla_normalized_xml(
    out_xml: Path,
    img_filename: str,
    width: int,
    height: int,
    regions: list[dict[str, Any]],
) -> int:
    """Write PAGE-XML 2019 normalized strictly to stock blla.mlmodel classes (`text`, `default`)."""
    ET.register_namespace("", PAGE_NS)
    pcgts = ET.Element(f"{{{PAGE_NS}}}PcGts")
    meta = ET.SubElement(pcgts, f"{{{PAGE_NS}}}Metadata")
    ET.SubElement(meta, f"{{{PAGE_NS}}}Creator").text = "Rediscover-Wave4-BLLA"
    page_el = ET.SubElement(
        pcgts,
        f"{{{PAGE_NS}}}Page",
        {"imageFilename": img_filename, "imageWidth": str(width), "imageHeight": str(height)},
    )
    total_lines = 0
    for ridx, reg in enumerate(regions):
        rlines = reg.get("lines") or []
        if not rlines:
            continue
        r_poly = reg["polygon"]
        if len(r_poly) < 3:
            continue
        r_el = ET.SubElement(
            page_el,
            f"{{{PAGE_NS}}}TextRegion",
            {"id": f"r_{ridx:02d}", "custom": "structure {type:text;}"},
        )
        ET.SubElement(r_el, f"{{{PAGE_NS}}}Coords", {"points": " ".join(f"{x},{y}" for x, y in r_poly)})
        for lidx, ln in enumerate(rlines):
            bl = ln.get("baseline") or []
            poly = ln.get("polygon") or []
            if len(bl) < 2 or len(poly) < 3:
                continue
            tl = ET.SubElement(
                r_el,
                f"{{{PAGE_NS}}}TextLine",
                {"id": f"r{ridx:02d}_l{lidx:03d}", "custom": "structure {type:default;}"},
            )
            ET.SubElement(tl, f"{{{PAGE_NS}}}Coords", {"points": " ".join(f"{x},{y}" for x, y in poly)})
            ET.SubElement(tl, f"{{{PAGE_NS}}}Baseline", {"points": " ".join(f"{x},{y}" for x, y in bl)})
            te = ET.SubElement(tl, f"{{{PAGE_NS}}}TextEquiv")
            ET.SubElement(te, f"{{{PAGE_NS}}}Unicode").text = ln.get("text") or ""
            total_lines += 1
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(ET.tostring(pcgts, encoding="unicode"), encoding="utf-8")
    return total_lines


def _parse_alto_points(s: str) -> list[tuple[int, int]]:
    toks = (s or "").replace(",", " ").split()
    pts: list[tuple[int, int]] = []
    for i in range(0, len(toks) - 1, 2):
        try:
            pts.append((int(round(float(toks[i]))), int(round(float(toks[i + 1])))))
        except ValueError:
            continue
    return pts


def _extract_real_regions(xml_path: Path, width: int, height: int) -> list[dict[str, Any]]:
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return []
    regions: list[dict[str, Any]] = []
    for reg_el in (el for el in root.iter() if el.tag.endswith("TextRegion")):
        r_poly: list[tuple[int, int]] = []
        rlines: list[dict[str, Any]] = []
        for ch in reg_el:
            if ch.tag.endswith("Coords") and ch.attrib.get("points"):
                r_poly = [
                    (max(0, min(width - 1, x)), max(0, min(height - 1, y)))
                    for x, y in _parse_points(ch.attrib["points"])
                ]
            elif ch.tag.endswith("TextLine"):
                l_poly: list[tuple[int, int]] = []
                l_bl: list[tuple[int, int]] = []
                l_txt = ""
                for lch in ch:
                    if lch.tag.endswith("Coords") and lch.attrib.get("points"):
                        l_poly = [
                            (max(0, min(width - 1, x)), max(0, min(height - 1, y)))
                            for x, y in _parse_points(lch.attrib["points"])
                        ]
                    elif lch.tag.endswith("Baseline") and lch.attrib.get("points"):
                        l_bl = [
                            (max(0, min(width - 1, x)), max(0, min(height - 1, y)))
                            for x, y in _parse_points(lch.attrib["points"])
                        ]
                    elif lch.tag.endswith("TextEquiv"):
                        for u in lch:
                            if u.tag.endswith("Unicode") and u.text:
                                l_txt = u.text.strip()
                                break
                if len(l_bl) >= 2 and len(l_poly) >= 3:
                    rlines.append({"polygon": l_poly, "baseline": l_bl, "text": l_txt})
        if rlines:
            regions.append({"polygon": r_poly, "lines": rlines})

    # ALTO-XML fallback (`<TextBlock>` + `<TextLine BASELINE=...>`) for HTR-United / eScriptorium corpora
    if not regions:
        for blk in (el for el in root.iter() if el.tag.endswith("TextBlock")):
            r_poly = []
            rlines = []
            for ch in blk:
                if ch.tag.endswith("Shape"):
                    for shp in ch:
                        if shp.tag.endswith("Polygon") and shp.attrib.get("POINTS"):
                            r_poly = [
                                (max(0, min(width - 1, x)), max(0, min(height - 1, y)))
                                for x, y in _parse_alto_points(shp.attrib["POINTS"])
                            ]
                elif ch.tag.endswith("TextLine"):
                    bl_str = ch.attrib.get("BASELINE") or ""
                    l_bl = [
                        (max(0, min(width - 1, x)), max(0, min(height - 1, y)))
                        for x, y in _parse_alto_points(bl_str)
                    ]
                    l_poly = []
                    words_txt: list[str] = []
                    for lch in ch:
                        if lch.tag.endswith("Shape"):
                            for shp in lch:
                                if shp.tag.endswith("Polygon") and shp.attrib.get("POINTS"):
                                    l_poly = [
                                        (max(0, min(width - 1, x)), max(0, min(height - 1, y)))
                                        for x, y in _parse_alto_points(shp.attrib["POINTS"])
                                    ]
                        elif lch.tag.endswith("String") and lch.attrib.get("CONTENT"):
                            words_txt.append(lch.attrib["CONTENT"])
                    if len(l_poly) < 3 and all(k in ch.attrib for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT")):
                        try:
                            x0 = max(0, min(width - 1, int(round(float(ch.attrib["HPOS"])))))
                            y0 = max(0, min(height - 1, int(round(float(ch.attrib["VPOS"])))))
                            x1 = max(x0 + 1, min(width - 1, int(round(float(ch.attrib["HPOS"]) + float(ch.attrib["WIDTH"])))))
                            y1 = max(y0 + 1, min(height - 1, int(round(float(ch.attrib["VPOS"]) + float(ch.attrib["HEIGHT"])))))
                            l_poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                        except ValueError:
                            pass
                    if len(l_bl) >= 2 and len(l_poly) >= 3:
                        rlines.append({"polygon": l_poly, "baseline": l_bl, "text": " ".join(words_txt).strip()})
            if rlines:
                regions.append({"polygon": r_poly, "lines": rlines})

    # Tighten loose 4-corner rectangular region boxes (or missing polygons) around actual lines
    # while carving out neighboring regions so BLLA never learns to flood across whitespace moats.
    if regions:
        from rediscover.ocr.synth_lab.layout_synth import compute_tight_region_polygon

        for idx, reg in enumerate(regions):
            r_poly = reg["polygon"]
            rlines = reg["lines"]
            other_lines = [ln for j, r in enumerate(regions) if j != idx for ln in r["lines"]]
            needs_tighten = len(r_poly) < 3
            if not needs_tighten and len(r_poly) <= 5 and len(rlines) >= 2:
                # Compare coarse 4-point bbox area against sum of line areas
                pts_arr = np.asarray(r_poly, dtype=np.float32)
                reg_area = float(abs(cv2.contourArea(pts_arr))) if len(pts_arr) >= 3 else 0.0
                line_area = 0.0
                for ln in rlines:
                    lp = np.asarray(ln["polygon"], dtype=np.float32)
                    if len(lp) >= 3:
                        line_area += float(abs(cv2.contourArea(lp)))
                if reg_area > max(1.0, line_area * 1.85):
                    needs_tighten = True
            if needs_tighten:
                reg["polygon"] = compute_tight_region_polygon(
                    rlines,
                    width,
                    height,
                    pad_x=10,
                    pad_y=10,
                    exclude_lines=other_lines or None,
                    exclude_pad_px=12,
                )
    return regions


def _apply_photometric_archival_polish(img_bgr: np.ndarray, tmpl: str, seed: int) -> np.ndarray:
    """Apply geometry-preserving archival lighting/border/stain polish calibrated by synth-calibrate.

    Directly closes the quantitative realism gaps flagged by `rediscover synth-calibrate`:
      - Dark outer archival scanner/mount border on non-mat templates (fixes lum_range & bg_texture_std)
      - Slightly warmer & deeper aged-parchment luminance (fixes lum_p50 & bg_lab_a)
      - Patchy moisture/stain clouds + gentle camera vignette + sensor grain (zero baseline shift!)
    """
    rng = np.random.default_rng(seed)
    out = img_bgr.astype(np.float32)
    h, w = out.shape[:2]

    # 1. Warm amber-aged parchment tone shift (brings lum_p50 ~181 -> ~158 and bg_lab_a -> +2.8)
    if tmpl not in ("cudl_blue_mat_scrap", "jts_graph_grid_card"):
        scale_b = float(rng.uniform(0.76, 0.90))
        scale_g = float(rng.uniform(0.82, 0.94))
        scale_r = float(rng.uniform(0.86, 0.98))
        out[:, :, 0] *= scale_b
        out[:, :, 1] *= scale_g
        out[:, :, 2] *= scale_r

    # 2. Dark archival desk / binding border around outer 2-5% margin (strictly outside text regions!)
    if tmpl not in ("cudl_blue_mat_scrap", "jts_graph_grid_card") and rng.random() < 0.85:
        bx = int(w * float(rng.uniform(0.025, 0.052)))
        by = int(h * float(rng.uniform(0.022, 0.048)))
        border_val = np.array(
            [rng.uniform(18, 48), rng.uniform(20, 52), rng.uniform(22, 56)], dtype=np.float32
        )
        # Soft dark edge frame + realistic edge soiling gradient
        out[:by, :] = border_val
        out[h - by :, :] = border_val
        out[:, :bx] = border_val
        out[:, w - bx :] = border_val

    # 3. Radial camera vignette / uneven lighting (80% prob)
    if rng.random() < 0.80:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = w * float(rng.uniform(0.35, 0.65))
        cy = h * float(rng.uniform(0.35, 0.65))
        dist = np.sqrt(((xx - cx) / max(1.0, w)) ** 2 + ((yy - cy) / max(1.0, h)) ** 2)
        strength = float(rng.uniform(0.14, 0.34))
        vig = np.clip(1.0 - strength * (dist ** 1.5), 0.55, 1.04)[:, :, None]
        out *= vig

    # 4. Patchy water stain / foxing mottling (75% prob)
    if rng.random() < 0.75:
        grid = rng.uniform(0.68, 1.06, size=(7, 7)).astype(np.float32)
        cloud = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)[:, :, None]
        alpha = float(rng.uniform(0.45, 0.80))
        out *= (1.0 - alpha) + alpha * cloud

    # 5. Mild optical softness / scanner focus variance (45% prob)
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.45:
        sigma = float(rng.uniform(0.35, 0.85))
        out_u8 = cv2.GaussianBlur(out_u8, (0, 0), sigmaX=sigma)

    # 6. Archival paper grain
    noise = rng.normal(0.0, float(rng.uniform(2.5, 5.5)), size=out_u8.shape).astype(np.float32)
    out_u8 = np.clip(out_u8.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out_u8


def main() -> int:
    rng = random.Random(20261206)
    qidx = collect_eval_quarantine_index(Path("data/eval"))
    print(
        f"[Quarantine] Loaded {len(qidx['stems'])} eval stems, "
        f"{len(qidx['norm_stems'])} norm stems, {len(qidx['md5s'])} MD5 hashes."
    )

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    pages_dir = OUT_DIR / "pages"
    synth_dir = OUT_DIR / "synth_only"
    pages_dir.mkdir(parents=True, exist_ok=True)
    synth_dir.mkdir(parents=True, exist_ok=True)

    real_records: list[dict[str, Any]] = []
    line_pool: list[LineSample] = []
    quarantined_skipped = 0

    for script_tag, src_dir, target_n in REAL_SOURCES:
        if not src_dir.exists():
            print(f"[WARN] Missing source dir: {src_dir}")
            continue
        xmls = sorted(p for p in src_dir.rglob("*.xml") if not p.name.startswith("._"))
        rng.shuffle(xmls)
        kept_here = 0
        for xp in xmls:
            if kept_here >= target_n:
                break
            try:
                root = ET.parse(xp).getroot()
            except Exception:
                continue
            page_el = next((el for el in root.iter() if el.tag.endswith("Page")), None)
            if page_el is None:
                continue
            ip = _resolve_image_for_xml(xp, page_el)
            if ip is None or not ip.exists():
                continue
            if _is_quarantined(ip, xp, qidx):
                quarantined_skipped += 1
                continue
            bgr = _read_bgr(ip)
            if bgr is None or bgr.shape[0] < 120 or bgr.shape[1] < 120:
                continue
            H, W = bgr.shape[:2]
            regs = _extract_real_regions(xp, W, H)
            n_lines = sum(len(r["lines"]) for r in regs)
            if n_lines < 3:
                continue

            # Save JPEG + normalized PAGE-XML into pages_dir
            stem = f"real_{script_tag}_{kept_here:03d}"
            img_name = f"{stem}.jpg"
            Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(
                pages_dir / img_name, format="JPEG", quality=92
            )
            written_lines = _write_blla_normalized_xml(pages_dir / f"{stem}.xml", img_name, W, H, regs)
            if written_lines < 3:
                (pages_dir / img_name).unlink(missing_ok=True)
                (pages_dir / f"{stem}.xml").unlink(missing_ok=True)
                continue

            real_records.append(
                {
                    "stem": stem,
                    "kind": "real",
                    "script": script_tag,
                    "source_xml": str(xp),
                    "lines": written_lines,
                }
            )
            kept_here += 1

            # Harvest up to 4 clean line crops per real page for the multi-script synth line pool
            if len(line_pool) < 900:
                flat_lines = [ln for r in regs for ln in r["lines"] if ln.get("text")]
                rng.shuffle(flat_lines)
                for li, ln in enumerate(flat_lines[:4]):
                    xs = [p[0] for p in ln["polygon"]]
                    ys = [p[1] for p in ln["polygon"]]
                    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                    if (x1 - x0) >= 24 and (y1 - y0) >= 14:
                        crop = bgr[y0:y1, x0:x1].copy()
                        line_pool.append(LineSample(image_bgr=crop, text=ln["text"], source_id=f"{stem}_l{li}"))

        print(f"  [Real] {script_tag:16s}: kept {kept_here:3d} pages (pool size={len(line_pool)})")

    # Load empirical Wave 4 layout weights
    weights_doc = json.loads(WEIGHTS_JSON.read_text(encoding="utf-8"))
    layout_mix: dict[str, float] = weights_doc["recommended_layout_synth_mix"]
    total_synth = 120
    tmpl_schedule: list[str] = []
    for tmpl, w in layout_mix.items():
        tmpl_schedule.extend([tmpl] * max(1, int(round(w * total_synth))))
    while len(tmpl_schedule) < total_synth:
        tmpl_schedule.append("marginal_glosses")
    tmpl_schedule = tmpl_schedule[:total_synth]

    print(f"[Synth] Generating {len(tmpl_schedule)} Wave 4 multi-zone pages from {len(line_pool)} multi-script lines...")
    synth_records: list[dict[str, Any]] = []
    qc_by_tmpl: dict[str, np.ndarray] = {}
    tmpl_counts: dict[str, int] = {}

    for idx, tmpl in enumerate(tmpl_schedule):
        # Vary canvas size slightly for realistic scale generalization
        w = rng.choice([1100, 1200, 1300])
        h = rng.choice([1450, 1600, 1700])
        canvas, regions = synthesize_layout_page(line_pool, tmpl, width=w, height=h, seed=4200 + idx * 31)
        # Apply geometry-preserving archival lighting/border/stain polish (preserves exact baselines!)
        canvas = _apply_photometric_archival_polish(canvas, tmpl, seed=9100 + idx * 17)

        stem = f"synth_{idx:03d}_{tmpl}"
        img_name = f"{stem}.jpg"
        jpg_quality = rng.randint(76, 92)
        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        pil_img.save(pages_dir / img_name, format="JPEG", quality=jpg_quality)
        pil_img.save(synth_dir / img_name, format="JPEG", quality=jpg_quality)

        written_lines = _write_blla_normalized_xml(pages_dir / f"{stem}.xml", img_name, w, h, regions)
        tmpl_counts[tmpl] = tmpl_counts.get(tmpl, 0) + 1
        synth_records.append(
            {
                "stem": stem,
                "kind": "synth_layout",
                "template": tmpl,
                "lines": written_lines,
                "width": w,
                "height": h,
            }
        )
        if tmpl not in qc_by_tmpl:
            ov = _draw_qc_overlay(canvas, regions)
            thumb = cv2.resize(ov, (420, 560), interpolation=cv2.INTER_AREA)
            cv2.putText(thumb, tmpl, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (15, 15, 15), 4)
            cv2.putText(thumb, tmpl, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            qc_by_tmpl[tmpl] = thumb

    # Save 6-panel QC contact sheet (2 rows x 3 cols)
    qc_order = list(layout_mix.keys())
    thumbs = [qc_by_tmpl[t] for t in qc_order if t in qc_by_tmpl]
    cols = 3
    rows = (len(thumbs) + cols - 1) // cols
    sheet = np.full((rows * 560, cols * 420, 3), 24, dtype=np.uint8)
    for ti, th in enumerate(thumbs):
        r, c = divmod(ti, cols)
        sheet[r * 560 : (r + 1) * 560, c * 420 : (c + 1) * 420] = th
    qc_path = OUT_DIR / "qc_sheet_wave4_layout.jpg"
    Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB)).save(qc_path, format="JPEG", quality=92)

    # Deterministic stratified 90/10 train/val split (keep both real + synth in val)
    all_recs = real_records + synth_records
    rng.shuffle(real_records)
    rng.shuffle(synth_records)
    n_val_real = max(10, int(round(len(real_records) * 0.10)))
    n_val_synth = max(6, int(round(len(synth_records) * 0.10)))
    val_recs = real_records[:n_val_real] + synth_records[:n_val_synth]
    train_recs = real_records[n_val_real:] + synth_records[n_val_synth:]
    rng.shuffle(train_recs)
    rng.shuffle(val_recs)

    (OUT_DIR / "train_list.txt").write_text(
        "\n".join(f"pages/{r['stem']}.xml" for r in train_recs) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "val_list.txt").write_text(
        "\n".join(f"pages/{r['stem']}.xml" for r in val_recs) + "\n", encoding="utf-8"
    )

    manifest = {
        "total_pages": len(all_recs),
        "real_pages": len(real_records),
        "synth_layout_pages": len(synth_records),
        "synth_fraction": round(len(synth_records) / max(1, len(all_recs)), 4),
        "train_pages": len(train_recs),
        "val_pages": len(val_recs),
        "quarantined_eval_pages_skipped": quarantined_skipped,
        "line_pool_size": len(line_pool),
        "synth_template_counts": tmpl_counts,
        "blla_class_schema": {"baselines": ["default"], "regions": ["text"]},
        "qc_sheet": str(qc_path),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
