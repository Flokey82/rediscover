"""Build Strictly Commercial-Safe Wave 6 Archival + Complex-Layout BLLA Training Dataset.

Upgrades Wave 5 Commercial BLLA (`data/ft_blla_wave5_commercial`) with:
  1. **Real Complex-Layout `CC-BY-4.0` Corpora (all verified `0.60–0.86` bottom baselines):**
       - 6 proven Wave 5 multi-script anchors (Arabic Agapet, Greek EPARCHOS/Stavronikita,
         Syriac ÖNB Syr 1/St. Mark's 36, French CREMMA 17/18, German Kanzlei/BBAW Water-Damaged,
         German Kurrent Dresden/Swiss).
       - 4 local commercial-safe `CC-BY-4.0` multi-column / miniature-wrap medieval codices
         (`latin_paris_bible_gothic` [0.671], `latin_onb_2160_9c_carol` [0.638],
         `latin_onb_3891_13c` [0.627], `italian_htromance_med` [0.699]).
       - `cBAD 2017 Complex Documents Train` (`Zenodo 257972`, `CC-BY-4.0`, `0.857` baselines —
         9 European archives with real tables, multi-column ledgers, marginalia & bifolia!).
  2. **Automatic Tight Non-Convex Region Splitting (`_split_lines_by_contours`):**
       - Replaces loose full-page rectangular `TextRegion` boxes (e.g. cBAD's single dummy box
         and loose single-block XMLs) with tight, non-convex, disconnected per-column / per-zone
         polygons so `regions: text` learns to preserve whitespace moats instead of flooding pages!
  3. **All 13 Real-World Tight-Polygon Synthetic Flow Templates (`layout_synth.py`, `0.78` baselines):**
       - Wave 5's 6 proven templates + 7 newly audited flow archetypes (`frame_catena_inset`,
         `three_column_codex_and_list`, `synoptic_mixed_orient_table`, `tapered_colophon_and_goblet`,
         `diagram_and_cartouche_wrap`, `asymmetric_bifolium_and_strip_ruler`, `diagonal_hashiya_margins`),
         kept strictly at `30%` synthetic share (`70%` real / `30%` synth) with real `CC-BY-4.0`
         Hann-quilted swatches and `0.78` bottom baselines (Lesson #11 compliant).

Effective license from stock `blla.mlmodel` (`Apache-2.0`): strictly `CC-BY-4.0` (`frohrweck/rediscover-models`).
"""

from __future__ import annotations

import json
import random
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from build_wave4_blla_dataset import (
    _extract_real_regions,
    _is_quarantined,
    _resolve_image_for_xml,
    _write_blla_normalized_xml,
)
from rediscover.ocr.datasets.preflight import collect_eval_quarantine_index
from rediscover.ocr.datasets.registry import (
    COMMERCIAL_SAFE_HF_REPO,
    compute_effective_model_license,
    validate_hf_release_target,
)
from rediscover.ocr.synth_lab.layout_synth import (
    LineSample,
    _draw_qc_overlay,
    _read_bgr,
    _split_lines_by_contours,
    synthesize_layout_page,
)

OUT_DIR = Path("data/ft_blla_wave6_commercial")
MAX_PAGE_SIDE = 1800

# Strictly commercial-safe real sources with verified bottom-of-body baselines (0.60 - 0.86)
# Tuple: (tag, dir, target_n, registry_id, allow_subs, block_subs, script_fam, min_lines, split_dummy_regions)
# Promoted Wave 6 Cand 1 mix (outperformed Cand 2 ablation on all 3 held-out packs!)
COMMERCIAL_REAL_SOURCES: list[tuple[str, Path, int, str, tuple[str, ...], tuple[str, ...], str, int, bool]] = [
    ("arabic_agapet", Path("data/ft_arabic_doc_v6_clean"), 32, "s13_arabic_agapet", ("agapet",), ("pgp", "muharaf"), "arabic", 4, False),
    ("greek_comm", Path("data/ft_greek_byz_ren_v1"), 26, "greek_eparchos_16c", (), ("bnf", "nomikos", "hpgtr"), "greek", 4, False),
    ("syriac_comm", Path("data/ft_syriac_codex_v2"), 26, "syriac_onb_syr1", (), ("alqosh", "nomikos"), "syriac", 4, False),
    ("french_cremma", Path("data/ft_western_em_v2"), 22, "s13_french_cremma17", ("cremma",), ("episearch",), "french", 4, False),
    ("german_kanzlei", Path("data/ft_german_kanzlei_v2"), 26, "s13_german_bbaw_waterdamaged", (), ("stabs",), "german", 4, False),
    ("german_kurrent", Path("data/ft_german_kurrent_v2"), 16, "s13_german_dresden_kurrent", (), ("stabs",), "german", 4, False),
    # Real multi-column, rubricated & miniature-wrap CC-BY-4.0 medieval codices (0.627 - 0.699 baselines!)
    ("latin_paris_bible", Path("data/corpora_htr/latin_paris_bible_gothic"), 19, "latin_paris_bible_gothic", (), (), "latin", 6, False),
    ("latin_onb_2160", Path("data/corpora_htr/latin_onb_2160_9c_carol"), 20, "latin_onb_2160_9c_carol", (), (), "latin", 6, False),
    ("latin_onb_3891", Path("data/corpora_htr/latin_onb_3891_13c"), 14, "latin_onb_3891_13c", (), (), "latin", 6, False),
    ("italian_htromance", Path("data/corpora_htr/italian_htromance_med"), 20, "italian_htromance_med", (), (), "latin", 6, False),
    # Real European archival complex layouts: tables, ledgers, marginalia, bifolia (CC-BY-4.0, 0.857 baselines!)
    ("cbad17_complex", Path("data/corpora_htr/layout_cbad2017_complex/extracted"), 45, "layout_cbad2017_complex", (), (), "european", 8, True),
]

# Disciplined 13-template synthetic mix (sums to 1.00; diagonal kept at 4% of synth = ~1.2% of total!)
WAVE6_SYNTH_MIX: dict[str, float] = {
    "frame_catena_inset": 0.14,
    "three_column_codex_and_list": 0.10,
    "marginal_glosses": 0.10,
    "cudl_blue_mat_scrap": 0.09,
    "jts_graph_grid_card": 0.08,
    "asymmetric_bifolium_and_strip_ruler": 0.08,
    "bilingual_two_column": 0.07,
    "interlinear_gloss": 0.07,
    "synoptic_mixed_orient_table": 0.07,
    "tapered_colophon_and_goblet": 0.06,
    "diagram_and_cartouche_wrap": 0.06,
    "diagonal_hashiya_margins": 0.04,
    "ledger_table": 0.04,
}


def _scale_page_and_regions(
    bgr: np.ndarray,
    regions: list[dict[str, Any]],
    max_side: int = MAX_PAGE_SIDE,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    h, w = bgr.shape[:2]
    if max(h, w) <= max_side:
        return bgr, regions
    sc = max_side / float(max(h, w))
    nw = max(64, int(round(w * sc)))
    nh = max(64, int(round(h * sc)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)

    def _sp(pts: list[tuple[int, int]]) -> list[tuple[int, int]]:
        return [(max(0, min(nw - 1, int(round(x * sc)))), max(0, min(nh - 1, int(round(y * sc))))) for x, y in pts]

    out_regs: list[dict[str, Any]] = []
    for reg in regions:
        out_regs.append(
            {
                "region_type": reg.get("region_type", "MainZone"),
                "polygon": _sp(reg["polygon"]),
                "lines": [
                    {
                        "polygon": _sp(ln["polygon"]),
                        "baseline": _sp(ln["baseline"]),
                        "text": ln.get("text", ""),
                        "line_type": ln.get("line_type", "DefaultLine"),
                    }
                    for ln in (reg.get("lines") or [])
                ],
            }
        )
    return resized, out_regs


def _split_dummy_fullpage_regions(
    regions: list[dict[str, Any]],
    img_w: int,
    img_h: int,
) -> list[dict[str, Any]]:
    """Split cBAD's single dummy full-page TextRegion box into tight per-column / per-block polygons."""
    out: list[dict[str, Any]] = []
    for reg in regions:
        rlines = reg.get("lines") or []
        if not rlines:
            continue
        if len(regions) == 1 and len(rlines) >= 4:
            for sub_poly, sub_lines in _split_lines_by_contours(
                rlines, img_w, img_h, pad_x=8, pad_y=8
            ):
                if sub_lines and len(sub_poly) >= 3:
                    out.append({"region_type": "MainZone", "polygon": sub_poly, "lines": sub_lines})
        else:
            out.append(reg)
    return out or regions


def _add_crisp_scanner_border(img_bgr: np.ndarray, tmpl: str, seed: int) -> np.ndarray:
    """Add only a crisp dark outer archival desk border on pure parchment templates."""
    if tmpl in ("cudl_blue_mat_scrap", "jts_graph_grid_card", "asymmetric_bifolium_and_strip_ruler", "tapered_colophon_and_goblet"):
        return img_bgr
    rng = np.random.default_rng(seed)
    if rng.random() > 0.65:
        return img_bgr
    out = img_bgr.copy()
    h, w = out.shape[:2]
    bx = int(w * float(rng.uniform(0.018, 0.040)))
    by = int(h * float(rng.uniform(0.016, 0.036)))
    border_val = np.array([rng.integers(18, 42), rng.integers(20, 45), rng.integers(22, 48)], dtype=np.uint8)
    out[:by, :] = border_val
    out[h - by :, :] = border_val
    out[:, :bx] = border_val
    out[:, w - bx :] = border_val
    return out


def _stratified_xmls(xmls: list[Path], rng: random.Random) -> list[Path]:
    """Interleave XMLs across subdirectories (e.g. all 9 cBAD European archives) before slicing."""
    by_dir: dict[Path, list[Path]] = defaultdict(list)
    for xp in xmls:
        by_dir[xp.parent].append(xp)
    keys = sorted(by_dir.keys())
    for k in keys:
        rng.shuffle(by_dir[k])
    out: list[Path] = []
    idx = 0
    while True:
        added = False
        for k in keys:
            if idx < len(by_dir[k]):
                out.append(by_dir[k][idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def main() -> int:
    # 0. Strict Commercial-Safe License Gate BEFORE touching any pixels
    reg_ids = [src[3] for src in COMMERCIAL_REAL_SOURCES]
    audit = compute_effective_model_license(
        "Apache-2.0",
        reg_ids,
        extra_licenses=("CC-BY-4.0", "MIT", "Apache-2.0"),
    )
    ok, msg = validate_hf_release_target(COMMERCIAL_SAFE_HF_REPO, audit)
    if not ok:
        raise RuntimeError(f"License gate FAILED for blla_wave6_commercial: {msg}")
    print(f"[LICENSE GATE OK] Effective={audit['effective_license']} | Target={COMMERCIAL_SAFE_HF_REPO}")

    rng = random.Random(2026061)
    qidx = collect_eval_quarantine_index(Path("data/eval"))
    print(
        f"[Quarantine] Loaded {len(qidx['stems'])} eval stems, "
        f"{len(qidx['norm_stems'])} norm stems, {len(qidx['md5s'])} MD5 hashes."
    )

    pages_dir = OUT_DIR / "pages"
    synth_dir = OUT_DIR / "synth_only"
    pages_dir.mkdir(parents=True, exist_ok=True)
    synth_dir.mkdir(parents=True, exist_ok=True)
    for old_f in list(pages_dir.glob("*")) + list(synth_dir.glob("*")):
        if old_f.is_file():
            old_f.unlink(missing_ok=True)

    real_records: list[dict[str, Any]] = []
    line_pools_by_script: dict[str, list[LineSample]] = defaultdict(list)
    real_qc_thumbs: dict[str, np.ndarray] = {}
    quarantined_skipped = 0
    blocked_nc_skipped = 0

    for script_tag, src_dir, target_n, reg_id, allow_subs, block_subs, script_fam, min_lines, split_dummy in COMMERCIAL_REAL_SOURCES:
        if not src_dir.exists():
            print(f"[WARN] Missing source dir: {src_dir}")
            continue
        xmls = sorted(p for p in src_dir.rglob("*.xml") if not p.name.startswith("._"))
        xmls = _stratified_xmls(xmls, rng)
        kept_here = 0
        for xp in xmls:
            if kept_here >= target_n:
                break
            st_low = xp.stem.lower()
            if block_subs and any(b in st_low for b in block_subs):
                blocked_nc_skipped += 1
                continue
            if allow_subs and not any(a in st_low for a in allow_subs):
                continue
            try:
                root = ET.parse(xp).getroot()
            except Exception:
                continue
            page_el = next((el for el in root.iter() if el.tag.endswith("Page")), None)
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
            if n_lines < min_lines:
                continue

            # Proportionally cap huge archival scans (e.g. 4000px cBAD) to MAX_PAGE_SIDE
            bgr, regs = _scale_page_and_regions(bgr, regs, max_side=MAX_PAGE_SIDE)
            H, W = bgr.shape[:2]
            if split_dummy:
                regs = _split_dummy_fullpage_regions(regs, W, H)

            stem = f"real_{script_tag}_{kept_here:03d}"
            img_name = f"{stem}.jpg"
            Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(
                pages_dir / img_name, format="JPEG", quality=92
            )
            written_lines = _write_blla_normalized_xml(pages_dir / f"{stem}.xml", img_name, W, H, regs)
            if written_lines < min_lines:
                (pages_dir / img_name).unlink(missing_ok=True)
                (pages_dir / f"{stem}.xml").unlink(missing_ok=True)
                continue

            if script_tag not in real_qc_thumbs and script_tag in {
                "cbad17_complex", "latin_paris_bible", "latin_onb_2160", "italian_htromance", "greek_comm", "arabic_agapet"
            }:
                ov = _draw_qc_overlay(bgr, regs)
                th = cv2.resize(ov, (440, 580), interpolation=cv2.INTER_AREA)
                cv2.rectangle(th, (0, 0), (440, 34), (20, 22, 26), -1)
                cv2.putText(th, f"{script_tag} (r={len(regs)}, l={written_lines})", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (240, 244, 248), 1, cv2.LINE_AA)
                real_qc_thumbs[script_tag] = th

            real_records.append(
                {
                    "stem": stem,
                    "kind": "real",
                    "script": script_tag,
                    "script_family": script_fam,
                    "registry_id": reg_id,
                    "source_xml": str(xp),
                    "regions": len(regs),
                    "lines": written_lines,
                }
            )
            kept_here += 1

            # Harvest clean polygon-masked line crops for synthetic pool (skip untranscribed cBAD lines!)
            if script_fam != "european" and len(line_pools_by_script[script_fam]) < 240:
                flat_lines = [ln for r in regs for ln in r["lines"] if (ln.get("text") or "").strip()]
                rng.shuffle(flat_lines)
                for li, ln in enumerate(flat_lines[:5]):
                    poly = ln["polygon"]
                    xs = [p[0] for p in poly]
                    ys = [p[1] for p in poly]
                    rx0, rx1, ry0, ry1 = min(xs), max(xs), min(ys), max(ys)
                    rcw, rch = rx1 - rx0, ry1 - ry0
                    if rcw >= 60 and 18 <= rch <= 145 and (rcw / max(1.0, float(rch))) >= 2.2:
                        pad_top = max(8, int(round(rch * 0.22)))
                        pad_bot = max(6, int(round(rch * 0.14)))
                        pad_x = max(4, int(round(rch * 0.08)))
                        x0 = max(0, rx0 - pad_x)
                        x1 = min(W, rx1 + pad_x)
                        y0 = max(0, ry0 - pad_top)
                        y1 = min(H, ry1 + pad_bot)
                        cw, ch = x1 - x0, y1 - y0
                        crop = bgr[y0:y1, x0:x1].copy()
                        pmask = np.zeros((ch, cw), dtype=np.uint8)
                        rel_poly = np.array([[px - x0, py - y0] for px, py in poly], dtype=np.int32)
                        cv2.fillPoly(pmask, [rel_poly], 255)
                        v_dil = max(3, int(round(rch * 0.16)))
                        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, v_dil // 2), v_dil * 2 + 1))
                        pmask = cv2.dilate(pmask, kernel, iterations=1)
                        soft = cv2.GaussianBlur(pmask.astype(np.float32) / 255.0, (0, 0), sigmaX=2.0)
                        inside = crop[pmask > 0]
                        if inside.size > 0:
                            bg_med = np.percentile(inside, 85, axis=0).astype(np.float32).reshape(1, 1, 3)
                            crop = np.clip(
                                crop.astype(np.float32) * soft[:, :, None] + bg_med * (1.0 - soft[:, :, None]),
                                0.0,
                                255.0,
                            ).astype(np.uint8)
                        line_pools_by_script[script_fam].append(
                            LineSample(image_bgr=crop, text=ln["text"], source_id=f"{stem}_l{li}")
                        )

        print(
            f"  [Real CC-BY] {script_tag:18s}: kept {kept_here:3d} pages "
            f"(pool[{script_fam}]={len(line_pools_by_script[script_fam])})"
        )

    # Generate 110 crisp real-swatch tight-polygon synthetic pages across all 13 flow shapes
    total_synth = 110
    tmpl_schedule: list[str] = []
    for tmpl, w in WAVE6_SYNTH_MIX.items():
        tmpl_schedule.extend([tmpl] * max(3, int(round(w * total_synth))))
    rng.shuffle(tmpl_schedule)
    tmpl_schedule = tmpl_schedule[:total_synth]

    script_fams = [f for f, lst in line_pools_by_script.items() if len(lst) >= 16]
    print(f"[Synth Wave 6] Generating {len(tmpl_schedule)} tight-polygon pages across {len(WAVE6_SYNTH_MIX)} templates & {script_fams}...")
    synth_records: list[dict[str, Any]] = []
    qc_by_tmpl: dict[str, np.ndarray] = {}
    tmpl_counts: dict[str, int] = {}

    for idx, tmpl in enumerate(tmpl_schedule):
        fam = script_fams[idx % len(script_fams)]
        pool = line_pools_by_script[fam]
        w = rng.choice([1200, 1300, 1400])
        h = rng.choice([1550, 1650, 1750])
        canvas, regions = synthesize_layout_page(pool, tmpl, width=w, height=h, seed=8200 + idx * 37)
        canvas = _add_crisp_scanner_border(canvas, tmpl, seed=10700 + idx * 19)

        stem = f"synth_{idx:03d}_{fam}_{tmpl}"
        img_name = f"{stem}.jpg"
        jpg_quality = rng.randint(84, 94)
        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        pil_img.save(pages_dir / img_name, format="JPEG", quality=jpg_quality)
        pil_img.save(synth_dir / img_name, format="JPEG", quality=jpg_quality)

        written_lines = _write_blla_normalized_xml(pages_dir / f"{stem}.xml", img_name, w, h, regions)
        tmpl_counts[tmpl] = tmpl_counts.get(tmpl, 0) + 1
        synth_records.append(
            {
                "stem": stem,
                "kind": "synth_layout_w6",
                "script_family": fam,
                "template": tmpl,
                "regions": len(regions),
                "lines": written_lines,
            }
        )
        if tmpl not in qc_by_tmpl:
            ov = _draw_qc_overlay(canvas, regions)
            thumb = cv2.resize(ov, (380, 500), interpolation=cv2.INTER_AREA)
            cv2.rectangle(thumb, (0, 0), (380, 32), (20, 22, 26), -1)
            cv2.putText(thumb, f"{tmpl[:24]} ({fam})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 244, 248), 1, cv2.LINE_AA)
            qc_by_tmpl[tmpl] = thumb

    # Save Real Complex QC sheet (2x3)
    real_thumbs = [real_qc_thumbs[k] for k in ("cbad17_complex", "latin_paris_bible", "latin_onb_2160", "italian_htromance", "greek_comm", "arabic_agapet") if k in real_qc_thumbs]
    if real_thumbs:
        cols = 3
        rows = (len(real_thumbs) + cols - 1) // cols
        rsheet = np.full((rows * 580, cols * 440, 3), 24, dtype=np.uint8)
        for ti, th in enumerate(real_thumbs):
            r, c = divmod(ti, cols)
            rsheet[r * 580 : (r + 1) * 580, c * 440 : (c + 1) * 440] = th
        Image.fromarray(cv2.cvtColor(rsheet, cv2.COLOR_BGR2RGB)).save(
            OUT_DIR / "qc_sheet_wave6_real_complex.jpg", format="JPEG", quality=92
        )

    # Save Synth 13-Template QC sheet
    sthumbs = [qc_by_tmpl[t] for t in WAVE6_SYNTH_MIX.keys() if t in qc_by_tmpl]
    if sthumbs:
        cols = 4
        rows = (len(sthumbs) + cols - 1) // cols
        ssheet = np.full((rows * 500, cols * 380, 3), 24, dtype=np.uint8)
        for ti, th in enumerate(sthumbs):
            r, c = divmod(ti, cols)
            ssheet[r * 500 : (r + 1) * 500, c * 380 : (c + 1) * 380] = th
        Image.fromarray(cv2.cvtColor(ssheet, cv2.COLOR_BGR2RGB)).save(
            OUT_DIR / "qc_sheet_wave6_synth.jpg", format="JPEG", quality=92
        )

    # Balanced 70% real / 30% synth split: 220 train (154 real + 66 synth) / 34 val (24 real + 10 synth)
    rng.shuffle(real_records)
    rng.shuffle(synth_records)
    n_val_real = min(24, max(16, int(round(len(real_records) * 0.10))))
    n_val_synth = min(10, max(8, int(round(len(synth_records) * 0.10))))
    val_real = real_records[:n_val_real]
    train_real = real_records[n_val_real:]
    val_synth = synth_records[:n_val_synth]
    train_synth = synth_records[n_val_synth:]

    fast_train = train_real[:154] + train_synth[:66]
    fast_val = val_real + val_synth
    rng.shuffle(fast_train)
    rng.shuffle(fast_val)

    (OUT_DIR / "train_wave6_220.txt").write_text(
        "\n".join(f"pages/{r['stem']}.xml" for r in fast_train) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "val_wave6_34.txt").write_text(
        "\n".join(f"pages/{r['stem']}.xml" for r in fast_val) + "\n", encoding="utf-8"
    )

    real_counts = defaultdict(int)
    for r in fast_train:
        if r["kind"] == "real":
            real_counts[r["script"]] += 1

    manifest = {
        "commercial_safe": True,
        "effective_license": audit["effective_license"],
        "target_hf_repo": COMMERCIAL_SAFE_HF_REPO,
        "synth_engine": "layout_synth_v3_13_flows_tight_nonconvex_real_ccby_swatches",
        "total_staged_pages": len(real_records) + len(synth_records),
        "real_pages": len(real_records),
        "synth_layout_pages": len(synth_records),
        "train_pages": len(fast_train),
        "train_real": sum(1 for r in fast_train if r["kind"] == "real"),
        "train_synth": sum(1 for r in fast_train if r["kind"] != "real"),
        "val_pages": len(fast_val),
        "quarantined_eval_pages_skipped": quarantined_skipped,
        "blocked_nc_pages_skipped": blocked_nc_skipped,
        "real_train_by_source": dict(sorted(real_counts.items())),
        "synth_template_counts": tmpl_counts,
        "blla_class_schema": {"baselines": ["default"], "regions": ["text"]},
        "qc_real": str(OUT_DIR / "qc_sheet_wave6_real_complex.jpg"),
        "qc_synth": str(OUT_DIR / "qc_sheet_wave6_synth.jpg"),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
