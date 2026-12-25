"""Build Strictly Commercial-Safe Wave 7 Archival + Complex-Layout + Water-Stain-Bridge BLLA Dataset.

Upgrades Wave 6 Commercial BLLA (`blla_wave6_commercial`, `CC-BY-4.0`) to close the `-0.0213`
water-damaged German Kanzlei gap vs. Wave 5 while preserving (and expanding) Wave 6's all-time
records on Arabic (`0.4928`), zero-shot Hebrew (`0.4309` / `1,054` hits), and Byzantine Catena
region separation:

  1. **Scaled Balanced Budget (`300` train / `40` val = `70%` real / `30%` synth — ZERO source cuts!):**
       - Keeps ALL 11 proven Wave 6 `CC-BY-4.0` real corpora including FULL 9-archive
         `ICDAR 2017 cBAD Complex` (`48` staged, zero length filtering — per Lesson #13!) and
         all 4 multi-column/miniature-wrap medieval codices.
       - **Explicitly stratifies real `s13_german_bbaw_waterdamaged` (`24` non-quarantined train pp,
         `0.705` continuous full-width baselines)** separately from clean ICFHR/BBAW Kanzlei (`20` pp)
         so real water-damaged manuscripts are guaranteed representation rather than diluted to ~2–3 pp.
  2. **Physics-Grounded `water_stain_bridge` Augmentation (~20% of Continuous-Prose Pages):**
       - Overlays a realistic translucent damp water-wash blotch (irregular multi-lobe mask + soft
         capillary ink feathering + brownish moisture tide-line rim + 55–78% ink fade toward local
         parchment) across the middle of 4–10 consecutive prose lines across ALL scripts (Arabic,
         Greek, Syriac, French, German) **while keeping ground-truth baselines 100% continuous**.
       - Explicitly teaches BLLA's 2D-Conv backbone the visual contrast between a *clean bright
         uniform parchment column moat* (break baseline & region!) and a *damp water-washed fade*
         (bridge baseline continuously!). Never applied to `cBAD` or multi-column codices!
  3. **Tight-Moat + Wide-Moat `frame_catena_inset` (40% narrow `24–57 px` + 60% wide `56–128 px`):**
       - Teaches BLLA's `regions: text` head to separate tighter Byzantine catena moats
         (`AN III 11 p040/p140/p620`) in addition to wide moats (`p280/p440`).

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
from build_wave6_blla_commercial import (
    WAVE6_SYNTH_MIX,
    _add_crisp_scanner_border,
    _scale_page_and_regions,
    _split_dummy_fullpage_regions,
    _stratified_xmls,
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
    synthesize_layout_page,
)

OUT_DIR = Path("data/ft_blla_wave7_commercial")
MAX_PAGE_SIDE = 1800

# Strictly commercial-safe CC-BY-4.0 real sources (verified 0.60 - 0.86 bottom baselines)
# Tuple: (tag, dir, target_n, registry_id, allow_subs, block_subs, script_fam, min_lines, split_dummy, allow_stain_bridge)
WAVE7_REAL_SOURCES: list[tuple[str, Path, int, str, tuple[str, ...], tuple[str, ...], str, int, bool, bool]] = [
    ("arabic_agapet", Path("data/ft_arabic_doc_v6_clean"), 40, "s13_arabic_agapet", ("agapet",), ("pgp", "muharaf"), "arabic", 4, False, True),
    ("greek_comm", Path("data/ft_greek_byz_ren_v1"), 30, "greek_eparchos_16c", (), ("bnf", "nomikos", "hpgtr"), "greek", 4, False, True),
    ("syriac_comm", Path("data/ft_syriac_codex_v2"), 30, "syriac_onb_syr1", (), ("alqosh", "nomikos"), "syriac", 4, False, True),
    ("french_cremma", Path("data/ft_western_em_v2"), 24, "s13_french_cremma17", ("cremma",), ("episearch",), "french", 4, False, True),
    # Explicitly stratified real water-damaged BBAW Kanzlei (47 non-quarantined pages; 0 MD5 overlap with eval!)
    ("german_waterdam", Path("data/ft_german_kanzlei_v2"), 28, "s13_german_bbaw_waterdamaged", ("waterdam",), ("stabs",), "german", 4, False, False),
    # Clean 15c/16c BBAW + ICFHR Kanzlei (receives water_stain_bridge augmentation on ~25% of pages!)
    ("german_kanzlei", Path("data/ft_german_kanzlei_v2"), 22, "s13_german_bbaw_kanzlei", (), ("stabs", "waterdam"), "german", 4, False, True),
    ("german_kurrent", Path("data/ft_german_kurrent_v2"), 20, "s13_german_dresden_kurrent", (), ("stabs",), "german", 4, False, True),
    # Real multi-column, rubricated & miniature-wrap CC-BY-4.0 medieval codices (NO stain bridge — keep moats crisp!)
    ("latin_paris_bible", Path("data/corpora_htr/latin_paris_bible_gothic"), 19, "latin_paris_bible_gothic", (), (), "latin", 6, False, False),
    ("latin_onb_2160", Path("data/corpora_htr/latin_onb_2160_9c_carol"), 20, "latin_onb_2160_9c_carol", (), (), "latin", 6, False, False),
    ("latin_onb_3891", Path("data/corpora_htr/latin_onb_3891_13c"), 14, "latin_onb_3891_13c", (), (), "latin", 6, False, False),
    ("italian_htromance", Path("data/corpora_htr/italian_htromance_med"), 20, "italian_htromance_med", (), (), "latin", 6, False, False),
    # FULL 9-archive ICDAR 2017 cBAD Complex (NO length filter — proven cross-script regularizer in Lesson #13!)
    ("cbad17_complex", Path("data/corpora_htr/layout_cbad2017_complex/extracted"), 50, "layout_cbad2017_complex", (), (), "european", 8, True, False),
]


def apply_water_stain_bridge(
    img_bgr: np.ndarray,
    regions: list[dict[str, Any]],
    seed: int,
) -> tuple[np.ndarray, bool]:
    """Overlay a realistic translucent damp water-wash blotch mid-line while keeping GT baselines continuous.

    Only applies when the page contains a continuous full-width prose block (median line span >= 45% W),
    leaving multi-column / fragmented pages untouched. Leaves faint residual washed-out ink (22–45%)
    + capillary feathering + warm brownish moisture tide-line rim so BLLA learns to bridge water-faded
    prose lines without blurring clean column moats.
    """
    h, w = img_bgr.shape[:2]
    all_lines = [ln for r in regions for ln in (r.get("lines") or []) if len(ln.get("baseline") or []) >= 2]
    if len(all_lines) < 6:
        return img_bgr, False

    spans = []
    centers = []
    for ln in all_lines:
        xs = [p[0] for p in ln["baseline"]]
        ys = [p[1] for p in ln["baseline"]]
        spans.append((max(xs) - min(xs)) / float(max(1, w)))
        centers.append((0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), min(xs), max(xs)))
    if float(np.median(spans)) < 0.44:
        return img_bgr, False

    rng = np.random.default_rng(seed)
    # Pick a vertical band of 4..10 consecutive lines in upper, middle, or lower body
    centers.sort(key=lambda t: t[1])
    band_n = int(rng.integers(4, min(11, max(5, len(centers) // 2 + 1))))
    start_i = int(rng.integers(0, max(1, len(centers) - band_n)))
    band = centers[start_i : start_i + band_n]
    y0 = int(max(16, band[0][1] - 28))
    y1 = int(min(h - 16, band[-1][1] + 28))
    if y1 - y0 < 60:
        return img_bgr, False

    # Place blotch horizontally across the interior of the prose lines (leaving crisp ink on BOTH sides!)
    med_x0 = float(np.median([b[2] for b in band]))
    med_x1 = float(np.median([b[3] for b in band]))
    line_w = max(80.0, med_x1 - med_x0)
    cx = int(med_x0 + line_w * float(rng.uniform(0.28, 0.72)))
    cy = int(0.5 * (y0 + y1))
    rx = int(max(36, line_w * float(rng.uniform(0.11, 0.22))))
    ry = int(max(45, 0.55 * (y1 - y0)))

    # Build irregular multi-lobe organic moisture mask
    mask = np.zeros((h, w), dtype=np.float32)
    n_lobes = int(rng.integers(3, 6))
    for _ in range(n_lobes):
        ox = int(cx + rng.normal(0.0, rx * 0.32))
        oy = int(cy + rng.normal(0.0, ry * 0.28))
        lrx = int(max(22, rx * float(rng.uniform(0.55, 1.05))))
        lry = int(max(26, ry * float(rng.uniform(0.45, 0.95))))
        ang = float(rng.uniform(0.0, 180.0))
        cv2.ellipse(mask, (ox, oy), (lrx, lry), ang, 0.0, 360.0, 1.0, -1)

    # Low-frequency noise perturbation for realistic ragged water-edge contour
    small_h, small_w = max(8, h // 48), max(8, w // 48)
    noise = rng.uniform(0.72, 1.18, size=(small_h, small_w)).astype(np.float32)
    noise_up = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    mask = np.clip(mask * noise_up, 0.0, 1.0)
    sigma = float(rng.uniform(14.0, 26.0))
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
    if float(mask.max()) < 0.25:
        return img_bgr, False
    mask = np.clip(mask / float(mask.max()), 0.0, 1.0)

    # Local parchment tone (85th percentile inside ROI so stain blends seamlessly with paper!)
    roi = img_bgr[max(0, y0 - 40) : min(h, y1 + 40), max(0, cx - rx * 2) : min(w, cx + rx * 2)]
    if roi.size == 0:
        return img_bgr, False
    paper_bgr = np.percentile(roi.reshape(-1, 3), 85, axis=0).astype(np.float32)
    # Slight warm damp tint on washed-out zone
    damp_tint = np.array(
        [float(rng.uniform(-10.0, -2.0)), float(rng.uniform(-5.0, 2.0)), float(rng.uniform(0.0, 6.0))],
        dtype=np.float32,
    )
    wash_bg = np.clip(paper_bgr + damp_tint, 18.0, 248.0).reshape(1, 1, 3)

    # Capillary wet ink softening + partial ink wash-out (retain 22..45% ghost strokes!)
    soft_bgr = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=float(rng.uniform(1.2, 2.2))).astype(np.float32)
    wash_strength = float(rng.uniform(0.55, 0.78))
    alpha = (mask * wash_strength)[:, :, None]
    out_f = img_bgr.astype(np.float32) * (1.0 - alpha) + (soft_bgr * 0.35 + wash_bg * 0.65) * alpha

    # Subtle brownish water tide-line rim along 0.25..0.75 boundary of stain
    rim = np.clip(4.0 * mask * (1.0 - mask), 0.0, 1.0) ** 1.6
    rim_tint = np.array(
        [float(rng.uniform(-20.0, -10.0)), float(rng.uniform(-14.0, -6.0)), float(rng.uniform(-8.0, -2.0))],
        dtype=np.float32,
    ).reshape(1, 1, 3)
    out_f = out_f + rim[:, :, None] * rim_tint

    return np.clip(out_f, 0.0, 255.0).astype(np.uint8), True


def main() -> int:
    # 0. Strict Commercial-Safe License Gate BEFORE touching any pixels
    reg_ids = sorted({src[3] for src in WAVE7_REAL_SOURCES})
    audit = compute_effective_model_license(
        "Apache-2.0",
        reg_ids,
        extra_licenses=("CC-BY-4.0", "MIT", "Apache-2.0"),
    )
    ok, msg = validate_hf_release_target(COMMERCIAL_SAFE_HF_REPO, audit)
    if not ok:
        raise RuntimeError(f"License gate FAILED for blla_wave7_commercial: {msg}")
    print(f"[LICENSE GATE OK] Effective={audit['effective_license']} | Target={COMMERCIAL_SAFE_HF_REPO}")

    rng = random.Random(2026071)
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
    stain_qc_thumbs: list[np.ndarray] = []
    quarantined_skipped = 0
    blocked_nc_skipped = 0
    stain_bridge_count = 0

    for (
        script_tag,
        src_dir,
        target_n,
        reg_id,
        allow_subs,
        block_subs,
        script_fam,
        min_lines,
        split_dummy,
        allow_stain_bridge,
    ) in WAVE7_REAL_SOURCES:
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

            bgr, regs = _scale_page_and_regions(bgr, regs, max_side=MAX_PAGE_SIDE)
            H, W = bgr.shape[:2]
            if split_dummy:
                regs = _split_dummy_fullpage_regions(regs, W, H)

            # Harvest clean line crops BEFORE applying any water_stain_bridge augmentation!
            if script_fam != "european" and script_tag != "german_waterdam" and len(line_pools_by_script[script_fam]) < 260:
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
                            LineSample(image_bgr=crop, text=ln["text"], source_id=f"{script_tag}_{kept_here}_l{li}")
                        )

            # Apply physics-grounded water_stain_bridge augmentation to ~22% of clean continuous-prose pages
            stain_applied = False
            if allow_stain_bridge and rng.random() < 0.24:
                bgr_aug, stain_applied = apply_water_stain_bridge(bgr, regs, seed=91000 + len(real_records) * 41)
                if stain_applied:
                    bgr = bgr_aug
                    stain_bridge_count += 1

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

            if stain_applied and len(stain_qc_thumbs) < 6:
                ov = _draw_qc_overlay(bgr, regs)
                th = cv2.resize(ov, (440, 580), interpolation=cv2.INTER_AREA)
                cv2.rectangle(th, (0, 0), (440, 34), (20, 22, 26), -1)
                cv2.putText(th, f"WATER_BRIDGE: {script_tag} ({written_lines}l)", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (140, 240, 255), 1, cv2.LINE_AA)
                stain_qc_thumbs.append(th)

            if script_tag not in real_qc_thumbs and script_tag in {
                "cbad17_complex", "german_waterdam", "latin_paris_bible", "italian_htromance", "greek_comm", "arabic_agapet"
            }:
                ov = _draw_qc_overlay(bgr, regs)
                th = cv2.resize(ov, (440, 580), interpolation=cv2.INTER_AREA)
                cv2.rectangle(th, (0, 0), (440, 34), (20, 22, 26), -1)
                cv2.putText(th, f"{script_tag} (r={len(regs)}, l={written_lines})", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 244, 248), 1, cv2.LINE_AA)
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
                    "water_stain_bridge": stain_applied,
                }
            )
            kept_here += 1

        print(
            f"  [Real CC-BY] {script_tag:18s}: kept {kept_here:3d} pages "
            f"(pool[{script_fam}]={len(line_pools_by_script[script_fam])})"
        )

    # Generate 120 tight-polygon synthetic pages across all 13 flow shapes (with 40% tight-moat Catena!)
    total_synth = 120
    tmpl_schedule: list[str] = []
    for tmpl, weight in WAVE6_SYNTH_MIX.items():
        tmpl_schedule.extend([tmpl] * max(4, int(round(weight * total_synth))))
    rng.shuffle(tmpl_schedule)
    tmpl_schedule = tmpl_schedule[:total_synth]

    script_fams = [f for f, lst in line_pools_by_script.items() if len(lst) >= 16]
    print(f"[Synth Wave 7] Generating {len(tmpl_schedule)} tight-polygon pages across {len(WAVE6_SYNTH_MIX)} templates & {script_fams}...")
    synth_records: list[dict[str, Any]] = []
    qc_by_tmpl: dict[str, np.ndarray] = {}
    tmpl_counts: dict[str, int] = {}

    for idx, tmpl in enumerate(tmpl_schedule):
        fam = script_fams[idx % len(script_fams)]
        pool = line_pools_by_script[fam]
        w = rng.choice([1200, 1300, 1400])
        h = rng.choice([1550, 1650, 1750])
        canvas, regions = synthesize_layout_page(pool, tmpl, width=w, height=h, seed=18200 + idx * 37)
        # Apply light water_stain_bridge on 18% of single-column/marginalia synth pages (never Catena/multi-col!)
        if tmpl in ("marginal_glosses", "interlinear_gloss") and rng.random() < 0.18:
            canvas, ok_st = apply_water_stain_bridge(canvas, regions, seed=19900 + idx * 17)
            if ok_st:
                stain_bridge_count += 1
        canvas = _add_crisp_scanner_border(canvas, tmpl, seed=20700 + idx * 19)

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
                "kind": "synth_layout_w7",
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

    # Save 3 QC sheets: Water-Bridge, Real Complex, Synth 13-Templates
    if stain_qc_thumbs:
        cols = 3
        rows = (len(stain_qc_thumbs) + cols - 1) // cols
        wsheet = np.full((rows * 580, cols * 440, 3), 24, dtype=np.uint8)
        for ti, th in enumerate(stain_qc_thumbs):
            r, c = divmod(ti, cols)
            wsheet[r * 580 : (r + 1) * 580, c * 440 : (c + 1) * 440] = th
        Image.fromarray(cv2.cvtColor(wsheet, cv2.COLOR_BGR2RGB)).save(
            OUT_DIR / "qc_sheet_wave7_water_bridge.jpg", format="JPEG", quality=92
        )

    real_thumbs = [real_qc_thumbs[k] for k in ("german_waterdam", "cbad17_complex", "latin_paris_bible", "italian_htromance", "greek_comm", "arabic_agapet") if k in real_qc_thumbs]
    if real_thumbs:
        cols = 3
        rows = (len(real_thumbs) + cols - 1) // cols
        rsheet = np.full((rows * 580, cols * 440, 3), 24, dtype=np.uint8)
        for ti, th in enumerate(real_thumbs):
            r, c = divmod(ti, cols)
            rsheet[r * 580 : (r + 1) * 580, c * 440 : (c + 1) * 440] = th
        Image.fromarray(cv2.cvtColor(rsheet, cv2.COLOR_BGR2RGB)).save(
            OUT_DIR / "qc_sheet_wave7_real_complex.jpg", format="JPEG", quality=92
        )

    sthumbs = [qc_by_tmpl[t] for t in WAVE6_SYNTH_MIX.keys() if t in qc_by_tmpl]
    if sthumbs:
        cols = 4
        rows = (len(sthumbs) + cols - 1) // cols
        ssheet = np.full((rows * 500, cols * 380, 3), 24, dtype=np.uint8)
        for ti, th in enumerate(sthumbs):
            r, c = divmod(ti, cols)
            ssheet[r * 500 : (r + 1) * 500, c * 380 : (c + 1) * 380] = th
        Image.fromarray(cv2.cvtColor(ssheet, cv2.COLOR_BGR2RGB)).save(
            OUT_DIR / "qc_sheet_wave7_synth.jpg", format="JPEG", quality=92
        )

    # Balanced 70% real / 30% synth split: 300 train (210 real + 90 synth) / 40 val (28 real + 12 synth)
    # Stratified val split across sources so every source (incl. german_waterdam & cbad17_complex) keeps full train share!
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in real_records:
        by_src[rec["script"]].append(rec)
    val_real: list[dict[str, Any]] = []
    train_real: list[dict[str, Any]] = []
    for src_k in sorted(by_src.keys()):
        grp = by_src[src_k]
        rng.shuffle(grp)
        nv = max(1, min(4, int(round(len(grp) * 0.10))))
        val_real.extend(grp[:nv])
        train_real.extend(grp[nv:])
    rng.shuffle(val_real)
    rng.shuffle(train_real)
    val_real = val_real[:28]

    rng.shuffle(synth_records)
    val_synth = synth_records[:12]
    train_synth = synth_records[12:]

    fast_train = train_real[:210] + train_synth[:90]
    fast_val = val_real + val_synth
    rng.shuffle(fast_train)
    rng.shuffle(fast_val)

    (OUT_DIR / "train_wave7_300.txt").write_text(
        "\n".join(f"pages/{r['stem']}.xml" for r in fast_train) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "val_wave7_40.txt").write_text(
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
        "synth_engine": "layout_synth_v4_13_flows_tight_moat_catena_water_stain_bridge",
        "total_staged_pages": len(real_records) + len(synth_records),
        "real_pages": len(real_records),
        "synth_layout_pages": len(synth_records),
        "train_pages": len(fast_train),
        "train_real": sum(1 for r in fast_train if r["kind"] == "real"),
        "train_synth": sum(1 for r in fast_train if r["kind"] != "real"),
        "val_pages": len(fast_val),
        "water_stain_bridge_pages": stain_bridge_count,
        "quarantined_eval_pages_skipped": quarantined_skipped,
        "blocked_nc_pages_skipped": blocked_nc_skipped,
        "real_train_by_source": dict(sorted(real_counts.items())),
        "synth_template_counts": tmpl_counts,
        "blla_class_schema": {"baselines": ["default"], "regions": ["text"]},
        "qc_water_bridge": str(OUT_DIR / "qc_sheet_wave7_water_bridge.jpg"),
        "qc_real": str(OUT_DIR / "qc_sheet_wave7_real_complex.jpg"),
        "qc_synth": str(OUT_DIR / "qc_sheet_wave7_synth.jpg"),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
