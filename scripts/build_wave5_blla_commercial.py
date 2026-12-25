"""Build Strictly Commercial-Safe Wave 5 v2 Archival BLLA Training Dataset.

Combines the exact two proven wins (see `docs/FINETUNING_RECIPE.md` Lesson #11):
  1. Wave 4's proven dense straight archival templates (`marginal_glosses`, `bilingual_two_column`,
     `interlinear_gloss`, `ledger_table`, `cudl_blue_mat_scrap`, `jts_graph_grid_card`) with
     bottom-of-body baselines (`mean_baseline_y_frac ~ 0.78`) — matching stock `blla.mlmodel`!
  2. Upgraded crisp real `CC-BY-4.0` multi-swatch Hann-quilted substrates (`L* >= 55`) + seamless
     ink-only extraction (`extract_ink_layer`, zero crop-box seams) + coherent single-script pools!
  3. High-consistency `0.60-0.77` baseline real commercial-safe sources (dropping mid-line RASAM
     `0.556` & Gwalther `0.561` so stock `blla` baselines are never pulled upward):
       - Arabic:  Agapet (`CC-BY-4.0`, `0.667`)
       - Greek:   EPARCHOS + Stavronikita 53/114/79 (`CC-BY-4.0`, `0.770`)
       - Syriac:  ÖNB Cod. Syr. 1 + St. Mark's 36 (`CC-BY-4.0`, `0.595`)
       - French:  CREMMA-17 + CREMMA-18 (`CC-BY-4.0`, `0.662`, blocks EpiSearch)
       - German:  ICFHR 2016 + BBAW + BBAW Water-Damaged + Kurrent (`CC-BY-4.0` / `MIT`, `0.681`)

Effective license of trained weights from stock `blla.mlmodel` (`Apache-2.0`): `CC-BY-4.0`.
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
    WEIGHTS_JSON,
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
    synthesize_layout_page,
)

OUT_DIR = Path("data/ft_blla_wave5_commercial")

# Strictly commercial-safe real sources with consistent bottom-of-body baselines (0.60 - 0.77)
COMMERCIAL_REAL_SOURCES: list[tuple[str, Path, int, str, tuple[str, ...], tuple[str, ...], str]] = [
    ("arabic_agapet", Path("data/ft_arabic_doc_v6_clean"), 70, "s13_arabic_agapet", ("agapet",), ("pgp", "muharaf"), "arabic"),
    ("greek_comm", Path("data/ft_greek_byz_ren_v1"), 50, "greek_eparchos_16c", (), ("bnf", "nomikos", "hpgtr"), "greek"),
    ("syriac_comm", Path("data/ft_syriac_codex_v2"), 45, "syriac_onb_syr1", (), ("alqosh", "nomikos"), "syriac"),
    ("french_cremma", Path("data/ft_western_em_v2"), 40, "s13_french_cremma17", ("cremma",), ("episearch",), "french"),
    ("german_kanzlei", Path("data/ft_german_kanzlei_v2"), 45, "s13_german_bbaw_waterdamaged", (), ("stabs",), "german"),
    ("german_kurrent", Path("data/ft_german_kurrent_v2"), 25, "s13_german_dresden_kurrent", (), ("stabs",), "german"),
    # Real multi-column, rubricated & miniature-wrap CC-BY-4.0 medieval codices (0.627 - 0.699 baselines!)
    ("latin_paris_bible", Path("data/corpora_htr/latin_paris_bible_gothic"), 19, "latin_paris_bible_gothic", (), (), "latin"),
    ("latin_onb_2160", Path("data/corpora_htr/latin_onb_2160_9c_carol"), 30, "latin_onb_2160_9c_carol", (), (), "latin"),
    ("latin_onb_3891", Path("data/corpora_htr/latin_onb_3891_13c"), 14, "latin_onb_3891_13c", (), (), "latin"),
    ("italian_htromance", Path("data/corpora_htr/italian_htromance_med"), 35, "italian_htromance_med", (), (), "latin"),
]


def _add_crisp_scanner_border(img_bgr: np.ndarray, tmpl: str, seed: int) -> np.ndarray:
    """Add only a crisp dark outer archival desk border (no blurry stain smears over real parchment)."""
    if tmpl in ("cudl_blue_mat_scrap", "jts_graph_grid_card"):
        return img_bgr
    rng = np.random.default_rng(seed)
    if rng.random() > 0.70:
        return img_bgr
    out = img_bgr.copy()
    h, w = out.shape[:2]
    bx = int(w * float(rng.uniform(0.018, 0.042)))
    by = int(h * float(rng.uniform(0.016, 0.038)))
    border_val = np.array([rng.integers(18, 42), rng.integers(20, 45), rng.integers(22, 48)], dtype=np.uint8)
    out[:by, :] = border_val
    out[h - by :, :] = border_val
    out[:, :bx] = border_val
    out[:, w - bx :] = border_val
    return out


def main() -> int:
    # 0. License gate BEFORE touching a single pixel
    reg_ids = [src[3] for src in COMMERCIAL_REAL_SOURCES]
    audit = compute_effective_model_license(
        "Apache-2.0",
        reg_ids,
        extra_licenses=("CC-BY-4.0", "MIT", "Apache-2.0"),
    )
    ok, msg = validate_hf_release_target(COMMERCIAL_SAFE_HF_REPO, audit)
    if not ok:
        raise RuntimeError(f"License gate FAILED for blla_wave5_commercial: {msg}")
    print(f"[LICENSE GATE OK] Effective={audit['effective_license']} | Target={COMMERCIAL_SAFE_HF_REPO}")

    rng = random.Random(2026052)
    qidx = collect_eval_quarantine_index(Path("data/eval"))
    print(
        f"[Quarantine] Loaded {len(qidx['stems'])} eval stems, "
        f"{len(qidx['norm_stems'])} norm stems, {len(qidx['md5s'])} MD5 hashes."
    )

    pages_dir = OUT_DIR / "pages"
    synth_dir = OUT_DIR / "synth_only"
    pages_dir.mkdir(parents=True, exist_ok=True)
    synth_dir.mkdir(parents=True, exist_ok=True)

    # Clean out previous pages/synth so zero mid-line RASAM/Gwalther or Wave-7 curved pages linger
    for old_f in list(pages_dir.glob("*")) + list(synth_dir.glob("*")):
        if old_f.is_file():
            old_f.unlink(missing_ok=True)

    real_records: list[dict[str, Any]] = []
    line_pools_by_script: dict[str, list[LineSample]] = defaultdict(list)
    quarantined_skipped = 0
    blocked_nc_skipped = 0

    for script_tag, src_dir, target_n, reg_id, allow_subs, block_subs, script_fam in COMMERCIAL_REAL_SOURCES:
        if not src_dir.exists():
            print(f"[WARN] Missing source dir: {src_dir}")
            continue
        xmls = sorted(p for p in src_dir.rglob("*.xml") if not p.name.startswith("._"))
        rng.shuffle(xmls)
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
                    "script_family": script_fam,
                    "registry_id": reg_id,
                    "source_xml": str(xp),
                    "lines": written_lines,
                }
            )
            kept_here += 1

            # Harvest polygon-masked clean line crops per script family with generous vertical
            # ascender/descender headroom so tall Arabic/Greek/German strokes are never clipped!
            if len(line_pools_by_script[script_fam]) < 240:
                flat_lines = [ln for r in regs for ln in r["lines"] if ln.get("text")]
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
                        # Dilate polygon mask slightly + soft-feather to preserve tall ascender tips with zero hard edge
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
            f"  [Real CC-BY/Apache] {script_tag:16s}: kept {kept_here:3d} pages "
            f"(script pool={len(line_pools_by_script[script_fam])})"
        )

    # Load empirically calibrated Wave 4 layout weights + guarantee all new real-world flow shapes
    # (kept disciplined inside the ~30% synthetic share with 0.78 bottom baselines per Lesson #11)
    weights_doc = json.loads(WEIGHTS_JSON.read_text(encoding="utf-8"))
    layout_mix: dict[str, float] = dict(weights_doc["recommended_layout_synth_mix"])
    new_flow_weights = {
        "frame_catena_inset": 0.12,
        "three_column_codex_and_list": 0.10,
        "synoptic_mixed_orient_table": 0.06,
        "tapered_colophon_and_goblet": 0.06,
        "diagram_and_cartouche_wrap": 0.06,
        "asymmetric_bifolium_and_strip_ruler": 0.08,
        "diagonal_hashiya_margins": 0.06,
    }
    missing_new = {k: v for k, v in new_flow_weights.items() if k not in layout_mix}
    if missing_new:
        add_total = sum(missing_new.values())
        scale_down = max(0.20, 1.0 - add_total)
        layout_mix = {k: round(v * scale_down, 4) for k, v in layout_mix.items()}
        layout_mix.update(missing_new)
    total_synth = 140
    tmpl_schedule: list[str] = []
    for tmpl, w in layout_mix.items():
        tmpl_schedule.extend([tmpl] * max(1, int(round(w * total_synth))))
    while len(tmpl_schedule) < total_synth:
        tmpl_schedule.append("marginal_glosses")
    tmpl_schedule = tmpl_schedule[:total_synth]

    script_fams = [f for f, lst in line_pools_by_script.items() if len(lst) >= 16]
    print(f"[Synth Wave 5 v2] Generating {len(tmpl_schedule)} crisp real-swatch archival layout pages across {script_fams}...")
    synth_records: list[dict[str, Any]] = []
    qc_by_tmpl: dict[str, np.ndarray] = {}
    zoom_sample: np.ndarray | None = None
    tmpl_counts: dict[str, int] = {}

    for idx, tmpl in enumerate(tmpl_schedule):
        fam = script_fams[idx % len(script_fams)]
        pool = line_pools_by_script[fam]
        w = rng.choice([1200, 1300, 1400])
        h = rng.choice([1550, 1650, 1750])
        canvas, regions = synthesize_layout_page(pool, tmpl, width=w, height=h, seed=7200 + idx * 31)
        canvas = _add_crisp_scanner_border(canvas, tmpl, seed=9700 + idx * 17)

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
                "kind": "synth_layout_v2",
                "script_family": fam,
                "template": tmpl,
                "lines": written_lines,
                "width": w,
                "height": h,
            }
        )
        if tmpl not in qc_by_tmpl:
            ov = _draw_qc_overlay(canvas, regions)
            thumb = cv2.resize(ov, (440, 580), interpolation=cv2.INTER_AREA)
            cv2.rectangle(thumb, (0, 0), (440, 34), (20, 22, 26), -1)
            cv2.putText(thumb, f"{tmpl} ({fam})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 244, 248), 1, cv2.LINE_AA)
            qc_by_tmpl[tmpl] = thumb
        if zoom_sample is None and tmpl == "marginal_glosses":
            ov_full = _draw_qc_overlay(canvas, regions)
            cy, cx = h // 4, int(w * 0.42)
            zoom_sample = ov_full[cy : min(h, cy + 680), cx : min(w, cx + 680)].copy()

    qc_order = list(layout_mix.keys())
    thumbs = [qc_by_tmpl[t] for t in qc_order if t in qc_by_tmpl]
    cols = 3
    rows = (len(thumbs) + cols - 1) // cols
    sheet = np.full((rows * 580, cols * 440, 3), 24, dtype=np.uint8)
    for ti, th in enumerate(thumbs):
        r, c = divmod(ti, cols)
        sheet[r * 580 : (r + 1) * 580, c * 440 : (c + 1) * 440] = th
    qc_path = OUT_DIR / "qc_sheet_wave5_commercial_layout.jpg"
    Image.fromarray(cv2.cvtColor(sheet, cv2.COLOR_BGR2RGB)).save(qc_path, format="JPEG", quality=93)
    if zoom_sample is not None:
        Image.fromarray(cv2.cvtColor(zoom_sample, cv2.COLOR_BGR2RGB)).save(
            OUT_DIR / "qc_zoom_1to1_wave5_commercial.jpg", format="JPEG", quality=94
        )

    # Stratified 90/10 full split + Wave-4-matched 160-page balanced training subset (112 real / 48 synth = 70/30!)
    rng.shuffle(real_records)
    rng.shuffle(synth_records)
    n_val_real = max(12, int(round(len(real_records) * 0.10)))
    n_val_synth = max(8, int(round(len(synth_records) * 0.10)))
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

    real_train = [r for r in train_recs if r["kind"] == "real"]
    synth_train = [r for r in train_recs if r["kind"] == "synth_layout_v2"]
    fast_train = real_train[:112] + synth_train[:48]
    rng.shuffle(fast_train)
    fast_val = val_recs[:28]
    (OUT_DIR / "train_wave5_180.txt").write_text(
        "\n".join(f"pages/{r['stem']}.xml" for r in fast_train) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "val_wave5_30.txt").write_text(
        "\n".join(f"pages/{r['stem']}.xml" for r in fast_val) + "\n", encoding="utf-8"
    )

    manifest = {
        "commercial_safe": True,
        "effective_license": audit["effective_license"],
        "target_hf_repo": COMMERCIAL_SAFE_HF_REPO,
        "synth_engine": "layout_synth_v2_real_ccby_swatches_seamless_ink",
        "total_pages": len(real_records) + len(synth_records),
        "real_pages": len(real_records),
        "synth_layout_pages": len(synth_records),
        "train_pages_fast": len(fast_train),
        "val_pages_fast": len(fast_val),
        "quarantined_eval_pages_skipped": quarantined_skipped,
        "blocked_nc_pages_skipped": blocked_nc_skipped,
        "synth_template_counts": tmpl_counts,
        "blla_class_schema": {"baselines": ["default"], "regions": ["text"]},
        "qc_sheet": str(qc_path),
        "qc_zoom": str(OUT_DIR / "qc_zoom_1to1_wave5_commercial.jpg"),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
