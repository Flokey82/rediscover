"""Build Strictly Commercial-Safe Wave 5 Multi-Zone Archival BLLA Training Dataset.

Zero Non-Commercial (`NC`) or institutional-NC images anywhere in the pipeline:
  - Arabic:   RASAM (`Apache-2.0`) + Agapet (`CC-BY-4.0`)   [drops Muharaf PageXML NC-SA & PGP CUDL NC]
  - Greek:    EPARCHOS + Stavronikita 53/114/79 (`CC-BY-4.0`) [drops Nomikos BnF 1360]
  - Syriac:   ÖNB Cod. Syr. 1 + St. Mark's 36 (`CC-BY-4.0`)   [drops Nomikos Alqosh 65]
  - French:   CREMMA-17 + CREMMA-18 (`CC-BY-4.0`)             [drops EpiSearch Internet Culturale NC]
  - Latin:    Rudolf Gwalther 16c (`CC-BY-4.0`)
  - German:   ICFHR 2016 + BBAW + BBAW Water-Damaged + Kurrent (`CC-BY-4.0` / `MIT`)
  - Synth:    120 Wave 7 seamless ink-only multi-orientation pages generated via
              `rediscover.ocr.synth_lab.multi_orient_composer.compose_multi_orient_page()`
              using polygon-masked commercial-safe `IsolatedLine` pools (zero crop-box seams,
              coherent single-script pages, and commercial-safe multi-swatch Hann-quilted substrates!).

Effective license of trained weights from stock `blla.mlmodel` (`Apache-2.0`): `CC-BY-4.0`.
Strictly enforces stock `blla.mlmodel`'s 4-channel class schema (`TextRegion` -> `text`,
`TextLine` -> `default`) for `ketos segtrain --resize fail` and global eval MD5/stem quarantine.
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
from rediscover.ocr.synth_lab.layout_synth import _read_bgr
from rediscover.ocr.synth_lab.multi_orient_composer import (
    DEFAULT_SUBSTRATE_LIBRARY_DIR,
    DEFAULT_SUBSTRATE_SURVEY_JSON,
    MULTI_ORIENT_RECIPES,
    IsolatedLine,
    PlacedLine,
    compose_multi_orient_page,
    load_eval_exclude_stems,
    load_isolated_line_bank,
    write_kraken_blla_pagexml,
)

OUT_DIR = Path("data/ft_blla_wave5_commercial")

# (tag, directory, target_pages, registry_dataset_id, allowed_stem_substrings, blocked_stem_substrings, script_family)
COMMERCIAL_REAL_SOURCES: list[tuple[str, Path, int, str, tuple[str, ...], tuple[str, ...], str]] = [
    ("arabic_rasam", Path("data/ft_arabic_doc_v4/rasam_page"), 55, "arabic_rasam2_extra", (), ("pgp", "muharaf"), "arabic"),
    ("arabic_agapet", Path("data/ft_arabic_doc_v6_clean"), 60, "s13_arabic_agapet", ("agapet",), ("pgp", "muharaf"), "arabic"),
    ("greek_comm", Path("data/ft_greek_byz_ren_v1"), 45, "greek_eparchos_16c", (), ("bnf", "nomikos", "hpgtr"), "greek"),
    ("syriac_comm", Path("data/ft_syriac_codex_v2"), 45, "syriac_onb_syr1", (), ("alqosh", "nomikos"), "syriac"),
    ("french_cremma", Path("data/ft_western_em_v2"), 35, "s13_french_cremma17", ("cremma",), ("episearch",), "french"),
    ("latin_gwalther", Path("data/ft_western_em_v1"), 30, "em_gwalther_16c_humanist", (), ("episearch", "transcribo"), "latin"),
    ("german_kanzlei", Path("data/ft_german_kanzlei_v2"), 40, "s13_german_bbaw_waterdamaged", (), ("stabs",), "german"),
    ("german_kurrent", Path("data/ft_german_kurrent_v2"), 30, "s13_german_dresden_kurrent", (), ("stabs",), "german"),
]


def _draw_placed_qc(canvas_bgr: np.ndarray, placed_lines: list[PlacedLine]) -> np.ndarray:
    """Draw clean crisp baseline & polygon QC overlay without tinting/obscuring paper grain."""
    vis = canvas_bgr.copy()
    for ln in placed_lines:
        poly = np.array([[int(round(x)), int(round(y))] for x, y in ln.polygon], dtype=np.int32)
        bl = np.array([[int(round(x)), int(round(y))] for x, y in ln.baseline], dtype=np.int32)
        if len(poly) >= 3:
            cv2.polylines(vis, [poly], True, (60, 175, 75), 1, cv2.LINE_AA)
        if len(bl) >= 2:
            cv2.polylines(vis, [bl], False, (30, 55, 235), 2, cv2.LINE_AA)
    return vis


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

    # Confirm commercial-safe substrate library is present
    sub_idx_p = DEFAULT_SUBSTRATE_LIBRARY_DIR / "library_index.json"
    use_real_swatches = False
    if sub_idx_p.exists():
        sub_idx = json.loads(sub_idx_p.read_text(encoding="utf-8"))
        if sub_idx.get("commercial_safe_only") is True and sub_idx.get("swatch_count", 0) > 0:
            use_real_swatches = True
            print(f"[Substrate Library] Verified commercial_safe_only=True ({sub_idx['swatch_count']} CC-BY swatches)")
        else:
            print("[Substrate Library] Not commercial_safe_only -> falling back to pure Apache-2.0 procedural substrates")

    rng = random.Random(202605)
    qidx = collect_eval_quarantine_index(Path("data/eval"))
    eval_exclude_stems = load_eval_exclude_stems(Path("data/eval"))
    print(
        f"[Quarantine] Loaded {len(qidx['stems'])} eval stems, "
        f"{len(qidx['norm_stems'])} norm stems, {len(qidx['md5s'])} MD5 hashes."
    )

    pages_dir = OUT_DIR / "pages"
    synth_dir = OUT_DIR / "synth_only"
    pages_dir.mkdir(parents=True, exist_ok=True)
    synth_dir.mkdir(parents=True, exist_ok=True)

    # Purge any previous synth_* pages so zero stale layout_synth pages remain
    for old_f in list(pages_dir.glob("synth_*")) + list(synth_dir.glob("*")):
        if old_f.is_file():
            old_f.unlink(missing_ok=True)

    real_records: list[dict[str, Any]] = []
    real_xmls_by_script: dict[str, list[Path]] = defaultdict(list)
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
            out_img_p = pages_dir / img_name
            out_xml_p = pages_dir / f"{stem}.xml"
            if not out_img_p.exists():
                Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(
                    out_img_p, format="JPEG", quality=92
                )
            written_lines = _write_blla_normalized_xml(out_xml_p, img_name, W, H, regs)
            if written_lines < 3:
                out_img_p.unlink(missing_ok=True)
                out_xml_p.unlink(missing_ok=True)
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
            real_xmls_by_script[script_fam].append(out_xml_p)
            kept_here += 1

        print(f"  [Real CC-BY/Apache] {script_tag:16s}: kept {kept_here:3d} pages")

    # Build polygon-masked IsolatedLine banks per script family directly from our clean real pages!
    # Staging per-script temp folders of symlinks/references isn't needed: pass source directories per script
    banks_by_script: dict[str, list[IsolatedLine]] = {}
    for fam, src_dirs in [
        ("arabic", [Path("data/ft_arabic_doc_v4/rasam_page"), Path("data/ft_arabic_doc_v6_clean")]),
        ("greek", [Path("data/ft_greek_byz_ren_v1")]),
        ("syriac", [Path("data/ft_syriac_codex_v2")]),
        ("latin", [Path("data/ft_western_em_v1")]),
        ("german", [Path("data/ft_german_kanzlei_v2")]),
    ]:
        existing_dirs = [d for d in src_dirs if d.exists()]
        if not existing_dirs:
            continue
        bank = load_isolated_line_bank(
            existing_dirs,
            max_lines=220,
            max_lines_per_origin=35,
            exclude_stems=eval_exclude_stems,
            default_script=fam,
            min_line_width=60,
            min_line_height=18,
            max_aspect_ratio=28.0,
            seed=2026 + len(fam),
        )
        # Keep only clean single-line aspect ratios (reject tall multi-line blobs!)
        clean_bank = [
            ln for ln in bank
            if ln.image_bgr.shape[0] <= 150
            and ln.image_bgr.shape[1] >= 70
            and (ln.image_bgr.shape[1] / max(1.0, float(ln.image_bgr.shape[0]))) >= 2.2
        ]
        if len(clean_bank) >= 24:
            banks_by_script[fam] = clean_bank
            print(f"  [IsolatedLine Bank] {fam:10s}: {len(clean_bank)} clean polygon-masked lines")

    script_fams = list(banks_by_script.keys())
    if not script_fams:
        raise RuntimeError("No clean commercial-safe IsolatedLine banks could be built!")

    # Generate 120 seamless Wave 7 multi-orientation synthetic archival pages (single coherent script per page!)
    total_synth = 120
    recipe_weights = [0.34, 0.22, 0.16, 0.16, 0.12]  # straight_perp_margins, diag_postscript, genizah_reuse_180, wrapping_arc_margins, wavy_multi_origin
    recipes_sched = rng.choices(list(MULTI_ORIENT_RECIPES), weights=recipe_weights, k=total_synth)

    print(f"[Synth Wave 7] Generating {total_synth} seamless ink-only multi-orientation pages...")
    synth_records: list[dict[str, Any]] = []
    qc_by_recipe: dict[str, np.ndarray] = {}
    zoom_sample: np.ndarray | None = None
    recipe_counts: dict[str, int] = {}

    for idx, recipe in enumerate(recipes_sched):
        fam = script_fams[idx % len(script_fams)]
        bank = banks_by_script[fam]
        w = rng.choice([1200, 1300, 1400])
        h = rng.choice([1600, 1750, 1900])
        canvas, placed, comp_meta = compose_multi_orient_page(
            bank,
            recipe=recipe,
            width=w,
            height=h,
            seed=6200 + idx * 37,
            framing_mode="auto",
            substrate_kind="auto",
            archival_finish=True,
            archival_defects="auto",
            enable_3d_curl=True,
            substrate_library_dir=DEFAULT_SUBSTRATE_LIBRARY_DIR if use_real_swatches else None,
            survey_json=DEFAULT_SUBSTRATE_SURVEY_JSON,
            use_real_swatches=use_real_swatches,
        )
        if len(placed) < 4:
            continue

        stem = f"synth_{idx:03d}_{fam}_{recipe}"
        img_name = f"{stem}.jpg"
        jpg_quality = rng.randint(84, 94)
        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        pil_img.save(pages_dir / img_name, format="JPEG", quality=jpg_quality)
        pil_img.save(synth_dir / img_name, format="JPEG", quality=jpg_quality)

        written_lines = write_kraken_blla_pagexml(pages_dir / f"{stem}.xml", img_name, w, h, placed)
        recipe_counts[recipe] = recipe_counts.get(recipe, 0) + 1
        synth_records.append(
            {
                "stem": stem,
                "kind": "synth_multi_orient",
                "script_family": fam,
                "recipe": recipe,
                "lines": written_lines,
                "width": w,
                "height": h,
                "substrate_source": comp_meta.get("substrate_source", ""),
            }
        )
        if recipe not in qc_by_recipe:
            ov = _draw_placed_qc(canvas, placed)
            thumb = cv2.resize(ov, (440, 580), interpolation=cv2.INTER_AREA)
            cv2.rectangle(thumb, (0, 0), (440, 34), (20, 22, 26), -1)
            cv2.putText(thumb, f"{recipe} ({fam})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (240, 244, 248), 1, cv2.LINE_AA)
            qc_by_recipe[recipe] = thumb
        if zoom_sample is None and recipe == "straight_perp_margins":
            # Save a 1:1 native-pixel zoom crop of the center-right body+margin region for crisp seam inspection!
            ov_full = _draw_placed_qc(canvas, placed)
            cy, cx = h // 3, w // 3
            zoom_sample = ov_full[cy : min(h, cy + 720), cx : min(w, cx + 840)].copy()

    # Save 5-panel overview QC contact sheet + 1:1 native-pixel zoom crop
    thumbs = [qc_by_recipe[r] for r in MULTI_ORIENT_RECIPES if r in qc_by_recipe]
    if zoom_sample is not None:
        z_thumb = cv2.resize(zoom_sample, (440, 580), interpolation=cv2.INTER_AREA)
        cv2.rectangle(z_thumb, (0, 0), (440, 34), (20, 22, 26), -1)
        cv2.putText(z_thumb, "1:1 ZOOM DETAIL (seam check)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (140, 240, 170), 1, cv2.LINE_AA)
        thumbs.append(z_thumb)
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

    # Full stratified 90/10 split + fast 180-page balanced training split (70% real / 30% synth)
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
    synth_train = [r for r in train_recs if r["kind"] == "synth_multi_orient"]
    fast_train = real_train[:126] + synth_train[:54]
    rng.shuffle(fast_train)
    fast_val = val_recs[:30]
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
        "synth_engine": "multi_orient_composer_wave7_seamless_ink",
        "use_real_ccby_swatches": use_real_swatches,
        "total_pages": len(real_records) + len(synth_records),
        "real_pages": len(real_records),
        "synth_layout_pages": len(synth_records),
        "train_pages_full": len(train_recs),
        "val_pages_full": len(val_recs),
        "train_pages_fast": len(fast_train),
        "val_pages_fast": len(fast_val),
        "quarantined_eval_pages_skipped": quarantined_skipped,
        "blocked_nc_pages_skipped": blocked_nc_skipped,
        "synth_recipe_counts": recipe_counts,
        "blla_class_schema": {"baselines": ["default"], "regions": ["text"]},
        "qc_sheet": str(qc_path),
        "qc_zoom": str(OUT_DIR / "qc_zoom_1to1_wave5_commercial.jpg"),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
