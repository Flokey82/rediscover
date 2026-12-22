"""Unit tests for the Archival Substrate & Physical-Defect Survey + Material Library Builder.

Covers:
  1. Synthetic substrate feature detection:
     - Laid-paper 1D FFT spectral peak > smooth sheet
     - Horizontal fiber anisotropy > isotropic vellum
     - Fold crease detection (`crease_count >= 1`, `crease_score > smooth`)
     - Water tidemark stain detection (`water_stain_score > smooth`)
     - Framing classification (`dark_cradle`, `cudl_blue_mat`, `jts_grid`)
     - Ink-masking invariance (adding heavy dark text lines barely shifts pure substrate L*a*b*)
  2. Strict zero-leakage quarantine enforcement in `harvest_substrate_library()`
     (eval stems and eval-pack paths are NEVER harvested into the material library).
  3. End-to-end `run_substrate_survey()` producing JSON, Markdown, contact sheet,
     and working `load_script_substrate_profile()` lookup.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import cv2
import numpy as np

from rediscover.ocr.synth_lab import (
    analyze_document_substrate,
    harvest_substrate_library,
    load_script_substrate_profile,
    run_substrate_survey,
)
from rediscover.ocr.synth_lab.multi_orient_composer import (
    _add_fold_creases,
    _add_water_tidemarks,
    _make_archival_background,
)


def _make_smooth_vellum(w: int = 512, h: int = 640, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (178.0, 202.0, 218.0), dtype=np.float32)
    img += rng.normal(0.0, 2.2, size=(h, w, 1)).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def test_laid_paper_fft_and_fiber_anisotropy() -> None:
    smooth = _make_smooth_vellum(512, 640, seed=11)

    # Laid rag paper with strong horizontal wire lines (pitch = 5.0 px)
    laid = smooth.astype(np.float32).copy()
    yy = np.arange(laid.shape[0], dtype=np.float32)[:, None]
    laid += (np.sin(2.0 * math.pi * yy / 5.0) * 6.5)[:, :, None]
    laid_u8 = np.clip(laid, 0, 255).astype(np.uint8)

    # Papyrus with strong horizontal reed fiber striations
    rng = np.random.default_rng(19)
    pap = np.full((640, 512, 3), (125.0, 158.0, 186.0), dtype=np.float32)
    fib_h = cv2.resize(
        rng.normal(0.0, 1.0, size=(220, 10)).astype(np.float32),
        (512, 640),
        interpolation=cv2.INTER_LINEAR,
    )
    pap += (fib_h * 11.0)[:, :, None]
    pap_u8 = np.clip(pap, 0, 255).astype(np.uint8)

    m_smooth = analyze_document_substrate(smooth)
    m_laid = analyze_document_substrate(laid_u8)
    m_pap = analyze_document_substrate(pap_u8)

    assert m_smooth is not None and m_laid is not None and m_pap is not None
    assert m_laid["laid_line_score"] > m_smooth["laid_line_score"] * 2.0
    assert m_laid["laid_line_score"] >= 8.0
    assert m_pap["fiber_anisotropy"] > 0.35
    assert abs(m_smooth["fiber_anisotropy"]) < 0.15
    assert m_pap["material"] == "papyrus_fibrous"


def test_crease_and_water_stain_detectors() -> None:
    smooth = _make_smooth_vellum(600, 760, seed=23)

    # Fold creases
    creased = smooth.astype(np.float32).copy()
    _add_fold_creases(creased, random.Random(42), np.random.default_rng(42), count=3)
    creased_u8 = np.clip(creased, 0, 255).astype(np.uint8)

    # Water stains with crisp dark tidemarks
    stained = smooth.astype(np.float32).copy()
    _add_water_tidemarks(stained, random.Random(77), np.random.default_rng(77), count=3)
    stained_u8 = np.clip(stained, 0, 255).astype(np.uint8)

    m_smooth = analyze_document_substrate(smooth)
    m_crease = analyze_document_substrate(creased_u8)
    m_water = analyze_document_substrate(stained_u8)

    assert m_smooth is not None and m_crease is not None and m_water is not None
    assert m_crease["crease_count"] >= 1
    assert m_crease["crease_score"] > m_smooth["crease_score"] + 0.12
    assert m_water["water_stain_score"] > m_smooth["water_stain_score"] + 0.20
    assert m_water["water_stain_score"] >= 0.25


def test_framing_detectors_dark_cradle_cudl_blue_and_jts_grid() -> None:
    for mode in ("dark_cradle", "cudl_blue_mat", "jts_grid"):
        canvas, _, actual_mode, _, _ = _make_archival_background(
            700, 900, random.Random(100), framing_mode=mode, substrate_kind="clean_laid_rag", use_real_swatches=False
        )
        assert actual_mode == mode
        metrics = analyze_document_substrate(canvas)
        assert metrics is not None
        assert metrics["framing_mode"] == mode, f"Expected {mode}, got {metrics['framing_mode']}"
        assert 0.35 <= metrics["leaf_fill_ratio"] <= 0.96


def test_ink_masking_invariance() -> None:
    blank = _make_smooth_vellum(640, 800, seed=55)
    written = blank.copy()
    # Draw dense dark manuscript text lines covering ~15% of the page
    for idx, y in enumerate(range(70, 740, 38)):
        cv2.putText(
            written,
            f"Historical witness line {idx:02d} et medicamentum optima",
            (40, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (22, 24, 28),
            2,
            cv2.LINE_AA,
        )

    m_blank = analyze_document_substrate(blank)
    m_written = analyze_document_substrate(written)
    assert m_blank is not None and m_written is not None
    assert m_written["ink_area_frac"] > m_blank["ink_area_frac"] + 0.04
    # Pure substrate CIE L*a*b* should remain nearly invariant despite dense dark ink!
    assert abs(m_written["lab_l_p50"] - m_blank["lab_l_p50"]) < 1.5
    assert abs(m_written["lab_a_p50"] - m_blank["lab_a_p50"]) < 1.2
    assert abs(m_written["lab_b_p50"] - m_blank["lab_b_p50"]) < 1.5


def test_zero_leakage_quarantine_in_harvest_substrate_library(tmp_path: Path) -> None:
    # Build a fake eval pack manifest containing a held-out stem
    eval_root = tmp_path / "eval"
    pack_imgs = eval_root / "packs" / "gold20_genizah_hebrew" / "imgs"
    pack_imgs.mkdir(parents=True)
    eval_img_path = pack_imgs / "heldout_genizah_folio_999.jpg"
    cv2.imwrite(str(eval_img_path), _make_smooth_vellum(700, 900, seed=1))
    (eval_root / "packs" / "gold20_genizah_hebrew" / "manifest.json").write_text(
        json.dumps(
            {
                "items": [
                    {
                        "item_id": "heldout_genizah_folio_999",
                        "image_path": str(eval_img_path),
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    # Create a train pool containing:
    #  1) A clean train image (MUST be harvested)
    #  2) A leaked copy with the same stem as the held-out eval folio (MUST be blocked!)
    #  3) An eval_pack tagged record (MUST be blocked!)
    train_dir = tmp_path / "train_pool"
    train_dir.mkdir()
    ok_train = train_dir / "clean_train_hebrew_001.jpg"
    leaked_copy = train_dir / "heldout_genizah_folio_999.jpg"
    cv2.imwrite(str(ok_train), _make_smooth_vellum(700, 900, seed=2))
    cv2.imwrite(str(leaked_copy), _make_smooth_vellum(700, 900, seed=3))

    candidates = [
        {
            "path": ok_train,
            "script": "hebrew_genizah",
            "corpus_name": "train_genizah",
            "split": "train_pool",
            "harvest_eligible": True,
        },
        {
            "path": leaked_copy,
            "script": "hebrew_genizah",
            "corpus_name": "train_genizah",
            "split": "train_pool",
            "harvest_eligible": True,
        },
        {
            "path": eval_img_path,
            "script": "hebrew_genizah",
            "corpus_name": "eval_gold20",
            "split": "eval_pack",
            "harvest_eligible": False,
        },
    ]

    lib_dir = tmp_path / "lib"
    idx = harvest_substrate_library(
        candidates,
        output_dir=lib_dir,
        eval_root=eval_root,
        swatch_size=192,
    )
    assert idx["zero_leakage_verified"] is True
    assert idx["eval_overlap_count"] == 0
    assert idx["skipped_eval_candidates"] == 2
    assert idx["swatch_count"] >= 1
    harvested_stems = {s["source_stem"] for s in idx["swatches"]}
    assert harvested_stems == {"clean_train_hebrew_001"}
    assert "heldout_genizah_folio_999" not in harvested_stems


def test_end_to_end_survey_and_profile_loader(tmp_path: Path) -> None:
    corpora_root = tmp_path / "corpora_htr"
    scans_root = tmp_path / "scans"
    eval_root = tmp_path / "eval"
    eval_packs = eval_root / "packs"
    out_dir = tmp_path / "survey_out"
    lib_dir = tmp_path / "substrate_lib"

    # Populate synthetic corpora across 3 scripts + 1 eval pack
    heb_dir = corpora_root / "hebrew_biblia_med"
    pap_dir = corpora_root / "s13_greek_helldate"
    pgp_dir = scans_root / "med_pgp_1001"
    eval_heb = eval_packs / "gold20_genizah_hebrew" / "imgs"
    for d in (heb_dir, pap_dir, pgp_dir, eval_heb):
        d.mkdir(parents=True)

    # Hebrew codex smooth vellum
    for i in range(3):
        img = _make_smooth_vellum(640, 820, seed=100 + i)
        cv2.imwrite(str(heb_dir / f"biblia_{i:02d}.jpg"), img)

    # Greek papyrus fibrous tan
    for i in range(3):
        rng = np.random.default_rng(200 + i)
        pap = np.full((760, 620, 3), (120.0, 152.0, 182.0), dtype=np.float32)
        fib = cv2.resize(rng.normal(0.0, 1.0, size=(240, 12)).astype(np.float32), (620, 760))
        pap = np.clip(pap + (fib * 10.0)[:, :, None], 0, 255).astype(np.uint8)
        cv2.imwrite(str(pap_dir / f"papyrus_{i:02d}.jpg"), pap)

    # Cairo Genizah scan on CUDL blue mat
    cudl, _, _, _, _ = _make_archival_background(
        680, 860, random.Random(300), framing_mode="cudl_blue_mat", substrate_kind="folded_creased_genizah", use_real_swatches=False
    )
    cv2.imwrite(str(pgp_dir / "pgp_1001_f1.jpg"), cudl)

    # Eval pack image (measured in stats, strictly excluded from library harvest!)
    eval_img = eval_heb / "gold_eval_only_01.jpg"
    cv2.imwrite(str(eval_img), _make_smooth_vellum(640, 820, seed=400))
    (eval_packs / "gold20_genizah_hebrew" / "manifest.json").write_text(
        json.dumps({"items": [{"item_id": "gold_eval_only_01", "image_path": str(eval_img)}]}),
        encoding="utf-8",
    )

    rep = run_substrate_survey(
        corpora_root=corpora_root,
        scans_root=scans_root,
        eval_packs_root=eval_packs,
        eval_root=eval_root,
        output_dir=out_dir,
        library_dir=lib_dir,
        max_per_corpus=10,
        workers=2,
        harvest_library=True,
        swatch_size=192,
    )

    assert rep["summary"]["total_images_surveyed"] == 8
    assert rep["summary"]["train_pool_images"] == 7
    assert rep["summary"]["eval_pack_images"] == 1
    assert rep["summary"]["scripts_covered"] == 3
    assert rep["material_library"]["zero_leakage_verified"] is True
    assert rep["material_library"]["eval_overlap_count"] == 0
    assert rep["material_library"]["swatch_count"] >= 3

    json_p = Path(rep["json_path"])
    md_p = Path(rep["md_path"])
    atlas_p = Path(rep["summary"]["atlas_qc_path"])
    assert json_p.exists()
    assert md_p.exists()
    assert atlas_p.exists()
    md_txt = md_p.read_text(encoding="utf-8")
    assert "Rediscover Archival Substrate & Physical-Defect Atlas" in md_txt
    assert "greek_papyrus" in md_txt

    # Verify profile loader hook resolves both exact and alias names
    prof_pap = load_script_substrate_profile("greek_papyrus", survey_json=json_p)
    assert prof_pap["script"] == "greek_papyrus"
    assert prof_pap["sample_count"] == 3
    assert prof_pap["dominant_material"] == "papyrus_fibrous"
    assert abs(sum(prof_pap["composer_substrate_weights"].values()) - 1.0) < 0.02

    prof_alias = load_script_substrate_profile("hebrew", survey_json=json_p)
    assert prof_alias["script"] == "hebrew_genizah"
    assert prof_alias["sample_count"] >= 1


def test_harvest_substrate_library_commercial_safe_only_blocks_nc_and_unverified(tmp_path: Path) -> None:
    comm_img = tmp_path / "greek_eparchos_16c" / "eparchos_page_01.jpg"
    nc_biblia = tmp_path / "hebrew_biblia_med" / "biblia_page_01.jpg"
    nc_img_split = tmp_path / "em_italian_episearch_18c" / "episearch_page_01.jpg"
    unverified = tmp_path / "mystery_private_scans" / "unknown_page_01.jpg"
    for idx, p in enumerate((comm_img, nc_biblia, nc_img_split, unverified), start=1):
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), _make_smooth_vellum(700, 900, seed=10 + idx))

    candidates = [
        {"path": str(comm_img), "script": "greek_byzantine", "corpus_name": "greek_eparchos_16c", "split": "train_pool", "harvest_eligible": True},
        {"path": str(nc_biblia), "script": "hebrew_codex", "corpus_name": "hebrew_biblia_med", "split": "train_pool", "harvest_eligible": True},
        {"path": str(nc_img_split), "script": "european_early_modern", "corpus_name": "em_italian_episearch_18c", "split": "train_pool", "harvest_eligible": True},
        {"path": str(unverified), "script": "other_archival", "corpus_name": "mystery_private_scans", "split": "train_pool", "harvest_eligible": True},
    ]

    lib_out = tmp_path / "comm_safe_lib"
    idx_doc = harvest_substrate_library(
        candidates,
        output_dir=lib_out,
        eval_root=None,
        swatch_size=192,
        commercial_safe_only=True,
    )
    assert idx_doc["commercial_safe_only"] is True
    assert idx_doc["skipped_non_commercial_candidates"] == 3
    assert idx_doc["swatch_count"] >= 1
    assert all(s["source_corpus"] == "greek_eparchos_16c" for s in idx_doc["swatches"])
    assert all(s["source_license"] == "CC-BY-4.0" for s in idx_doc["swatches"])


def test_quilt_real_swatch_preserve_axis_avoids_laid_paper_crosshatch() -> None:
    from rediscover.ocr.synth_lab.multi_orient_composer import (
        _quilt_real_swatch,
        _should_preserve_grain_axis,
    )

    assert _should_preserve_grain_axis(material="laid_rag_paper") is True
    assert _should_preserve_grain_axis(material="papyrus_fibrous") is True
    assert _should_preserve_grain_axis(material="foxed_parchment", anisotropy=0.10) is False
    assert _should_preserve_grain_axis(material="water_stained_rag", anisotropy=0.35) is True

    # Build a synthetic laid-paper swatch with crisp horizontal wire lines
    ys = np.arange(256, dtype=np.float32)[:, None]
    laid = 195.0 + 18.0 * np.sin(2.0 * np.pi * ys / 10.0)
    sw = np.repeat(laid[:, :, None], 3, axis=2)
    sw = np.broadcast_to(sw, (256, 256, 3)).copy().astype(np.uint8)

    def _hv_bias(img_f32: np.ndarray) -> float:
        gray = cv2.cvtColor(np.clip(img_f32, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        ex, ey = float(np.mean(gx * gx)), float(np.mean(gy * gy))
        return (ey - ex) / max(1e-6, ey + ex)

    preserved = _quilt_real_swatch(sw, 640, 640, random.Random(7), np.random.default_rng(7), preserve_axis=True)
    rotated = _quilt_real_swatch(sw, 640, 640, random.Random(7), np.random.default_rng(7), preserve_axis=False)

    # Horizontal wire lines produce strong vertical gradient (ey >> ex => positive bias)
    bias_preserved = _hv_bias(preserved)
    bias_rotated = _hv_bias(rotated)
    assert bias_preserved > 0.60, f"Expected preserved horizontal grain (>0.60), got {bias_preserved:.3f}"
    assert bias_preserved > bias_rotated + 0.30, (
        f"Expected preserve_axis=True ({bias_preserved:.3f}) to preserve orientation much better than "
        f"preserve_axis=False ({bias_rotated:.3f})"
    )


def test_quilt_real_swatch_multi_swatch_tone_matching_and_peer_selector() -> None:
    from rediscover.ocr.synth_lab.multi_orient_composer import (
        _quilt_real_swatch,
        _select_tone_matched_peer_swatches,
    )

    pool = [
        {"swatch_id": "sw0", "lab_median": [75.0, 2.0, 12.0]},
        {"swatch_id": "sw1", "lab_median": [76.0, 2.5, 11.5]},
        {"swatch_id": "sw2", "lab_median": [74.0, 1.5, 13.0]},
        {"swatch_id": "sw_far", "lab_median": [30.0, 20.0, -15.0]},
    ]
    peers = _select_tone_matched_peer_swatches(pool[0], pool, random.Random(11), max_peers=2, max_lab_delta=10.0)
    peer_ids = {p["swatch_id"] for p in peers}
    assert peer_ids == {"sw1", "sw2"}
    assert "sw0" not in peer_ids
    assert "sw_far" not in peer_ids

    # Build 3 distinct noisy swatches with slightly different mean brightness; DC alignment must keep output smooth
    rng_np = np.random.default_rng(123)
    sw0 = np.clip(190.0 + rng_np.normal(0.0, 6.0, (256, 256, 3)), 0, 255).astype(np.uint8)
    sw1 = np.clip(165.0 + rng_np.normal(0.0, 6.0, (256, 256, 3)), 0, 255).astype(np.uint8)
    sw2 = np.clip(215.0 + rng_np.normal(0.0, 6.0, (256, 256, 3)), 0, 255).astype(np.uint8)

    out = _quilt_real_swatch(
        sw0, 720, 540, random.Random(9), np.random.default_rng(9), extra_swatches=[sw1, sw2], preserve_axis=False
    )
    assert out.shape == (540, 720, 3)
    # Output mean should stay close to sw0's ~190 (modulo gentle vignette), with low macro patchiness
    assert 160.0 < float(out.mean()) < 200.0
    # Macro block std (128px downsampled) should stay small (no checkerboard brightness jumps from sw1/sw2)
    low = cv2.GaussianBlur(out.mean(axis=2), (65, 65), 0)
    assert float(np.std(low)) < 10.0


