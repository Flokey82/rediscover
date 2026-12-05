"""Tests for Option 5: Next-Wave Synthetic Data Lab (`rediscover.ocr.synth_lab`).

Covers:
  1. Real-vs-Synthetic Realism Calibrator (`calibrator.py`)
  2. Error-Driven Defect Weight Optimizer (`weight_optimizer.py`)
  3. Multi-Zone Layout & Segmentation Synthetic PAGE-XML Generator (`layout_synth.py`)
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from rediscover.ocr.datasets.preflight import run_preflight_audit
from rediscover.ocr.synth_lab import (
    LAYOUT_TEMPLATES,
    calibrate_real_vs_synthetic,
    generate_layout_synthetic_set,
    optimize_preset_weights,
    render_calibration_markdown,
    render_optimizer_markdown,
)


def _make_text_page(
    path: Path,
    *,
    bg_bgr: tuple[int, int, int],
    ink_bgr: tuple[int, int, int],
    blur_ksize: int = 0,
    seed: int = 1,
) -> None:
    rng = np.random.default_rng(seed)
    img = np.full((320, 480, 3), bg_bgr, dtype=np.int16)
    img = np.clip(img + rng.integers(-6, 7, size=img.shape), 0, 255).astype(np.uint8)
    for idx, y in enumerate(range(45, 290, 42)):
        cv2.putText(
            img,
            f"Historical line sample {idx} alpha beta",
            (24, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            ink_bgr,
            2,
            cv2.LINE_AA,
        )
    if blur_ksize >= 3:
        img = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), 1.4)
    cv2.imwrite(str(path), img)


def test_real_vs_synthetic_calibrator_detects_alignment_and_drift(tmp_path: Path) -> None:
    real_dir = tmp_path / "real"
    good_synth = tmp_path / "synth_good"
    bad_synth = tmp_path / "synth_bad"
    real_dir.mkdir()
    good_synth.mkdir()
    bad_synth.mkdir()

    for i in range(4):
        # Warm parchment, moderate faded iron-gall ink, mild optical blur
        _make_text_page(real_dir / f"r_{i}.jpg", bg_bgr=(175, 200, 218), ink_bgr=(85, 92, 105), blur_ksize=3, seed=10 + i)
        _make_text_page(good_synth / f"g_{i}.jpg", bg_bgr=(178, 202, 220), ink_bgr=(82, 90, 102), blur_ksize=3, seed=20 + i)
        # Sterile pure white background + pitch-black razor-sharp ink (high drift!)
        _make_text_page(bad_synth / f"b_{i}.jpg", bg_bgr=(252, 252, 252), ink_bgr=(5, 5, 5), blur_ksize=0, seed=30 + i)

    rep_good = calibrate_real_vs_synthetic(real_dir, good_synth)
    rep_bad = calibrate_real_vs_synthetic(real_dir, bad_synth)

    assert rep_good["alignment_score"] > rep_bad["alignment_score"]
    assert rep_good["alignment_score"] >= 70.0
    assert rep_bad["verdict"] in {"NEEDS_TUNING", "HIGH_DRIFT"}
    assert any(h["metric"] in {"ink_bg_contrast", "bg_lab_b", "log_laplacian_var"} for h in rep_bad["tuning_hints"])

    md = render_calibration_markdown(rep_bad)
    assert "Real-vs-Synthetic Realism Calibration" in md
    assert "Tuning Hints" in md


def test_error_driven_weight_optimizer_derives_bounded_wave4_overrides(tmp_path: Path) -> None:
    inv_path = tmp_path / "inv.jsonl"
    rows = [
        {
            "detected_script": "hebrew",
            "preset": "hebrew_genizah_ft",
            "total_words": 4,
            "contrast_probe": {"status": "globally_faint", "global_contrast": 0.14, "contrast_cv": 0.2, "max_neighbor_drop": 0.4, "bg_std": 18.0, "is_globally_faint": True},
            "edge_rescues": ["mirror_offset(retinex_log)", "unmasked_full_guard(sauvola_soft)"],
            "reasons": ["globally_faint(0.14)", "low_word_yield(4)"],
        },
        {
            "detected_script": "hebrew",
            "preset": "hebrew_genizah_ft",
            "total_words": 5,
            "contrast_probe": {"status": "patchy", "global_contrast": 0.25, "contrast_cv": 0.62, "max_neighbor_drop": 0.85, "bg_std": 28.0, "is_globally_faint": False},
            "edge_rescues": ["cross_script->arabic(strikethrough_clean)"],
            "reasons": ["low_word_yield(5)"],
        },
    ]
    inv_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    chaos_path = tmp_path / "chaos.json"
    chaos_path.write_text(
        json.dumps(
            {
                "top_chaotic": [
                    {
                        "chaos_score": 0.82,
                        "missed_writing_alert": True,
                        "word_capture_ratio": 0.12,
                        "components": {"orientation_entropy": 0.55, "line_spacing_cv": 0.92, "crowding_ratio": 0.95, "ink_heterogeneity": 0.88},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    plan = optimize_preset_weights(
        base_preset_name="genizah_fragment",
        investigation_jsonl=inv_path,
        chaos_audit_json=chaos_path,
        script_filter="hebrew",
    )
    assert plan["telemetry_summary"]["investigation_records"] == 2
    assert plan["telemetry_summary"]["chaos_audit_records"] == 1
    assert plan["recommended_training_mix"]["synthetic_ratio"] <= 0.33
    assert plan["recommended_training_mix"]["tier2_frac"] <= 0.55
    assert len(plan["changes"]) >= 3
    for val in plan["recommended_preset_overrides"].values():
        assert 0.04 <= float(val) <= 0.92
    assert abs(sum(plan["recommended_layout_synth_mix"].values()) - 1.0) <= 0.02

    md = render_optimizer_markdown(plan)
    assert "Error-Driven Wave 4 Synthetic Weight Plan" in md


def test_multi_zone_layout_synth_generates_valid_pagexml_and_passes_preflight(tmp_path: Path) -> None:
    # Create a tiny synthetic line-pair source pool
    line_src = tmp_path / "clean_lines"
    line_src.mkdir()
    sample_texts = [
        "In principio erat verbum",
        "Accipe cinnabaris uncias duas",
        "Misce cum melle et coque leniter",
        "Pompa sollemnis in foro civitatis",
    ]
    for i, txt in enumerate(sample_texts):
        img = np.full((64, 520, 3), (242, 240, 232), dtype=np.uint8)
        cv2.putText(img, txt, (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 28, 25), 2, cv2.LINE_AA)
        cv2.imwrite(str(line_src / f"ln_{i:02d}.png"), img)
        (line_src / f"ln_{i:02d}.gt.txt").write_text(txt, encoding="utf-8")

    out_dir = tmp_path / "layout_out"
    summary = generate_layout_synthetic_set(
        source_dir=line_src,
        output_dir=out_dir,
        count=len(LAYOUT_TEMPLATES),
        templates=list(LAYOUT_TEMPLATES),
        seed=101,
        width=900,
        height=1200,
        qc_sheet=True,
    )
    assert summary["pages_generated"] == len(LAYOUT_TEMPLATES)
    assert summary["lines_placed"] >= 40
    assert Path(summary["qc_sheet_path"]).exists()

    # Verify every generated PAGE-XML parses cleanly with TextRegion custom types, Baselines & verbatim GT
    xmls = sorted(out_dir.glob("*.xml"))
    assert len(xmls) == len(LAYOUT_TEMPLATES)
    seen_region_types: set[str] = set()
    for xp in xmls:
        root = ET.parse(xp).getroot()
        for reg in (el for el in root.iter() if el.tag.endswith("TextRegion")):
            seen_region_types.add(reg.attrib.get("custom", ""))
        unicodes = [el.text for el in root.iter() if el.tag.endswith("Unicode") and el.text]
        assert len(unicodes) >= 6
        assert all(u in sample_texts for u in unicodes)

    assert any("MarginaliaZone" in rt for rt in seen_region_types)
    assert any("InterlinearZone" in rt for rt in seen_region_types)
    assert any("TableCell" in rt for rt in seen_region_types)

    # Confirm generated layout shard passes our Option 3 Pre-Flight Audit cleanly!
    pf = run_preflight_audit(out_dir, expected_script="latin", eval_root=None, max_recommended_line_width=1200)
    assert pf["verdict"] == "PASS"
    assert pf["missing_baselines"] == 0
    assert pf["pages"] == len(LAYOUT_TEMPLATES)
