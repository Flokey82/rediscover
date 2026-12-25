"""Unit tests for dual-component realistic bleed-through & high-density text synthesis."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from rediscover.ocr.synthetic.bleedthrough_dense import (
    extract_clean_ink_density,
    generate_dense_bleedthrough_dataset,
    synthesize_high_density_page,
)
from rediscover.ocr.synthetic.decompose import compose_document, decompose_document
from rediscover.ocr.synthetic.operators_ink import apply_verso_bleedthrough
from rediscover.ocr.synthetic.pipeline import degrade_page
from rediscover.ocr.synthetic.presets import DOMAIN_PRESETS


def _make_fake_handwriting_line(w: int = 560, h: int = 64, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (218, 230, 238), dtype=np.uint8)
    for x in range(18, w - 24, 15):
        y_top = int(rng.integers(10, 24))
        y_bot = int(rng.integers(40, 56))
        cv2.line(img, (x + 4, y_top), (x, y_bot), (38, 44, 58), 2)
        cv2.ellipse(img, (x + 6, 34), (5, 8), 15, 0, 360, (42, 48, 62), 1)
    return img


def test_dual_component_high_density_verso_bleedthrough_operator() -> None:
    page = np.full((600, 500, 3), (215, 228, 236), dtype=np.uint8)
    # Sparse 4-line letter so density_mult > 1 clearly increases verso coverage
    for y in (110, 210, 310, 410):
        cv2.putText(page, "Wien den 14 May 1834", (60, y), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 1.0, (30, 36, 52), 2)

    layers_lo = decompose_document(page)
    layers_hi = decompose_document(page)
    _, meta_lo = apply_verso_bleedthrough(
        layers_lo,
        np.random.default_rng(7),
        opacity_range=(0.12, 0.14),
        sharp_core_weight=0.0,
        verso_density_multiplier=1.0,
    )
    _, meta_hi = apply_verso_bleedthrough(
        layers_hi,
        np.random.default_rng(7),
        opacity_range=(0.44, 0.48),
        sharp_core_weight=0.45,
        verso_density_multiplier=2.2,
        cross_writing_prob=1.0,
    )

    assert meta_hi["sharp_core_weight"] == 0.45
    assert meta_hi["extra_verso_passes"] >= 1
    assert meta_hi["cross_written"] is True
    # Heavy dual-component dense bleed should add significantly more optical extra_density than mild bleed
    assert float(layers_hi.extra_density.mean()) > 2.2 * float(layers_lo.extra_density.mean())
    out = compose_document(layers_hi)
    assert out.shape == page.shape and out.dtype == np.uint8


def test_heavy_bleedthrough_presets_run_cleanly_in_pipeline() -> None:
    page = np.full((520, 440, 3), (222, 232, 240), dtype=np.uint8)
    for y in range(70, 460, 46):
        cv2.putText(page, "Hochwohlgeborener Herr!", (36, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (32, 36, 46), 2)

    for pname in ("heavy_bleedthrough_letter", "dense_manuscript_bleedthrough"):
        assert pname in DOMAIN_PRESETS
        res = degrade_page(page, preset=pname, tier=1, severity="medium", damage_budget="all", seed=19)
        assert res.image_bgr.shape == page.shape
        bleed_ops = [op for op in res.meta.get("ops", []) if op.get("op") == "verso_bleedthrough"]
        assert len(bleed_ops) == 1
        assert bleed_ops[0]["opacity"] >= 0.24
        assert bleed_ops[0]["sharp_core_weight"] >= 0.35


def test_synthesize_high_density_page_and_batch_export(tmp_path: Path) -> None:
    lines = [(_make_fake_handwriting_line(seed=i), f"Zeile Nummer {i + 1} aus Wien") for i in range(40)]
    od, alpha = extract_clean_ink_density(lines[0][0])
    assert od.shape[:2] == lines[0][0].shape[:2]
    assert float(alpha.max()) > 0.5

    # Compare standard vs high-density packing (tighter line_pitch_ratio packs significantly more lines!)
    std_page = synthesize_high_density_page(lines, width=1000, height=1300, target_line_height=56, line_pitch_ratio=1.18, seed=11)
    dense_page = synthesize_high_density_page(
        lines,
        verso_lines=lines[::-1],
        width=1000,
        height=1300,
        columns=2,
        target_line_height=50,
        line_pitch_ratio=0.78,
        bleedthrough_opacity=(0.35, 0.52),
        sharp_core_weight=0.45,
        verso_density_multiplier=1.8,
        ruled_paper=True,
        line_alignment="freeform",
        paper_style="blue_notebook",
        seed=12,
    )
    assert len(dense_page.lines) > 2 * len(std_page.lines)
    assert dense_page.image_bgr.shape == (1300, 1000, 3)
    # Validate emitted PageXML parses cleanly and preserves exact GT text
    root = ET.fromstring(dense_page.pagexml)
    xml_lines = root.findall(".//{http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15}TextLine")
    assert len(xml_lines) == len(dense_page.lines)
    assert xml_lines[0].find(".//{http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15}Unicode").text == dense_page.lines[0].text

    # Test batch dataset generator (PageXML + cropped line pairs)
    src_dir = tmp_path / "src_lines"
    src_dir.mkdir()
    pairs = []
    for i, (im, txt) in enumerate(lines[:16]):
        p = src_dir / f"l_{i:02d}.png"
        cv2.imwrite(str(p), im)
        pairs.append((p, txt))

    out_dir = tmp_path / "dense_shard"
    summary = generate_dense_bleedthrough_dataset(pairs, out_dir, n_pages=2, export_line_crops=True, seed=99)
    assert summary["n_pages"] == 2
    assert summary["total_recto_lines"] >= 30
    assert (out_dir / "manifest.json").exists()
    assert len(list((out_dir / "pages").glob("*.xml"))) == 2
    assert len(list((out_dir / "lines").glob("*.gt.txt"))) == summary["total_recto_lines"]


def test_all_ten_technical_and_notebook_paper_styles_and_snapping() -> None:
    from rediscover.ocr.synthetic.bleedthrough_dense import snap_y_to_paper_lines
    from rediscover.ocr.synthetic.operators_substrate import NOTEBOOK_PAPER_STYLES, apply_substrate_fiber_texture

    assert len(NOTEBOOK_PAPER_STYLES) == 10
    page = np.full((640, 480, 3), (232, 236, 238), dtype=np.uint8)
    for idx, style in enumerate(NOTEBOOK_PAPER_STYLES):
        layers = decompose_document(page)
        layers, meta = apply_substrate_fiber_texture(layers, np.random.default_rng(100 + idx), style=style, strength=0.25)
        assert float(np.abs(layers.substrate_micro).max()) > 0.02, f"{style} rendered empty ruling"
        rg = meta.get("rule_geometry")
        assert rg is not None and len(rg["horizontal_ys"]) >= 6
        out = compose_document(layers)
        assert out.shape == page.shape

    # Verify baseline snapping places baselines close to rule_ys (+/- jitter), while freeform ignores them
    lines = [(_make_fake_handwriting_line(seed=i), f"Zeile {i + 1}") for i in range(30)]
    snapped_pg = synthesize_high_density_page(
        lines,
        width=900,
        height=1200,
        paper_ruling="millimeter_paper",
        line_alignment="snapped",
        snap_jitter_px=2.5,
        seed=55,
    )
    free_pg = synthesize_high_density_page(
        lines,
        width=900,
        height=1200,
        paper_ruling="gz_paper",
        line_alignment="freeform",
        seed=56,
    )
    assert snapped_pg.meta["alignment"]["snapped_lines"] >= 8
    assert snapped_pg.meta["alignment"]["freeform_lines"] == 0
    assert free_pg.meta["alignment"]["freeform_lines"] >= 8
    assert free_pg.meta["alignment"]["snapped_lines"] == 0

    # Verify standalone snap_y_to_paper_lines helper
    y0, ry = snap_y_to_paper_lines(2, 50, [100.0, 150.0, 200.0, 250.0], np.random.default_rng(3), jitter_px=2.0)
    assert ry == 200.0
    assert abs((y0 + 50 * 0.72) - 200.0) <= 4.0

    # Verify new domain presets run cleanly end-to-end
    for pname in ("millimeter_engineering_pad", "gz_drafting_sheet", "ledger_columnar_book"):
        assert pname in DOMAIN_PRESETS
        res = degrade_page(page, preset=pname, tier=1, severity="medium", damage_budget="all", allow_archival_mat=False, seed=77)
        assert res.image_bgr.shape == page.shape

