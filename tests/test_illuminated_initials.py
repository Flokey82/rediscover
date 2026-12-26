"""Tests for clean-room Apache-2.0 Illuminated / Kadelle Initial & Rare-Glyph Synthesizer."""
from __future__ import annotations

import xml.etree.ElementTree as ET
import numpy as np
import pytest

from rediscover.ocr.datasets.char_balancer import balance_training_lines
from rediscover.ocr.synthetic.illuminated_initials import (
    INITIAL_STYLES,
    build_illuminated_pagexml,
    synthesize_illuminated_block,
    synthesize_rare_glyph_line,
)

PAGE_NS = {"p": "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"}


@pytest.mark.parametrize("style", INITIAL_STYLES)
def test_synthesize_illuminated_block_all_styles(style: str) -> None:
    lines = (
        [
            "Ϧⲉⲛ ⲡⲓⲭⲣⲟⲛⲟⲥ ⲉⲧⲉⲙⲙⲁⲩ ⲛⲉ ⲟⲩⲟⲛ ⲟⲩⲣⲱⲙⲓ",
            "Ⲁϥⲥⲁϫⲓ ⲛⲉⲙ ⲛⲓⲡⲣⲉⲥⲃⲩⲧⲉⲣⲟⲥ ϧⲉⲛ ⲧⲉⲕⲕⲗⲏⲥⲓⲁ",
            "Ⲟⲩⲟϩ ⲁⲩϯⲱⲟⲩ ⲙ̀ⲫϯ ϧⲉⲛ ⲟⲩⲛⲓϣϯ ⲛ̀ⲣⲁϣⲓ",
        ]
        if style == "coptic_polychrome_ekthetic"
        else [
            "Österreichische Artzeney-Ordnung ¶ 4 (§ 9, † 1665)",
            "Man nehme ½ Pfund Quecksilber & ¾ Lot Ysop-Wasser,",
            "siede solches mit Äpfel-Safft über gelindem Feuer.",
        ]
    )
    res = synthesize_illuminated_block(lines, style=style, width=900, height=360, seed=42)

    img = res["image"]
    assert isinstance(img, np.ndarray)
    assert img.shape == (360, 900, 3)
    assert img.dtype == np.uint8
    # Verify actual dark ink / pigment strokes exist on parchment (not a flat canvas)
    assert float(img.std()) > 10.0
    assert int(img.min()) < 120

    # Verify drop_capital geometry & anchored line 0 coverage
    dc = res["drop_capital"]
    assert dc["char"] == lines[0][0]
    assert dc["style"] == style
    bx0, by0, bx1, by1 = dc["bbox"]
    assert 0 <= bx0 < bx1 <= 900
    assert 0 <= by0 < by1 <= 360

    out_lines = res["lines"]
    assert len(out_lines) == 3
    assert out_lines[0]["has_illuminated_initial"] is True
    assert out_lines[0]["text"] == lines[0]
    assert out_lines[1]["has_illuminated_initial"] is False

    l0_xs = [pt[0] for pt in out_lines[0]["polygon"]]
    l0_ys = [pt[1] for pt in out_lines[0]["polygon"]]
    # Anchored line 0 polygon must encompass both the drop-cap and body text within image bounds
    assert min(l0_xs) <= bx0
    assert max(l0_xs) >= bx1
    assert 0 <= min(l0_xs) < max(l0_xs) <= 900
    assert 0 <= min(l0_ys) < max(l0_ys) <= 360

    # Parse SegmOnto PAGE-XML and confirm DropCapitalZone + MainZone + TextEquiv
    root = ET.fromstring(res["xml_text"])
    regions = root.findall(".//p:TextRegion", PAGE_NS)
    customs = [r.attrib.get("custom", "") for r in regions]
    assert any("DropCapitalZone" in c for c in customs)
    assert any("MainZone" in c for c in customs)
    xml_lines = root.findall(".//p:TextLine", PAGE_NS)
    assert len(xml_lines) == 4  # 1 DropCapitalLine + 3 MainZone lines
    assert xml_lines[0].findtext(".//p:Unicode", default="", namespaces=PAGE_NS) == lines[0][0]
    assert xml_lines[1].findtext(".//p:Unicode", default="", namespaces=PAGE_NS) == lines[0]


def test_synthesize_illuminated_block_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="Unknown initial style"):
        synthesize_illuminated_block(["Test line"], style="nonexistent_style")
    with pytest.raises(ValueError, match="at least one non-empty line"):
        synthesize_illuminated_block(["   ", ""])


@pytest.mark.parametrize(
    ("script", "sample_text"),
    [
        ("german", "Österreich, Ärzte, Übersicht: ¶ 4, ¼, ½ & ¾ Pfund, § 9, † 1888, Quecksilber, Xaver, Ybbs, Fluß ſehr"),
        ("coptic", "Ϧⲉⲛ ⲫⲣⲁⲛ ⲙ̀ⲫⲓⲱⲧ: Ⲁ Ⲃ Ⲅ Ⲇ Ⲉ Ⲟ Ⲡ Ⲣ Ⲱ — ϣ ϥ ϧ ϩ ϫ ϭ ϯ (ⳉ)"),
        ("greek", "Ἀρχὴ σοφίας φόβος Κυρίου — Α Β Γ Δ Ε Ζ Η Θ Ι Κ Λ Μ Ν Ξ Ο Π Ρ Σ Τ Υ Φ Χ Ψ Ω"),
    ],
)
def test_synthesize_rare_glyph_line_scripts_and_autofit(script: str, sample_text: str) -> None:
    res = synthesize_rare_glyph_line(sample_text, script=script, height=76, width=920, seed=11)
    img = res["image"]
    assert img.shape == (76, 920, 3)
    assert img.dtype == np.uint8
    assert int(img.min()) < 110
    assert res["text"] == sample_text
    assert res["script"] == script
    bx0, by0, bx1, by1 = res["bbox"]
    assert 0 <= bx0 < bx1 <= 920
    assert 0 <= by0 < by1 <= 76


def test_illuminated_records_interoperate_with_char_balancer() -> None:
    coptic_res = synthesize_illuminated_block(
        [
            "Ϧⲉⲛ ⲡⲓⲭⲣⲟⲛⲟⲥ ⲉⲧⲉⲙⲙⲁⲩ ϧⲉⲛ ⲧⲉⲕⲕⲗⲏⲥⲓⲁ",
            "Ⲁϥⲥⲁϫⲓ ⲛⲉⲙ ⲛⲓⲡⲣⲉⲥⲃⲩⲧⲉⲣⲟⲥ ⳉ",
        ],
        style="coptic_polychrome_ekthetic",
        seed=9,
    )
    # Build synthetic training records compatible with balance_training_lines()
    records = [
        {"text": "ⲁⲩⲱ ⲁϥϫⲟⲟⲥ ⲛⲁⲩ ϫⲉ ⲙⲡⲣⲣϩⲟⲧⲉ", "substyle": "sahidic_upright", "has_illuminated_initial": False}
        for _ in range(12)
    ]
    for ln in coptic_res["lines"]:
        records.append({
            "text": ln["text"],
            "substyle": "bohairic_ekthetic",
            "has_illuminated_initial": ln["has_illuminated_initial"],
        })

    balanced = balance_training_lines(
        records,
        style="coptic_codex",
        min_char_floor=6,
        max_repeat=4,
        boost_illuminated=True,
    )
    # Illuminated + rare Bohairic ϧ / ⳉ lines must be upsampled in balanced train set
    out_recs = balanced["balanced_records"]
    khai_lines = [r for r in out_recs if "ϧ" in r["text"]]
    illum_lines = [r for r in out_recs if r.get("has_illuminated_initial")]
    assert len(khai_lines) >= 2
    assert len(illum_lines) >= 2
    assert balanced["after_stats"]["illuminated_initial_lines"] >= 2
    assert balanced["after_stats"]["n_lines"] > len(records)


def test_build_illuminated_pagexml_escapes_special_chars() -> None:
    xml_str = build_illuminated_pagexml(
        "test_folio.jpg",
        800,
        400,
        [
            {
                "text": "Österreich & <Kanzlei> ¶ 4",
                "has_illuminated_initial": True,
                "baseline": [[10, 80], [500, 80]],
                "polygon": [[10, 20], [500, 20], [500, 90], [10, 90]],
            }
        ],
        drop_capital={"char": "Ö", "bbox": [10, 20, 70, 88], "polygon": [[10, 20], [70, 20], [70, 88], [10, 88]]},
    )
    root = ET.fromstring(xml_str)
    texts = [el.text for el in root.findall(".//p:Unicode", PAGE_NS)]
    assert texts == ["Ö", "Österreich & <Kanzlei> ¶ 4"]


def test_real_swatch_and_procedural_substrate_modes() -> None:
    proc = synthesize_illuminated_block(["Österreich ¶ 4"], style="kadelle_kanzlei", width=720, height=280, seed=5, use_real_swatches=False)
    assert proc["substrate_source"] == "procedural_parchment"
    assert "Apache-2.0" in proc["license"]

    real = synthesize_illuminated_block(["Österreich ¶ 4"], style="kadelle_kanzlei", width=720, height=280, seed=5, use_real_swatches=True)
    assert real["image"].shape == (280, 720, 3)
    assert real["substrate_source"].startswith(("real_ccby_swatch:", "procedural_parchment"))

    custom_bg = np.full((280, 720, 3), (200, 215, 225), dtype=np.uint8)
    provided = synthesize_illuminated_block(["Österreich ¶ 4"], style="kadelle_kanzlei", width=720, height=280, seed=5, substrate_bg=custom_bg)
    assert provided["substrate_source"] == "provided_substrate_bg"
