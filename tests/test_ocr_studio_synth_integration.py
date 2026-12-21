"""Offline unit & API tests for OCR Studio Clean vs. Wave 3 Synthetic & Wave 4 BLLA integration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from rediscover.ocr.adapters.kraken_wsl import (
    resolve_clean_synth_pair,
    resolve_kraken_seg_model,
    resolve_preset_for_variant,
)
from rediscover.ocr.escalation import recommend_synth_mode_from_probe
from rediscover.ocr.schema import OcrLine, OcrPage
from rediscover.ocr_studio.router import (
    StudioCompareCleanSynthReq,
    StudioDamageProbeReq,
    create_ocr_studio_app,
)


@pytest.mark.parametrize(
    "clean_id,expected_synth_id",
    [
        ("arabic_documentary_ft", "arabic_documentary_ft_synth_v3"),
        ("hebrew_genizah_ft", "hebrew_genizah_ft_synth_v2"),
        ("hebrew_codex_biblia_ft", "hebrew_codex_biblia_ft_synth_v1"),
        ("greek_papyrus_ft", "greek_papyrus_ft_synth_v4"),
        ("greek_byz_ren_ft", "greek_byz_ren_ft_synth_v2"),
        ("german_kanzlei_ft", "german_kanzlei_ft_synth_v2"),
        ("german_kurrent_ft", "german_kurrent_ft_synth_v2"),
        ("western_early_modern_ft", "western_early_modern_ft_synth_v2"),
        ("european_vernacular_em_ft", "european_vernacular_em_ft_synth_v2"),
        ("syriac_codex_ft", "syriac_codex_ft_synth_v2"),
        ("coptic_codex_ft", "coptic_codex_ft_synth_v2"),
        ("ethiopic_geez_ft", "ethiopic_geez_ft_synth_v2"),
        ("sanskrit_devanagari_ft", "sanskrit_devanagari_ft_synth_v2"),
        ("sanskrit_devanagari_apache_ft", "sanskrit_devanagari_apache_ft_synth_v1"),
    ],
)
def test_resolve_clean_synth_pairs_all_11(clean_id: str, expected_synth_id: str) -> None:
    pair = resolve_clean_synth_pair(clean_id)
    assert pair["has_synth_pair"] is True
    assert pair["clean_preset"] == clean_id
    assert pair["synth_preset"] == expected_synth_id
    assert pair["synthetic_augmented"] is False

    # Switching to synth sets synthetic_augmented=True transparently
    sw = resolve_preset_for_variant(clean_id, variant="synth")
    assert sw["preset"] == expected_synth_id
    assert sw["synthetic_augmented"] is True
    assert sw["base_clean_model"] == clean_id

    # Reverse direction from synth -> clean restores exact clean specialist
    back = resolve_preset_for_variant(expected_synth_id, variant="clean")
    assert back["preset"] == clean_id
    assert back["synthetic_augmented"] is False


def test_resolve_kraken_seg_models() -> None:
    stock = resolve_kraken_seg_model("stock_blla")
    assert stock["id"] == "stock_blla"
    assert stock["path"] == ""
    assert stock["synthetic_augmented"] is False

    w4 = resolve_kraken_seg_model("blla_wave4_archival")
    assert w4["id"] == "blla_wave4_archival"
    assert w4["path"].endswith("blla_wave4_archival.mlmodel")
    assert w4["synthetic_augmented"] is True


def test_stage0_damage_recommender_levels() -> None:
    crisp = recommend_synth_mode_from_probe(
        {
            "global_contrast": 0.62,
            "low_contrast_frac": 0.0,
            "contrast_cv": 0.09,
            "max_neighbor_drop": 0.15,
            "bg_std": 14.0,
            "is_globally_faint": False,
            "needs_contrast_rescue": False,
        },
        mat_removed_frac=0.05,
    )
    assert crisp["damage_level"] == "low"
    assert crisp["recommended_variant"] == "clean"
    assert crisp["recommended_synthetic_augmented"] is False
    assert crisp["recommend_wave4_blla"] is False

    stained = recommend_synth_mode_from_probe(
        {
            "global_contrast": 0.28,
            "low_contrast_frac": 0.30,
            "contrast_cv": 0.31,
            "max_neighbor_drop": 0.52,
            "bg_std": 41.0,
            "is_globally_faint": False,
            "needs_contrast_rescue": True,
        },
        mat_removed_frac=0.25,
        multi_directional=True,
    )
    assert stained["damage_level"] == "severe"
    assert stained["recommended_variant"] == "synth"
    assert stained["recommended_synthetic_augmented"] is True
    assert stained["recommend_wave4_blla"] is True
    assert stained["recommended_seg_model"] == "blla_wave4_archival"
    assert len(stained["reasons"]) >= 3


def _make_synthetic_test_scan(tmp_path: Path, *, faint: bool = False) -> tuple[Path, str]:
    scans_dir = tmp_path / "scans" / "test_folio"
    scans_dir.mkdir(parents=True, exist_ok=True)
    img = np.full((320, 260, 3), (190, 205, 220), dtype=np.uint8)
    ink_col = (172, 184, 196) if faint else (25, 28, 32)
    for y in range(45, 280, 36):
        cv2.line(img, (30, y), (220, y), ink_col, 3)
    img_path = scans_dir / "folio_001.jpg"
    cv2.imwrite(str(img_path), img)
    return tmp_path, "test_folio/folio_001.jpg"


def test_studio_api_models_damage_probe_and_compare(tmp_path: Path) -> None:
    data_root, rel_path = _make_synthetic_test_scan(tmp_path, faint=True)
    app = create_ocr_studio_app(data_root=data_root, lemonade_url="http://127.0.0.1:1/api/v1")
    endpoints = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}

    # 1. GET /api/studio/models exposes paired kraken_models & seg_models
    with patch("rediscover.core.llm.client.LLMRouter.list_downloaded_models", return_value=[]), \
         patch("rediscover.core.llm.client.LLMRouter.pick_best_model", return_value=""):
        md = endpoints["/api/studio/models"]()
    assert any(m["id"] == "arabic_documentary_ft" and m["paired_synth_preset"] == "arabic_documentary_ft_synth_v3" for m in md["kraken_models"])
    assert any(m["id"] == "arabic_documentary_ft_synth_v3" and m["synthetic_augmented"] is True for m in md["kraken_models"])
    assert any(s["id"] == "blla_wave4_archival" and s["synthetic_augmented"] is True for s in md["seg_models"])

    # 2. POST /api/studio/damage-probe returns Stage-0 recommendation on faint folio
    pd = endpoints["/api/studio/damage-probe"](
        StudioDamageProbeReq(local_path=rel_path, engine="kraken_arabic_documentary_ft")
    )
    assert pd["base_clean_preset"] == "arabic_documentary_ft"
    assert pd["paired_synth_preset"] == "arabic_documentary_ft_synth_v3"
    assert pd["has_synth_pair"] is True
    assert pd["recommended_variant"] == "synth"
    assert pd["recommended_synthetic_augmented"] is True

    # 3. POST /api/studio/compare-clean-synth runs paired side-by-side diff cleanly (mocked Kraken)
    def _fake_warm(image_path, *, model_path, seg_model_path=None, **kwargs):
        is_synth = "_synth_" in str(model_path)
        txt = "باب الادوية المستعملة في البيمارستان\nصنعة شراب الورد" if is_synth else "باب الادوية المستعله في البيمارستن\nصنعة شراب الورد"
        lines = [OcrLine(text=ln, confidence=0.91 if is_synth else 0.79) for ln in txt.splitlines()]
        return OcrPage(
            page_num=1,
            image_path=str(image_path),
            text=txt,
            engine="kraken_wsl",
            model_used=str(model_path),
            confidence=0.91 if is_synth else 0.79,
            lines=lines,
        )

    with patch("rediscover.ocr.adapters.kraken_daemon.transcribe_page_kraken_warm", side_effect=_fake_warm):
        cd = endpoints["/api/studio/compare-clean-synth"](
            StudioCompareCleanSynthReq(
                local_path=rel_path,
                engine="kraken_arabic_documentary_ft",
                seg_model="blla_wave4_archival",
                clean_mat=False,
            )
        )
    assert cd["clean"]["preset"] == "arabic_documentary_ft"
    assert cd["clean"]["synthetic_augmented"] is False
    assert cd["synth"]["preset"] == "arabic_documentary_ft_synth_v3"
    assert cd["synth"]["synthetic_augmented"] is True
    assert cd["seg_model_id"] == "blla_wave4_archival"
    assert cd["seg_synthetic_augmented"] is True
    assert cd["changed_lines"] == 1
    assert len(cd["diff_rows"]) == 2
    assert cd["diff_rows"][0]["changed"] is True
    assert cd["diff_rows"][1]["changed"] is False
