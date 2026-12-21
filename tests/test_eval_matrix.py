"""Unit tests for the Stratified OCR Evaluation Matrix and multi-script lex3 scoring."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from rediscover.ocr.eval_matrix import (
    build_custom_dir_pack,
    decision_gate,
    evaluate_pack,
    score_prediction_vs_gt,
)
from rediscover.ocr.lexicon import lexical_page_score, lexicon_hits


def test_multiscript_lexicon_and_scoring() -> None:
    # European Early Modern seed lexicon
    eu = lexicon_hits("Dear sir I received your letter from London about the ship cargo", "european")
    assert eu["lex3"] >= 8
    assert lexical_page_score("Dear sir I received your letter from London", 0.9, "european") > 0

    # Ground-truth metric scoring (exact match vs noisy match)
    exact = score_prediction_vs_gt("שלום רב לכבוד אדוני היקר", "שלום רב לכבוד אדוני היקר", "hebrew")
    assert exact["cer"] == 0.0 and exact["tri_f1"] == 1.0 and exact["word_prec"] == 1.0
    # Vocalized Arabic (with tashkil/harakat) must NOT split words at diacritics!
    vow = score_prediction_vs_gt("وَالْمَقَامِ الْمَحْمُودِ لِنَبِيِّكَ", "والمقام المحمود لنبيك", "arabic")
    assert vow["cer"] == 0.0 and vow["gt_word_hits"] == 3
    noisy = score_prediction_vs_gt("שלומ רב לכבד אדוני", "שלום רב לכבוד אדוני היקר", "hebrew")
    assert 0.35 < noisy["tri_f1"] < 0.95
    assert decision_gate(0.85) == "PRODUCTION_READY"
    assert decision_gate(0.65) == "TUNE_PREPROCESS_OR_POST"
    assert decision_gate(0.40) == "NEEDS_FINETUNE"


def test_custom_pack_and_stratified_eval_runner(tmp_path: Path) -> None:
    src = tmp_path / "src_folios"
    src.mkdir()
    for i, txt in enumerate(["Dear sir I received your letter from London about the cargo", "Captain sent news from Amsterdam harbor with freight"], 1):
        img = np.full((120, 200, 3), 210, dtype=np.uint8)
        cv2.imwrite(str(src / f"doc_{i}.jpg"), img)
        (src / f"doc_{i}.txt").write_text(txt, encoding="utf-8")

    data_root = tmp_path / "data"
    pack = build_custom_dir_pack(
        source_dir=src,
        pack_id="prize_test",
        script="european",
        language="English",
        region="Atlantic",
        century="18th c.",
        data_root=data_root,
    )
    assert pack["item_count"] == 2

    def _fake_engine(engine, image_path, item, **kwargs):
        return {
            "text": item["gt_text"] if item["item_id"] == "doc_1" else "xxxx yyyy zzzz",
            "confidence": 0.92 if item["item_id"] == "doc_1" else 0.35,
            "stage": "mock",
            "needs_investigation": item["item_id"] == "doc_2",
            "model_used": "mock_v1",
            "sec": 0.1,
        }

    with patch("rediscover.ocr.eval_matrix._run_single_engine", side_effect=_fake_engine):
        res = evaluate_pack("prize_test", engines=["raw_kraken"], data_root=data_root, run_id="unit_run")

    assert res["item_count"] == 2
    assert len(res["strata_summary"]) == 1
    assert res["strata_summary"][0]["region"] == "Atlantic"
    assert len(res["low_certainty"]) == 1
    assert res["low_certainty"][0]["item_id"] == "doc_2"
    assert (data_root / "eval" / "matrix" / "unit_run.json").exists()
    assert (data_root / "eval" / "matrix" / "unit_run_report.md").exists()
    assert (data_root / "eval" / "matrix" / "unit_run_low_certainty.jsonl").exists()


def test_vlm_repetition_guard_ignores_spatial_spaces() -> None:
    from rediscover.ocr.adapters.lemonade_vision import _collapse_line_repetition, _has_repetition_loop

    # Wide spatial padding between page numbers (e.g. "7          51") must NEVER abort VLM streaming!
    padded = '{"confidence": 0.9, "lines": ["7' + (" " * 140) + '51"]}'
    assert not _has_repetition_loop(padded)
    assert "…" not in _collapse_line_repetition("7" + (" " * 40) + "51")

    # Genuine phrase repetition loops MUST still be caught
    looped = '{"lines": ["' + ("et de la terre " * 12) + '"]}'
    assert _has_repetition_loop(looped)
    assert "…" in _collapse_line_repetition("et de la terre " * 5)


def test_multiscript_kraken_presets_and_eval_pack_image_route(tmp_path: Path) -> None:
    from rediscover.ocr.adapters.kraken_wsl import KRAKEN_MODELS, default_kraken_preset_for_script
    from rediscover.ocr_studio.router import create_ocr_studio_app

    assert default_kraken_preset_for_script("latin") == "latin_catmus"
    assert default_kraken_preset_for_script("european") == "european_mccatmus"
    assert default_kraken_preset_for_script("greek") in {"greek_byz_ren_ft", "greek_minuscule"}
    assert default_kraken_preset_for_script("cyrillic") == "slavonic_cyrillic"
    assert KRAKEN_MODELS["latin_catmus"]["rtl"] is False
    assert KRAKEN_MODELS["european_mccatmus"]["rtl"] is False
    assert KRAKEN_MODELS["greek_minuscule"]["rtl"] is False

    # Verify eval_packs/ path resolution works for Inspect in Layout Lab!
    pack_img = tmp_path / "eval" / "packs" / "demo_pack" / "imgs" / "sample.jpg"
    pack_img.parent.mkdir(parents=True)
    cv2.imwrite(str(pack_img), np.full((60, 80, 3), 220, dtype=np.uint8))

    app = create_ocr_studio_app(data_root=tmp_path)
    img_route = next(r for r in app.routes if getattr(r, "path", "") == "/api/studio/image")
    resp = img_route.endpoint(path="eval_packs/demo_pack/imgs/sample.jpg")
    assert Path(resp.path) == pack_img.resolve()


def test_dataset_hygiene_auditor_catches_contamination() -> None:
    from rediscover.ocr.eval_matrix import audit_item_hygiene

    # 1. Bilingual recto trap (T-S 13J13.2 pattern: Recto is Hebrew, Verso is Arabic, labeled Arabic)
    bilingual = {
        "item_id": "pgp_944",
        "shelfmark": "T-S 13J13.2",
        "script": "arabic",
        "gt_text": ("שלומות רבות כמימי ארובות וחמלה וחנינה מלפני דר מעונה\n" * 4) + "\n(verso)\n" + ("الحمد لله رب العالمين\n" * 8),
    }
    res1 = audit_item_hygiene(bilingual)
    assert "WRONG_OR_MIXED_RECTO_SCRIPT" in res1["issues"]

    # 2. Wrong folio / wrong side trap (fluent Hebrew output, high conf + high lex3, near-zero GT overlap)
    wrong_folio = {"item_id": "pgp_504", "shelfmark": "Bodl. MS heb. a 3/32", "script": "hebrew", "gt_text": "על שמך בריין יבנו ויצליחו"}
    rec_wrong = {"script": "hebrew", "confidence": 0.88, "lex3": 163, "tri_f1": 0.201, "word_rec": 0.019}
    res2 = audit_item_hygiene(wrong_folio, rec_wrong)
    assert "SUSPECT_FOLIO_OR_SIDE_MISMATCH" in res2["issues"]

    # 3. Multi-fragment join trap
    join_it = {"item_id": "pgp_4719", "shelfmark": "T-S 10J32.6 + T-S 10J9.24", "script": "hebrew", "gt_text": "בשמ רחמ"}
    res3 = audit_item_hygiene(join_it)
    assert "MULTI_FRAGMENT_JOIN" in res3["issues"]


def test_eval_run_gt_enrichment_and_bulk_campaign_import(tmp_path: Path) -> None:
    import json
    import sqlite3
    from rediscover.ocr_studio.router import BulkImportCampaignReq, create_ocr_studio_app

    # Stage a mock pack + run + campaign + explorer DB
    (tmp_path / "eval" / "packs" / "demo").mkdir(parents=True)
    (tmp_path / "eval" / "matrix").mkdir(parents=True)
    (tmp_path / "eval" / "campaigns").mkdir(parents=True)
    (tmp_path / "eval" / "packs" / "demo" / "manifest.json").write_text(
        json.dumps({"pack_id": "demo", "items": [{"item_id": "doc_1", "gt_text": "Human GT text"}]}),
        encoding="utf-8",
    )
    (tmp_path / "eval" / "matrix" / "camp1.json").write_text(
        json.dumps({"run_id": "camp1", "pack_id": "demo", "records": [{"item_id": "doc_1", "pred_sample": "OCR"}]}),
        encoding="utf-8",
    )
    (tmp_path / "eval" / "campaigns" / "camp1.json").write_text(
        json.dumps(
            {
                "run_id": "camp1",
                "results": [
                    {"item_id": "doc_1", "shelfmark": "T-S Ar.40.1", "quality_tier": "GOLD_HIGH", "text": "צפה מרחם עסל וזית לוגע אלעינין מתקאל דרחם"},
                    {"item_id": "doc_2", "shelfmark": "T-S Ar.40.2", "quality_tier": "NEEDS_INVESTIGATION", "text": "xx"},
                ],
            }
        ),
        encoding="utf-8",
    )
    db_fp = tmp_path / "rediscover.db"
    conn = sqlite3.connect(str(db_fp))
    conn.execute("CREATE TABLE documents (doc_id TEXT PRIMARY KEY, uri TEXT, title TEXT, author TEXT, date_ah TEXT, region TEXT, genre TEXT, domain TEXT, source_type TEXT, token_count INT, metadata_json TEXT, date_ce INT)")
    conn.execute("CREATE TABLE passages (doc_id TEXT, seq_idx INT, heading TEXT, page_ref TEXT, raw_text TEXT)")
    conn.commit()
    conn.close()

    app = create_ocr_studio_app(data_root=tmp_path, db_path=db_fp)
    detail_route = next(r for r in app.routes if getattr(r, "path", "") == "/api/studio/eval/run/{run_id}")
    detail = detail_route.endpoint("camp1")
    assert detail["records"][0]["gt_text"] == "Human GT text"
    assert "צפה מרחם" in detail["records"][0]["full_text"]

    bulk_route = next(r for r in app.routes if getattr(r, "path", "") == "/api/studio/eval/bulk-import-explorer")
    res = bulk_route.endpoint(BulkImportCampaignReq(run_id="camp1", min_tier="USABLE_MED"))
    assert res["imported_docs"] == 1 and res["skipped_docs"] == 1


def test_studio_auto_routing_respects_arabic_latin_greek_eval_packs(tmp_path: Path) -> None:
    from rediscover.ocr_studio.router import StudioOcrBlocksReq, create_ocr_studio_app

    p_ar = tmp_path / "eval" / "packs" / "gold20_arabic_regional" / "imgs" / "BULAC_MS_ARA_1926_0157.jpg"
    p_ar.parent.mkdir(parents=True)
    cv2.imwrite(str(p_ar), np.full((80, 120, 3), 220, dtype=np.uint8))

    app = create_ocr_studio_app(data_root=tmp_path)
    ocr_route = next(r for r in app.routes if getattr(r, "path", "") == "/api/studio/ocr-blocks")
    captured = {}

    def _fake_esc(p, **kwargs):
        captured.update(kwargs)
        return {"mode": "escalation_ladder", "blocks": [], "combined_text": "ok", "total_words": 1}

    with patch("rediscover.ocr.escalation.escalate_ocr_page", side_effect=_fake_esc):
        ocr_route.endpoint(StudioOcrBlocksReq(local_path="eval_packs/gold20_arabic_regional/imgs/BULAC_MS_ARA_1926_0157.jpg", engine="auto"))
    assert captured["kraken_preset"] in {"arabic_documentary_ft", "arabic_tarima"}
    assert captured["script"] == "arabic"
