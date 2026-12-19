"""Offline unit tests for FAIR model attribution (`exporter.py`) and 26B->31B re-audit queue."""

from __future__ import annotations

import csv
import importlib.util
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from rediscover.core.exporter import classify_ai_model_tier, export_fair_release
from rediscover.core.store import RediscoverStore

_REAUDIT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "reaudit_26b_queue.py"
_SPEC = importlib.util.spec_from_file_location("reaudit_26b_queue", _REAUDIT_PATH)
assert _SPEC and _SPEC.loader
reaudit_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(reaudit_mod)


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [
        ("Gemma-4-31B-it-MTP-GGUF", "dense_verified"),
        ("Qwen3.6-27B-MTP-GGUF", "dense_verified"),
        ("Gemma-4-26B-A4B-it-MTP-GGUF", "lightweight_moe_triage"),
        ("Qwen4-35B-A3B-GGUF-UD-Q4_K_XL", "lightweight_moe_triage"),
        ("llama-3-14b-instruct", "standard_local"),
        ("llama-3-8b-instruct", "lightweight_moe_triage"),
        ("", "none"),
        ("none", "none"),
        (None, "none"),
    ],
)
def test_classify_ai_model_tier(model_name: str | None, expected: str) -> None:
    assert classify_ai_model_tier(model_name) == expected


def test_export_fair_release_stamps_model_attribution_and_iso_lang(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    out_dir = tmp_path / "fair_out"
    store = RediscoverStore(db_path)

    with store.conn:
        store.conn.execute(
            """
            INSERT INTO documents (doc_id, domain, uri, title, author, date_ah, region, genre, source_type, token_count)
            VALUES ('doc_la_1', 'latin_medieval', 'urn:test:la:1', 'Herbarius Test', 'Anon', 1250, 'Italy', 'medicine', 'corpus', 100)
            """
        )
        store.conn.execute(
            """
            INSERT INTO clusters (
                cluster_id, domain, variant_key, canonical_form, variant_forms_json,
                total_occurrences, doc_count, idf_score, attestation_kind, dict_status
            )
            VALUES
                (101, 'latin_medieval', 'diasatirion', 'diasatirion', '{"diasatirion": 12}', 12, 6, 4.5, 'independent_clean', 'unattested'),
                (102, 'latin_medieval', 'unguentumx', 'unguentumx', '{"unguentumx": 8}', 8, 5, 3.8, 'independent_clean', 'unrecorded_variant')
            """
        )
        store.conn.execute(
            """
            INSERT INTO dossiers (
                cluster_id, model_used, transliteration, english_gloss, category,
                etymology_and_variants, summary, is_mystery, confidence
            )
            VALUES
                (101, 'Gemma-4-31B-it-MTP-GGUF', 'diasatirion', 'orchid electuary', 'medical',
                 'Greek loan', 'Dense verified note', 0, 'high'),
                (102, 'Gemma-4-26B-A4B-it-MTP-GGUF', 'unguentumx', 'salve variant', 'medical',
                 'Latin', 'MoE triage note', 1, 'medium')
            """
        )

    res = export_fair_release(store, out_dir, domain="latin_medieval", max_tei_entries=10, version="0.3.0")
    assert res["clusters_exported"] == 2
    assert res["tei_entries"] == 2

    # 1. clusters.csv has explicit ai_model_used & ai_model_tier columns
    with (out_dir / "clusters.csv").open("r", encoding="utf-8", newline="") as f:
        rows = {int(r["cluster_id"]): r for r in csv.DictReader(f)}
    assert rows[101]["ai_model_used"] == "Gemma-4-31B-it-MTP-GGUF"
    assert rows[101]["ai_model_tier"] == "dense_verified"
    assert rows[102]["ai_model_used"] == "Gemma-4-26B-A4B-it-MTP-GGUF"
    assert rows[102]["ai_model_tier"] == "lightweight_moe_triage"

    # 2. lexicon.tei.xml stamps model + tier + human_verified inside <sense>
    tei_xml = (out_dir / "lexicon.tei.xml").read_text(encoding="utf-8")
    root = ET.fromstring(tei_xml)
    ns = {"tei": "http://www.tei-c.org/ns/1.0"}
    senses = root.findall(".//tei:sense", ns)
    assert len(senses) == 2
    attrs_notes = [s.findtext("tei:note[@type='model_attribution']", default="", namespaces=ns) for s in senses]
    assert any("model=Gemma-4-31B-it-MTP-GGUF; tier=dense_verified; human_verified=false" in n for n in attrs_notes)
    assert any("model=Gemma-4-26B-A4B-it-MTP-GGUF; tier=lightweight_moe_triage; human_verified=false" in n for n in attrs_notes)

    # 3. lexicon.ontolex.jsonld stamps prov:wasAttributedTo, rediscover:modelTier, and ISO lang 'la'
    ontolex = json.loads((out_dir / "lexicon.ontolex.jsonld").read_text(encoding="utf-8"))
    assert ontolex["lime:language"] == "la"
    by_id = {e["@id"]: e for e in ontolex["lime:entry"]}
    s101 = by_id["urn:rediscover:latin_medieval:cluster:101"]["ontolex:sense"]
    s102 = by_id["urn:rediscover:latin_medieval:cluster:102"]["ontolex:sense"]
    assert s101["prov:wasAttributedTo"] == "Gemma-4-31B-it-MTP-GGUF"
    assert s101["rediscover:modelTier"] == "dense_verified"
    assert s102["prov:wasAttributedTo"] == "Gemma-4-26B-A4B-it-MTP-GGUF"
    assert s102["rediscover:modelTier"] == "lightweight_moe_triage"

    # 4. corpus_lock.json records ai_model_attribution_breakdown
    lock = json.loads((out_dir / "corpus_lock.json").read_text(encoding="utf-8"))
    assert lock["schema_version"] == "1.1"
    breakdown = lock["ai_model_attribution_breakdown"]
    assert breakdown["by_model_tier"]["dense_verified"] == 1
    assert breakdown["by_model_tier"]["lightweight_moe_triage"] == 1


def test_reaudit_queue_tiering_and_shift_classification() -> None:
    # P0: doc_count >= 5 AND (mystery OR homograph OR conf != high)
    t0, reasons0 = reaudit_mod.classify_queue_tier(
        {"doc_count": 7, "is_mystery": True, "homograph_flag": False, "confidence": "high"}
    )
    assert t0 == "P0"
    assert "is_mystery" in reasons0

    # P1: doc_count >= 5, non-mystery, non-homograph, high confidence
    t1, _ = reaudit_mod.classify_queue_tier(
        {"doc_count": 6, "is_mystery": False, "homograph_flag": False, "confidence": "high"}
    )
    assert t1 == "P1"

    # P2: doc_count in (3, 4)
    t2, _ = reaudit_mod.classify_queue_tier(
        {"doc_count": 3, "is_mystery": True, "homograph_flag": False, "confidence": "low"}
    )
    assert t2 == "P2"

    # P3: doc_count <= 2
    t3, _ = reaudit_mod.classify_queue_tier(
        {"doc_count": 2, "is_mystery": True, "homograph_flag": False, "confidence": "low"}
    )
    assert t3 == "P3"

    # Shift classification checks
    cls_noise, _ = reaudit_mod.classify_dossier_shift(
        {"english_gloss": "herb", "category": "botanical", "is_mystery": True, "confidence": "medium"},
        {"english_gloss": "ocr split artifact", "category": "linguistic_or_ocr_noise", "is_mystery": False, "confidence": "high"},
    )
    assert cls_noise == "FLAGGED_AS_NOISE"

    cls_sub, _ = reaudit_mod.classify_dossier_shift(
        {"english_gloss": "unknown mineral resin", "category": "substance", "is_mystery": True, "confidence": "low"},
        {"english_gloss": "classical verb meaning to boil gently", "category": "lexical", "is_mystery": False, "confidence": "high"},
    )
    assert cls_sub == "SUBSTANTIVE_CORRECTION"

    cls_ok, _ = reaudit_mod.classify_dossier_shift(
        {"english_gloss": "compound electuary", "category": "medical", "is_mystery": False, "confidence": "high"},
        {"english_gloss": "compound electuary", "category": "medical", "is_mystery": False, "confidence": "high"},
    )
    assert cls_ok == "CONFIRMED"


def test_exporter_sanitizes_local_bbox_paths_and_uses_aligned_licenses(tmp_path: Path) -> None:
    from rediscover.core.exporter import _domain_data_license, _sanitize_bbox_json

    raw_win = json.dumps(
        {
            "image_path": r"C:\Users\SomeUser\Dev\Rediscover\data\scans\wellcome_ms_arabic_9\leaves\opening_0176_R.jpg",
            "bbox": [10, 20, 30, 40],
        }
    )
    clean_win = _sanitize_bbox_json(raw_win)
    parsed = json.loads(clean_win)
    assert "SomeUser" not in clean_win
    assert "C:" not in clean_win
    assert parsed["image_path"] == "wellcome_ms_arabic_9/leaves/opening_0176_R.jpg"
    assert parsed["bbox"] == [10, 20, 30, 40]

    assert _domain_data_license("greek_ancient")[0] == "CC-BY-SA-4.0"
    assert _domain_data_license("arabic_premodern")[0] == "CC-BY-NC-SA-4.0"
