"""Unit tests for the Low-Confidence Line-Crop Queue & Sequential Multi-Model Arena."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np

from rediscover.ocr.line_arena import (
    HF_HTR_CATALOG,
    _clean_line_output,
    _crop_line_strip,
    align_best_gt_line,
    arena_dir,
    clear_arena_queue,
    compute_line_consensus,
    format_uncertain_hint,
    load_arena_queue,
    run_arena_sequential_batch,
    save_arena_queue,
    summarize_arena_queue,
)


def test_format_uncertain_hint_brackets() -> None:
    text = "שלום עולם"
    uncs = [
        {"pos": 1, "best": "ל", "alts": [{"char": "ד", "prob": 0.35}, {"char": "ר", "prob": 0.2}]},
        {"pos": 6, "best": "ו", "alts": [{"char": "י", "prob": 0.4}]},
    ]
    out = format_uncertain_hint(text, uncs)
    assert out == "ש[ל/ד/ר]ום ע[ו/י]לם"


def test_align_best_gt_line_matches_and_abstains() -> None:
    gt = "בשם רחמן רחום\nוצל כתאבך אלכרים\nואלסלאם עליך ורחמת אללה"
    matched, score = align_best_gt_line("וצל כתאבך אלכרם", gt, script="hebrew")
    assert matched == "וצל כתאבך אלכרים"
    assert score > 0.55

    # Completely unrelated gibberish should abstain cleanly
    none_gt, low_score = align_best_gt_line("טטטטט צצצצצ", gt, script="hebrew", min_score=0.25)
    assert none_gt == ""
    assert low_score < 0.25


def test_crop_line_strip_pads_and_upscales() -> None:
    img = np.full((200, 400, 3), 240, dtype=np.uint8)
    # Tiny 20px tall line should get padded and gently upscaled to >= 72px height
    crop = _crop_line_strip(img, [50, 80, 300, 100], pad_x=16, pad_y=10, min_height=72)
    assert crop is not None
    assert crop.shape[0] >= 72
    assert crop.shape[1] > 250


def test_clean_line_output_sanitizes_chatter_and_think() -> None:
    raw = "<think>let me inspect the letters</think>\nTranscription:\nبسم الله الرحمن الرحيم\nNote: faded ink"
    assert _clean_line_output(raw, script="arabic") == "بسم الله الرحمن الرحيم"

    raw_json = '```json\n{"transcription": "in nomine domini"}\n```'
    assert _clean_line_output(raw_json, script="latin") == "in nomine domini"

    raw_rep = "אלסלאם עליך אלסלאם עליך אלסלאם עליך אלסלאם עליך"
    cleaned = _clean_line_output(raw_rep, script="hebrew")
    assert len(cleaned) < len(raw_rep)


def test_sequential_batch_groups_and_unloads_models_cleanly(tmp_path: Path) -> None:
    # Seed a 2-line queue with real tiny crop PNGs
    ad = arena_dir(tmp_path)
    crop1 = ad / "crops" / "l1.png"
    crop2 = ad / "crops" / "l2.png"
    dummy = np.full((64, 240, 3), 235, dtype=np.uint8)
    cv2.imwrite(str(crop1), dummy)
    cv2.imwrite(str(crop2), dummy)

    q = {
        "version": 1,
        "lines": [
            {
                "line_id": "l1",
                "source_id": "doc1",
                "shelfmark": "T-S Test 1",
                "crop_rel": "crops/l1.png",
                "script": "hebrew",
                "rtl": True,
                "kraken_conf": 0.45,
                "kraken_beam": "וצל כתאבך אלכרם",
                "kraken_hint": "וצל כתאבך אלכר[ם/ים]",
                "gt_line": "וצל כתאבך אלכרים",
                "results": {
                    "kraken_beam": {
                        "slot": "kraken_beam",
                        "label": "Kraken CTC Beam",
                        "backend": "kraken",
                        "model": "hebrew_genizah_ft",
                        "mode": "beam",
                        "text": "וצל כתאבך אלכרם",
                        "sec": 0.2,
                        "metrics": {"tri_f1": 0.72, "cer": 0.12, "skel_cer": 0.12, "lex3": 2, "gt_word_hits": 2},
                    }
                },
            },
            {
                "line_id": "l2",
                "source_id": "doc1",
                "shelfmark": "T-S Test 1",
                "crop_rel": "crops/l2.png",
                "script": "hebrew",
                "rtl": True,
                "kraken_conf": 0.51,
                "kraken_beam": "אלסלאם עליך",
                "kraken_hint": "אלסלאם עליך",
                "gt_line": "אלסלאם עליך",
                "results": {
                    "kraken_beam": {
                        "slot": "kraken_beam",
                        "label": "Kraken CTC Beam",
                        "backend": "kraken",
                        "model": "hebrew_genizah_ft",
                        "mode": "beam",
                        "text": "אלסלאם עליך",
                        "sec": 0.2,
                        "metrics": {"tri_f1": 1.0, "cer": 0.0, "skel_cer": 0.0, "lex3": 2, "gt_word_hits": 2},
                    }
                },
            },
        ],
        "runs": [],
    }
    save_arena_queue(q, tmp_path)

    events: list[str] = []

    def fake_load(model_name: str, lemonade_url: str | None = None, **kw: Any) -> dict[str, Any]:
        events.append(f"LOAD:{model_name}")
        return {"ok": True}

    def fake_unload(model_name: str, lemonade_url: str | None = None, **kw: Any) -> dict[str, Any]:
        events.append(f"UNLOAD:{model_name}")
        return {"ok": True}

    def fake_infer(item: dict[str, Any], crop_p: Path, *, model_id: str, mode: str, lemonade_url: str, **kw: Any):
        events.append(f"RUN:{model_id}:{mode}:{item['line_id']}")
        if mode == "ctc_guided":
            return item["gt_line"], 0.4, ""
        return item["kraken_beam"], 0.5, ""

    specs = [
        {"slot": "m1_blind", "backend": "lemonade", "model": "Model-A", "mode": "blind", "label": "Model-A (Blind)"},
        {"slot": "m2_blind", "backend": "lemonade", "model": "Model-B", "mode": "blind", "label": "Model-B (Blind)"},
        {"slot": "m1_guided", "backend": "lemonade", "model": "Model-A", "mode": "ctc_guided", "label": "Model-A (Guided)"},
    ]

    with (
        patch("rediscover.ocr.line_arena._resolve_reachable_lemonade", return_value="http://127.0.0.1:8000/api/v1"),
        patch("rediscover.ocr.line_arena.lemonade_load_model", side_effect=fake_load),
        patch("rediscover.ocr.line_arena.lemonade_unload_model", side_effect=fake_unload),
        patch("rediscover.ocr.line_arena._run_lemonade_single_line", side_effect=fake_infer),
    ):
        res = run_arena_sequential_batch(
            specs,
            unload_between_models=True,
            keep_last_loaded=True,
            data_root=tmp_path,
        )

    assert res["ok"] is True
    assert res["processed_calls"] == 6
    # Verify Model-A was loaded ONCE for both blind & guided, unloaded cleanly, then Model-B loaded & kept loaded!
    assert events == [
        "LOAD:Model-A",
        "RUN:Model-A:blind:l1",
        "RUN:Model-A:blind:l2",
        "RUN:Model-A:ctc_guided:l1",
        "RUN:Model-A:ctc_guided:l2",
        "UNLOAD:Model-A",
        "LOAD:Model-B",
        "RUN:Model-B:blind:l1",
        "RUN:Model-B:blind:l2",
    ]

    # Leaderboard should rank Model-A (Guided) #1 with 1.000 tri_f1 and 1 win vs beam!
    lb = res["summary"]["leaderboard"]
    assert lb[0]["slot"] == "m1_guided"
    assert lb[0]["mean_tri_f1"] == 1.0
    assert lb[0]["wins_vs_beam"] == 1

    # Consensus check
    reloaded = load_arena_queue(tmp_path)
    cons = compute_line_consensus(reloaded["lines"][0])
    assert cons["voter_count"] == 4
    assert "כתאבך" in cons["shared_tokens"]

    # Selective clear cleans up PNG crop
    clr = clear_arena_queue(line_ids=["l1"], data_root=tmp_path)
    assert clr["removed"] == 1
    assert clr["remaining"] == 1
    assert not crop1.exists()
    assert crop2.exists()


def test_hf_catalog_has_valid_gguf_and_mmproj_entries() -> None:
    assert len(HF_HTR_CATALOG) >= 5
    for cid, spec in HF_HTR_CATALOG.items():
        assert spec["model_name"] == cid
        assert ".gguf" in spec["checkpoint"].lower()
        assert ".gguf" in spec["mmproj"].lower()
        assert spec["vision"] is True
