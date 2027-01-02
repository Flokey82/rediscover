"""Unit tests for experimental Layer 2 semi-deterministic post-OCR correction (v0.4)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from rediscover.ocr.postcorr import (
    ConfusionModel,
    HistoricalLexicon,
    PostCorrConfig,
    PostCorrector,
    align_strings,
    align_token_sequences,
    canonical_profile,
    detect_page_profile,
    orthography_key,
)
from rediscover.ocr.postcorr_bridge import (
    build_search_alias_map,
    build_translator_glossary_hint,
    group_recurring_spans,
    load_human_reviews,
    record_human_review,
)
from rediscover.ocr.postcorr_tiebreaker import resolve_tier_b_spans
from rediscover.ocr.schema import OcrChar, OcrDocument, OcrLine, OcrPage


def _mini_german_engine() -> PostCorrector:
    uni = Counter(
        {
            "und": 900,
            "der": 850,
            "die": 800,
            "das": 750,
            "schreiben": 320,
            "befehl": 240,
            "herrn": 310,
            "bürgermeister": 150,
            "umb": 260,
            "sei": 210,
            "also": 290,
            "nicht": 500,
            "von": 600,
            "dem": 550,
            "zu": 650,
            "geben": 220,
            "rath": 190,
            "stadt": 280,
            "haben": 400,
            "andern": 420,
            "an": 700,
            "daran": 380,
            "obe": 80,
        }
    )
    bi = Counter(
        {
            ("der", "stadt"): 80,
            ("dem", "herrn"): 75,
            ("zu", "geben"): 60,
            ("den", "befehl"): 45,
            ("und", "nicht"): 90,
            ("zu", "schreiben"): 55,
            ("mit", "andern"): 40,
        }
    )
    lex = HistoricalLexicon("german", word_freq=uni, bigrams=bi)
    cm = ConfusionModel.with_priors("german", language="Early New High German", model_id="test_kanzlei")
    return PostCorrector(lex, cm)


def test_empirical_confusion_update_and_roundtrip(tmp_path: Path) -> None:
    cm = ConfusionModel.with_priors("german", language="ENHG", model_id="kanzlei_v1", prior_strength=0.5)
    before_cost = cm.sub_cost("ſ", "f")
    stats = cm.update_from_page_pairs(
        [
            ("fchreiben fchreiben fchreiben fchreiben", "ſchreiben ſchreiben ſchreiben ſchreiben"),
            ("inir inir inir", "mir mir mir"),
        ]
    )
    assert stats["aligned_words"] >= 4
    assert cm.sub_cost("ſ", "f") <= before_cost
    assert cm.merge_1to2.get("m", {}).get("in", 0.0) > 0.0

    fp = cm.save(tmp_path / "cm.json")
    loaded = ConfusionModel.load(fp)
    assert loaded.profile == "german"
    assert loaded.n_aligned_words == cm.n_aligned_words
    assert abs(loaded.sub_cost("ſ", "f") - cm.sub_cost("ſ", "f")) < 1e-6


def test_weighted_edit_supports_ligatures_and_char_conf_gating() -> None:
    cm = ConfusionModel.with_priors("german")
    cost_lig, ops_lig = cm.weighted_edit_cost("mir", "inir")
    assert cost_lig < 3.5
    assert any("in->m" in op for op in ops_lig)

    cost_low, _ = cm.weighted_edit_cost("schreiben", "fchreiben", char_confs=[0.35] + [0.95] * 8)
    cost_high, _ = cm.weighted_edit_cost("schreiben", "fchreiben", char_confs=[0.99] * 9)
    assert cost_low < cost_high


def test_joint_sub_vs_split_competition_and_ligature_recall() -> None:
    """`andem` must NOT falsely split to `an dem` when `andern` (`rn->m` ligature) competes!"""
    pc = _mini_german_engine()
    # Verify ligature variant expansion retrieves `andern` for `andem`
    cands = pc.lex.generate_candidates("andem", confusion=pc.cm)
    assert "andern" in cands

    res = pc.scan_text("mit andem und deran zu geben")
    sp_andem = [sp for sp in res.spans if sp.original == "andem"]
    assert sp_andem, "Expected candidate for `andem`"
    # `andern` competes head-to-head with `an dem` so `an dem` must NOT auto-apply
    assert not (sp_andem[0].tier == "auto_high" and sp_andem[0].best_text == "an dem")

    sp_deran = [sp for sp in res.spans if sp.original == "deran"]
    assert sp_deran
    assert sp_deran[0].best_text == "daran"
    assert sp_deran[0].action == "sub"

    # Rule 1: 3-letter token (`Irn`) must NOT shrink to 2-letter function word (`im`)
    res_short = pc.scan_text("mit Irn und nicht")
    assert not any(sp.original == "Irn" and sp.best_text.lower() == "im" for sp in res_short.spans)


def test_archaic_orthography_shield_protects_enhg_spellings() -> None:
    assert orthography_key("vmb", "german") == orthography_key("umb", "german")
    assert orthography_key("ſey", "german") == orthography_key("sei", "german")
    pc = _mini_german_engine()
    res = pc.scan_text("vmb die stadt ſey obe zu geben")
    assert res.diplomatic_text == "vmb die stadt ſey obe zu geben"
    edited_origs = {sp.original for sp in res.spans if sp.tier in {"auto_high", "proposed"}}
    assert "vmb" not in edited_origs
    assert "ſey" not in edited_origs
    assert "obe" not in edited_origs


def test_fixes_single_sub_fragment_merge_glued_split_and_gap() -> None:
    pc = _mini_german_engine()

    res_sub = pc.scan_text("der herrn zu fchreiben und nicht")
    sub_spans = [sp for sp in res_sub.spans if sp.original == "fchreiben"]
    assert sub_spans and sub_spans[0].best_text == "schreiben"
    assert sub_spans[0].tier in {"auto_high", "proposed"}
    assert sub_spans[0].human_verified is False

    res_merge = pc.scan_text("und al so haben die herrn")
    merge_spans = [sp for sp in res_merge.spans if sp.action == "merge"]
    assert merge_spans and merge_spans[0].best_text == "also"

    res_split = pc.scan_text("haben undnicht die stadt")
    split_spans = [sp for sp in res_split.spans if sp.action == "split"]
    assert split_spans and split_spans[0].best_text == "und nicht"

    res_gap = pc.scan_text("dem herrn be[?]ehl zu geben")
    gap_spans = [sp for sp in res_gap.spans if sp.action == "gap"]
    assert gap_spans and gap_spans[0].best_text == "befehl"


def test_greek_split_preserves_polytonic_diacritics() -> None:
    uni = Counter({"υπο": 500, "την": 800, "και": 1200, "οτι": 600})
    bi = Counter({("υπο", "την"): 120, ("και", "οτι"): 95})
    lex = HistoricalLexicon("greek", word_freq=uni, bigrams=bi)
    cm = ConfusionModel.with_priors("greek", language="Byzantine Greek")
    pc = PostCorrector(lex, cm)
    res = pc.scan_text("ὑπότην πόλιν")
    sp = [s for s in res.spans if s.original == "ὑπότην"]
    assert sp and sp[0].action == "split"
    # Preserves smooth breathing + acute accent on `ὑπό`!
    assert sp[0].best_text == "ὑπό την"


def test_doc_self_lexicon_rescues_recurring_proper_name() -> None:
    pc = _mini_german_engine()
    doc = (
        "von Weinheim nach der stadt\n"
        "zu Weinheim haben die herrn\n"
        "in Weinheim und nicht\n"
        "von Wemheim zu geben"
    )
    res = pc.scan_text(doc)
    wem = [sp for sp in res.spans if sp.original == "Wemheim"]
    assert wem and wem[0].best_text == "Weinheim"
    assert wem[0].candidates[0].in_doc_self is True


def test_scan_ocr_json_preserves_char_conf_and_bbox(tmp_path: Path) -> None:
    pc = _mini_german_engine()
    ocr_payload = {
        "doc_id": "test_doc",
        "title": "Test",
        "domain": "historical_technical",
        "pages": [
            {
                "page_num": 7,
                "image_path": "p7.jpg",
                "text": "zu fchreiben und nicht",
                "engine": "kraken_wsl",
                "confidence": 0.85,
                "lines": [
                    {
                        "text": "zu fchreiben und nicht",
                        "confidence": 0.85,
                        "bbox": [10, 20, 400, 60],
                        "chars": [
                            {"char": ch, "confidence": (0.32 if idx == 3 else 0.96), "bbox": [10 + idx * 10, 20, 20 + idx * 10, 55]}
                            for idx, ch in enumerate("zu fchreiben und nicht")
                            if not ch.isspace()
                        ],
                        "words": [],
                    }
                ],
            }
        ],
    }
    fp = tmp_path / "sample.ocr.json"
    fp.write_text(json.dumps(ocr_payload), encoding="utf-8")
    res = pc.scan_ocr_json(fp)
    hits = [sp for sp in res.spans if sp.original == "fchreiben"]
    assert hits and hits[0].best_text == "schreiben"
    assert hits[0].page_num == 7
    assert hits[0].bbox is not None and len(hits[0].bbox) == 4
    assert hits[0].mean_char_conf is not None and hits[0].mean_char_conf < 0.95
    assert res.stats["lines_with_char_conf"] == 1


def test_standoff_jsonl_tei_and_confusion_radar() -> None:
    pc = _mini_german_engine()
    res = pc.scan_text("zu fchreiben und be[?]ehl")
    jsonl = res.to_jsonl()
    assert '"human_verified": false' in jsonl
    tei = res.to_tei_choice_lines(include_proposed=True)
    assert "<choice><sic>" in tei and "<corr cert=" in tei
    radar = res.confusion_radar()
    assert any(r["count"] >= 1 for r in radar)


def test_semitic_and_all_12_profiles() -> None:
    for sc, expected in [
        ("german", "german"),
        ("greek", "greek"),
        ("latin", "latin"),
        ("arabic", "arabic"),
        ("hebrew", "hebrew"),
        ("syriac", "syriac"),
        ("sanskrit", "sanskrit"),
        ("coptic", "coptic"),
        ("cyrillic", "cyrillic"),
        ("armenian", "armenian"),
        ("ethiopic", "ethiopic"),
        ("french", "french"),
        ("italian", "italian"),
        ("english", "english"),
        ("dutch", "dutch"),
    ]:
        assert canonical_profile(sc) == expected
        cm = ConfusionModel.with_priors(sc)
        assert cm.profile == expected

    uni = Counter({"البابونج": 120, "والشراب": 150, "في": 900, "الماء": 450, "الطبيب": 220})
    bi = Counter({("في", "الماء"): 90, ("البابونج", "في"): 30})
    lex = HistoricalLexicon("arabic", word_freq=uni, bigrams=bi)
    cm = ConfusionModel.with_priors("arabic", language="Classical Arabic", model_id="ar_test")
    # With default ortho_shield=True, Arabic dot-shift taṣḥīf (`البابويج` -> `البابونج`) MUST be detected!
    pc = PostCorrector(lex, cm, PostCorrConfig())
    res = pc.scan_text("البابويج في الماء")
    hits = [sp for sp in res.spans if sp.original == "البابويج"]
    assert hits and hits[0].best_text == "البابونج"

    spans = align_token_sequences(["البابونج", "في"], ["ال", "بابويج", "في"])
    assert any(len(g) == 1 and len(p) == 2 for g, p in spans)
    al = align_strings("schreiben", "fchreiben")
    assert al[0] == ("s", "f")


def test_per_page_language_router_and_codeswitch() -> None:
    p_de, _, _ = detect_page_profile("Und die Herren der Stadt haben auch nicht von dem Rath geschrieben")
    assert p_de == "german"
    p_fr, _, _ = detect_page_profile("Les lettres que nous avons pour dans cette ville sont bien avec ont")
    assert p_fr == "french"
    p_it, _, _ = detect_page_profile("Che per ordine della citta sono stati molti giorni a Roma con il Papa")
    assert p_it == "italian"
    p_ar, _, _ = detect_page_profile("قال الطبيب في هذا الباب من الادوية المارستانية")
    assert p_ar == "arabic"
    assert canonical_profile("hebrew", "Judaeo-Arabic") == "hebrew"

    # Secondary French lexicon shields French `ont` on a German/French code-switched page!
    pc_de = _mini_german_engine()
    lex_fr = HistoricalLexicon("french", word_freq=Counter({"ont": 200, "les": 500, "pour": 400}))
    pc_bi = PostCorrector(pc_de.lex, pc_de.cm, secondary_lexicon=lex_fr)
    res = pc_bi.scan_text("die herrn ont zu geben")
    assert not any(sp.original == "ont" for sp in res.spans)


def test_german_compound_word_shield() -> None:
    pc = _mini_german_engine()
    # `stadtschreiben` = `stadt` (freq 280) + `schreiben` (freq 320) -> valid German compound!
    assert pc.lex.is_valid_compound_or_morph("stadtschreiben") is True
    res = pc.scan_text("der herrn stadtschreiben zu geben")
    assert not any(sp.original == "stadtschreiben" for sp in res.spans)


def test_ctc_topk_alts_visual_bonus_and_schema_roundtrip(tmp_path: Path) -> None:
    cm = ConfusionModel.with_priors("arabic")
    c_no_alt, _ = cm.weighted_edit_cost("البابونج", "البابويج")
    # Simulate Kraken CTC top-k logits seeing `ن` with prob 0.39 at index 6!
    alts: list[list[tuple[str, float]] | None] = [None] * 8
    alts[6] = [("ن", 0.39)]
    c_with_alt, ops_alt = cm.weighted_edit_cost("البابونج", "البابويج", char_alts=alts)
    assert c_with_alt < c_no_alt * 0.75
    assert any("*" in op for op in ops_alt)

    # Verify OcrDocument backward-compatible roundtrip with `OcrChar.alts`
    doc = OcrDocument(
        doc_id="alt_test",
        title="Alt Test",
        pages=[
            OcrPage(
                page_num=1,
                image_path="p1.jpg",
                text="البابويج",
                engine="kraken_wsl",
                lines=[
                    OcrLine(
                        text="البابويج",
                        chars=[OcrChar(char="ي", confidence=0.51, bbox=[1, 2, 3, 4], alts=[("ن", 0.39)])],
                    )
                ],
            )
        ],
    )
    fp = doc.save(tmp_path / "alt.ocr.json")
    loaded = OcrDocument.load(fp)
    assert loaded.pages[0].lines[0].chars[0].alts == [("ن", 0.39)]


def test_latin_abbreviation_detection_and_tei_abbr() -> None:
    uni = Counter({"quidem": 400, "eorum": 350, "sanguine": 220, "autem": 500, "est": 900, "in": 900})
    lex = HistoricalLexicon("latin", word_freq=uni)
    cm = ConfusionModel.with_priors("latin", language="Medieval Latin")
    pc = PostCorrector(lex, cm)
    res = pc.scan_text("in quide eoru fanguine est")
    sp_q = [s for s in res.spans if s.original == "quide"]
    sp_e = [s for s in res.spans if s.original == "eoru"]
    sp_f = [s for s in res.spans if s.original == "fanguine"]
    assert sp_q and sp_q[0].action == "abbrev" and sp_q[0].best_text == "quidem"
    assert sp_e and sp_e[0].action == "abbrev" and sp_e[0].best_text == "eorum"
    assert sp_f and sp_f[0].action == "sub" and sp_f[0].best_text == "sanguine"
    tei = res.to_tei_choice_lines(include_proposed=True)
    assert "<abbr>quide</abbr><expan" in tei


def test_line_viterbi_refines_adjacent_bigram_errors() -> None:
    uni = Counter({"zu": 600, "geben": 300, "schreiben": 300, "dem": 500, "herrn": 400, "stadt": 300})
    bi = Counter({("dem", "herrn"): 250, ("zu", "schreiben"): 180})
    lex = HistoricalLexicon("german", word_freq=uni, bigrams=bi)
    cm = ConfusionModel.with_priors("german")
    pc_vit = PostCorrector(lex, cm, PostCorrConfig(enable_viterbi_line=True))
    pc_no = PostCorrector(lex, cm, PostCorrConfig(enable_viterbi_line=False))
    res_vit = pc_vit.scan_text("dcm hcrrn zu geben")
    res_no = pc_no.scan_text("dcm hcrrn zu geben")
    v_h = [s for s in res_vit.spans if s.original == "hcrrn"]
    n_h = [s for s in res_no.spans if s.original == "hcrrn"]
    assert v_h and n_h
    assert v_h[0].probability >= n_h[0].probability
    assert "viterbi_bi" in v_h[0].reason


def test_closed_set_tiebreaker_bridge_and_human_feedback_vault(tmp_path: Path) -> None:
    pc = _mini_german_engine()
    res = pc.scan_text("der herrn zu fchreiben und be[?]ehl")

    # Force a proposed span to test closed-set tie-breaker promotion
    for sp in res.spans:
        sp.tier = "proposed"

    class _MockRouter:
        def chat_messages(self, **kwargs):  # type: ignore[no-untyped-def]
            return '{"choice": "cand_1", "confidence": 0.94, "reason": "clear long-s confusion"}', "Gemma-4-26B-A4B-it-MTP-GGUF"

    tb = resolve_tier_b_spans(res, router=_MockRouter(), use_vision_crops=False, max_spans=5)  # type: ignore[arg-type]
    assert tb["promoted_ai_verified"] >= 1
    assert any(sp.tier == "auto_high_ai_verified" and sp.human_verified is False for sp in res.spans)

    hints = build_translator_glossary_hint(res)
    assert "fchreiben" in hints and "schreiben" in hints
    aliases = build_search_alias_map(res)
    assert "schreiben" in aliases
    groups = group_recurring_spans(res.spans)
    assert groups and groups[0]["count"] >= 1

    rev = record_human_review(
        pilot_id="unit_pilot",
        original="fchreiben",
        proposed="schreiben",
        verdict="accept",
        profile="german",
        count=3,
        data_root=tmp_path,
    )
    assert rev["ok"] is True and rev["confusion_updated"] is True
    assert Path(rev["confusion_path"]).exists()
    loaded_revs = load_human_reviews(data_root=tmp_path, pilot_id="unit_pilot")
    assert len(loaded_revs) == 1 and loaded_revs[0]["human_verified"] is True


def test_ocr_studio_postcorr_fastapi_endpoints(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from rediscover.ocr_studio.router import create_ocr_studio_app

    # Create a tiny isolated data_root with one .ocr.json
    ocr_dir = tmp_path / "ocr"
    ocr_dir.mkdir(parents=True)
    ocr_fp = ocr_dir / "tiny.ocr.json"
    ocr_fp.write_text(
        json.dumps(
            {
                "doc_id": "tiny",
                "title": "Tiny",
                "domain": "latin_medieval",
                "pages": [
                    {
                        "page_num": 1,
                        "image_path": "",
                        "text": "in quide danguine",
                        "engine": "kraken_wsl",
                        "lines": [{"text": "in quide danguine", "confidence": 0.9, "chars": [], "words": []}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    app = create_ocr_studio_app(data_root=tmp_path)
    client = TestClient(app)

    r_list = client.get("/api/studio/postcorr/pilots")
    assert r_list.status_code == 200
    assert "pilots" in r_list.json()

    r_scan = client.post(
        "/api/studio/postcorr/scan",
        json={"input_path": str(ocr_fp), "pilot_id": "tiny_lat", "script": "latin"},
    )
    assert r_scan.status_code == 200 and r_scan.json()["ok"] is True

    r_det = client.get("/api/studio/postcorr/pilot/tiny_lat")
    assert r_det.status_code == 200
    assert r_det.json()["pilot_id"] == "tiny_lat"

    r_rev = client.post(
        "/api/studio/postcorr/review",
        json={
            "pilot_id": "tiny_lat",
            "original": "danguine",
            "proposed": "sanguine",
            "verdict": "accept",
            "profile": "latin",
        },
    )
    assert r_rev.status_code == 200 and r_rev.json()["confusion_updated"] is True

    r_tei = client.get("/api/studio/postcorr/export/tiny_lat/tei")
    assert r_tei.status_code == 200 and "<text>" in r_tei.text


def test_canonical_postcorr_l2_v1_bundle_and_zero_path_leak(tmp_path: Path) -> None:
    from rediscover.ocr.postcorr_bridge import (
        CANONICAL_BUNDLE_FILES,
        POSTCORR_L2_SCHEMA_VERSION,
        write_postcorr_bundle,
    )

    pages_fp = tmp_path / "pages_ocr.jsonl"
    pages_fp.write_text(
        json.dumps(
            {
                "record_id": "rec_test_01",
                "page_1based": 7,
                "canvas_id": "https://example.org/canvas/7",
                "viewer_url": "https://example.org/view/7",
                "local_path": "C:/Users/SecretUser/scans/p0007.jpg",
                "text": "der herrn zu fchreiben",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    pc = _mini_german_engine()
    res = pc.scan_pages_jsonl(pages_fp)
    out_dir = tmp_path / "bundle"
    summary = write_postcorr_bundle(
        res,
        out_dir,
        record_id="rec_test_01",
        title="Test Codex",
        input_path=pages_fp,
        vocab_size=123,
        elapsed_sec=0.12,
        public_safe=True,
    )
    assert summary["schema_version"] == POSTCORR_L2_SCHEMA_VERSION
    assert summary["public_safe"] is True
    assert len(summary["layer1_source_sha256"]) == 64

    for fname in CANONICAL_BUNDLE_FILES:
        assert (out_dir / fname).exists(), f"Missing canonical bundle file: {fname}"

    # Verify zero leaked local Windows paths across all JSON/JSONL outputs
    for fname in ("manifest.json", "postcorr_spans.jsonl", "layer2_pages_patched.jsonl", "confusion_radar.json"):
        txt = (out_dir / fname).read_text(encoding="utf-8")
        assert "SecretUser" not in txt and "C:/Users" not in txt

    # Verify per-page aligned diplomatic <-> patched JSONL & page_1based preservation
    p_rows = [json.loads(ln) for ln in (out_dir / "layer2_pages_patched.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(p_rows) == 1
    assert p_rows[0]["page_1based"] == 7
    assert p_rows[0]["viewer_url"] == "https://example.org/view/7"
    assert p_rows[0]["text_diplomatic"] == "der herrn zu fchreiben"
    assert p_rows[0]["human_verified"] is False

    sp_rows = [json.loads(ln) for ln in (out_dir / "postcorr_spans.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert sp_rows and sp_rows[0]["page_num"] == 7 and sp_rows[0]["page_image_path"] == ""


def test_canonical_corpus_postcorr_rollup_and_hf_configs(tmp_path: Path) -> None:
    import pyarrow.parquet as pq
    from rediscover.ocr.postcorr_bridge import (
        POSTCORR_L2_SCHEMA_VERSION,
        write_corpus_postcorr_rollup,
        write_postcorr_bundle,
    )

    rollup_root = tmp_path / "layer2_postcorr"
    pc = _mini_german_engine()
    for rid, pnum in (("vol_01", 1), ("vol_02", 2)):
        pages_fp = tmp_path / f"{rid}_pages_ocr.jsonl"
        pages_fp.write_text(
            json.dumps(
                {
                    "record_id": rid,
                    "page_1based": pnum,
                    "canvas_id": f"https://example.org/{rid}/canvas/{pnum}",
                    "viewer_url": f"https://example.org/{rid}/view/{pnum}",
                    "local_path": f"C:/Users/PrivateName/scans/{rid}.jpg",
                    "text": "der herrn zu fchreiben",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        res = pc.scan_pages_jsonl(pages_fp)
        write_postcorr_bundle(
            res,
            rollup_root / "volumes" / rid,
            record_id=rid,
            title=f"Volume {rid}",
            input_path=pages_fp,
            public_safe=True,
        )

    cm = write_corpus_postcorr_rollup(rollup_root, slug="demo_corpus", public_safe=True)
    assert cm["schema_version"] == POSTCORR_L2_SCHEMA_VERSION
    assert cm["public_safe"] is True
    assert cm["volumes_count"] == 2
    assert cm["pages_patched_rows"] == 2
    assert "layer2_postcorr_pages" in cm["hf_configs"]
    assert "layer2_postcorr_spans" in cm["hf_configs"]

    pages_tbl = pq.read_table(rollup_root / "data/demo_corpus_pages_patched.parquet")
    spans_tbl = pq.read_table(rollup_root / "data/demo_corpus_postcorr_spans.parquet")
    assert pages_tbl.num_rows == 2
    assert spans_tbl.num_rows >= 2
    assert {"record_id", "page_1based", "text_diplomatic", "text_patched", "human_verified"}.issubset(set(pages_tbl.column_names))
    assert {"record_id", "page_num", "original", "best_text", "action", "tier", "human_verified"}.issubset(set(spans_tbl.column_names))
    assert (rollup_root / "CORPUS_CONFUSION_RADAR.json").exists()
    assert (rollup_root / "manifest.json").exists()
