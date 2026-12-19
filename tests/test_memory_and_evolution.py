"""Tests for Research Memory Timeline, Evidence-Aware Staleness, Meaningful Evolution Gate & Workbench."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rediscover.core.evolution import evaluate_dossier_evolution
from rediscover.core.llm.dossier import analyze_cluster
from rediscover.core.memory import (
    build_daily_five,
    compare_two_clusters,
    compute_batch_staleness,
    compute_cluster_staleness,
    compute_session_digest,
    render_markdown_card,
)
from rediscover.core.models import ClusterRecord, DocumentRecord, OccurrenceRecord, PassageRecord
from rediscover.core.store import RediscoverStore


def _seed_store(db_path: Path) -> tuple[RediscoverStore, int, int]:
    store = RediscoverStore(db_path)
    p1 = store.upsert_document(
        DocumentRecord(
            doc_id="0313Razi.Hawi",
            uri="0313Razi.Hawi",
            title="Kitab al-Hawi",
            author="al-Razi",
            date_ah=313,
            region="Iraq",
            genre="medicine",
            domain="arabic_premodern",
            source_type="openiti",
            token_count=100,
        ),
        [PassageRecord(seq_idx=0, heading="p1", page_ref="1", raw_text="ويؤخذ أفسنتين مع شونيز في شراب")],
    )
    p2 = store.upsert_document(
        DocumentRecord(
            doc_id="PGP_1001",
            uri="PGP_1001",
            title="Genizah Prescription",
            author="Cairo Druggist",
            date_ah=480,
            region="Egypt",
            genre="prescription",
            domain="arabic_premodern",
            source_type="genizah_pgp",
            token_count=40,
        ),
        [PassageRecord(seq_idx=0, heading="p1", page_ref="1", raw_text="وصفة فيها أفسنتين و شونيز")],
    )
    pmap = {("0313Razi.Hawi", 0): p1[0], ("PGP_1001", 0): p2[0]}
    store.insert_clusters_and_occurrences(
        [
            ClusterRecord(
                domain="arabic_premodern",
                variant_key="افسنتين",
                canonical_form="أفسنتين",
                variant_forms={"أفسنتين": 2},
                doc_count=2,
                total_occurrences=2,
                idf_score=2.5,
                attestation_kind="independent",
            ),
            ClusterRecord(
                domain="arabic_premodern",
                variant_key="شونيز",
                canonical_form="شونيز",
                variant_forms={"شونيز": 2},
                doc_count=2,
                total_occurrences=2,
                idf_score=2.4,
                attestation_kind="independent",
            ),
        ],
        {
            "افسنتين": [
                OccurrenceRecord("0313Razi.Hawi", 0, "أفسنتين", "افسنتين", "افسنتين", 6, 13, "ويؤخذ", "مع شونيز"),
                OccurrenceRecord("PGP_1001", 0, "أفسنتين", "افسنتين", "افسنتين", 10, 17, "وصفة فيها", "و شونيز"),
            ],
            "شونيز": [
                OccurrenceRecord("0313Razi.Hawi", 0, "شونيز", "شونيز", "شونيز", 17, 22, "أفسنتين مع", "في شراب"),
                OccurrenceRecord("PGP_1001", 0, "شونيز", "شونيز", "شونيز", 20, 25, "أفسنتين و", ""),
            ],
        },
        pmap,
    )
    c1 = int(store.conn.execute("SELECT cluster_id FROM clusters WHERE variant_key='افسنتين'").fetchone()[0])
    c2 = int(store.conn.execute("SELECT cluster_id FROM clusters WHERE variant_key='شونيز'").fetchone()[0])
    return store, c1, c2


class _MockRouter:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)

    def chat_json(self, **kwargs: Any) -> tuple[dict[str, Any], str]:
        return self.responses.pop(0), "mock-lemonade-27b"


def test_evolution_gate_discards_rephrasing_and_keeps_factual_shifts() -> None:
    old = {
        "english_gloss": "Wormwood bitter herb",
        "category": "plant",
        "is_mystery": False,
        "confidence": "high",
        "summary": "A bitter aromatic wormwood herb used for stomach ailments and fevers.",
        "etymology_and_variants": "From Greek apsinthion.",
    }
    rephrased = {
        "english_gloss": "Bitter wormwood herb",
        "category": "plant",
        "is_mystery": False,
        "confidence": "high",
        "summary": "A bitter aromatic wormwood herb used in remedies for stomach ailments and fevers.",
        "etymology_and_variants": "Derived from Greek apsinthion.",
    }
    ev_same = evaluate_dossier_evolution(old, rephrased, router=None, use_llm=False)
    assert ev_same["substantive_change"] is False
    assert ev_same["change_kind"] == "rephrasing_only"

    nuance = {
        "english_gloss": "Wormwood (Artemisia absinthium)",
        "category": "plant",
        "is_mystery": False,
        "confidence": "high",
        "summary": "A bitter aromatic herb identified as Artemisia absinthium, attested via Syriac mediation for stomach fevers.",
        "etymology_and_variants": "Borrowed from Greek apsinthion through Syriac afsantin.",
    }
    ev_nuance = evaluate_dossier_evolution(old, nuance, router=None, use_llm=False)
    assert ev_nuance["substantive_change"] is True
    assert ev_nuance["change_kind"] in {"nuance_added", "major_shift"}

    mystery_old = {
        "english_gloss": "Unidentified dark resin",
        "category": "other",
        "is_mystery": True,
        "confidence": "low",
        "summary": "Unknown substance mentioned in recipes.",
        "etymology_and_variants": "Unclear origin.",
    }
    ev_shift = evaluate_dossier_evolution(mystery_old, nuance, router=None, use_llm=False)
    assert ev_shift["substantive_change"] is True
    assert ev_shift["change_kind"] == "major_shift"


def test_analyze_reanalyze_evolution_staleness_and_vault_survival(tmp_path: Path) -> None:
    db_path = tmp_path / "rediscover.db"
    store, c1, c2 = _seed_store(db_path)

    mock = _MockRouter(
        [
            # 1st analysis: initial mystery guess
            {
                "english_gloss": "Unidentified bitter herb",
                "transliteration": "afsantin",
                "category": "plant",
                "summary": "A bitter herb used in compound drinks.",
                "etymology_and_variants": "Origin uncertain.",
                "confidence": "low",
                "is_mystery": True,
                "passage_translations": [],
            },
            # 2nd analysis: mere stylistic rephrasing -> should NOT archive old!
            {
                "english_gloss": "Bitter unidentified herb",
                "transliteration": "afsantin",
                "category": "plant",
                "summary": "A bitter herb used in compound drinks and potions.",
                "etymology_and_variants": "Origin remains uncertain.",
                "confidence": "low",
                "is_mystery": True,
                "passage_translations": [],
            },
            # 3rd analysis (after new explicit synonym arrives): resolved! -> SHOULD archive v1!
            {
                "english_gloss": "Wormwood (Artemisia absinthium)",
                "transliteration": "Afsantīn",
                "category": "plant",
                "summary": "Medicinal wormwood Artemisia absinthium, transmitted from Greek via Syriac into Arabic pharmacology.",
                "etymology_and_variants": "From Greek apsinthion via Syriac.",
                "confidence": "high",
                "is_mystery": False,
                "passage_translations": [],
            },
        ]
    )

    # 1. Initial analysis
    r1 = analyze_cluster(store, mock, c1, judge_evolution=False)
    assert r1["evolution"]["change_kind"] == "initial"
    assert len(store.list_dossier_revisions(domain="arabic_premodern", variant_key="افسنتين")) == 0
    # Immediately after analysis, cluster is NOT stale
    st0 = compute_cluster_staleness(store, c1)
    assert st0["is_stale"] is False

    # 2. Re-analyze with mere rephrasing -> old phrasing discarded!
    r2 = analyze_cluster(store, mock, c1, judge_evolution=False)
    assert r2["evolution"]["substantive_change"] is False
    assert r2["evolution"]["archived_old"] is False
    assert len(store.list_dossier_revisions(domain="arabic_premodern", variant_key="افسنتين")) == 0

    # 3. Add a new explicit multilingual synonym -> cluster becomes STALE!
    with store.conn:
        store.conn.execute(
            "INSERT INTO explicit_synonyms (domain, cluster_id, anchor_form, language, foreign_form, doc_id, context) "
            "VALUES ('arabic_premodern', ?, 'أفسنتين', 'Greek', 'ἀψίνθιον', '0313Razi.Hawi', 'ويسمى باليونانية أفسنتين')",
            (c1,),
        )
    st1 = compute_cluster_staleness(store, c1)
    assert st1["is_stale"] is True
    assert any("explicit synonym" in r for r in st1["reasons"])
    batch_st = compute_batch_staleness(store, domain="arabic_premodern")
    assert batch_st["stale_count"] == 1

    # 4. Re-analyze with new evidence -> factual evolution -> old version preserved!
    r3 = analyze_cluster(store, mock, c1, judge_evolution=False)
    assert r3["evolution"]["substantive_change"] is True
    assert r3["evolution"]["archived_old"] is True
    revs = store.list_dossier_revisions(domain="arabic_premodern", variant_key="افسنتين")
    assert len(revs) == 1
    assert revs[0]["version_num"] == 1
    assert revs[0]["is_mystery"] is True
    assert "Unidentified" in revs[0]["english_gloss"] or "unidentified" in revs[0]["english_gloss"].lower()

    # 5. Save personal note, log view, check workbench helpers (Daily 5, Compare, Digest, Markdown)
    store.save_cluster_note("arabic_premodern", "افسنتين", "Check Dioscorides III.23 parallel", "أفسنتين", "Afsantīn")
    store.log_activity("arabic_premodern", "شونيز", "viewed", "شونيز", "Shūnīz")
    assert len(store.list_activity(domain="arabic_premodern")) >= 3

    cmp_res = compare_two_clusters(store, c1, c2)
    assert cmp_res["shared_doc_count"] == 2
    d5 = build_daily_five(store, domain="arabic_premodern")
    assert len(d5) >= 1
    dig = compute_session_digest(store)
    assert dig["is_first_visit"] is True
    store.save_session_snapshot(dig["current"])
    dig2 = compute_session_digest(store)
    assert dig2["is_first_visit"] is False
    md = render_markdown_card(store, c1)
    assert "Artemisia absinthium" in md
    assert "Dioscorides III.23" in md
    assert "Interpretation Evolution" in md

    # 6. Nuclear test: DELETE rediscover.db completely and rebuild -> notes, revisions, activity & dossier survive!
    store.close()
    db_path.unlink()
    store2, c1_new, _ = _seed_store(db_path)
    store2.restore_curation()
    assert store2.get_cluster_note("arabic_premodern", "افسنتين")["note"] == "Check Dioscorides III.23 parallel"
    assert len(store2.list_dossier_revisions(domain="arabic_premodern", variant_key="افسنتين")) == 1
    assert len(store2.list_activity(domain="arabic_premodern")) >= 3
    assert store2.get_dossier(c1_new)["english_gloss"] == "Wormwood (Artemisia absinthium)"
    store2.close()


def test_manuscript_workbench_hotspots_and_plan_strategies(tmp_path: Path) -> None:
    from rediscover.core.manuscripts import (
        find_cooccurring_unknown_hotspots,
        get_manuscript_workbench,
        list_manuscript_progress,
    )
    from rediscover.core.researcher import propose_research_plan

    store, c1, c2 = _seed_store(tmp_path / "ms.db")
    # Both c1 & c2 sit in the SAME passage in both manuscripts -> hotspot passage!
    with store.conn:
        store.conn.execute("UPDATE clusters SET dict_status = 'unattested' WHERE cluster_id IN (?, ?)", (c1, c2))

    prog = list_manuscript_progress(store, domain="arabic_premodern", scope="not_in_dicts", sort="closest")
    assert prog["total_manuscripts"] == 2
    assert prog["items"][0]["open_terms"] == 2
    assert prog["items"][0]["hotspot_passages"] == 1

    wb = get_manuscript_workbench(store, "0313Razi.Hawi", scope="not_in_dicts")
    assert wb["progress"]["open_terms"] == 2
    assert wb["progress"]["pct_complete"] == 0.0
    assert len(wb["hotspot_passages"]) == 1
    assert wb["hotspot_passages"][0]["open_cluster_count"] == 2
    assert len(wb["crosslinked_manuscripts"]) == 1
    assert wb["crosslinked_manuscripts"][0]["doc_id"] == "PGP_1001"
    assert wb["crosslinked_manuscripts"][0]["shared_open_count"] == 2

    hs = find_cooccurring_unknown_hotspots(store, domain="arabic_premodern", max_targets=6)
    assert set(hs["cluster_ids"]) == {c1, c2}
    assert len(hs["hotspot_passages"]) >= 1

    plan_hs = propose_research_plan(store, domain="arabic_premodern", strategy="cooccurring_hotspots", max_targets=4)
    assert plan_hs["strategy"] == "cooccurring_hotspots"
    assert plan_hs["target_count"] == 2

    plan_ms = propose_research_plan(store, domain="arabic_premodern", strategy="manuscript", doc_id="0313Razi.Hawi", max_targets=4)
    assert plan_ms["strategy"] == "manuscript"
    assert plan_ms["doc_id"] == "0313Razi.Hawi"
    assert plan_ms["target_count"] == 2

    # Solve c1 -> completion climbs to 50%!
    store.verify_dossier(c1, english_gloss="Wormwood", category="plant", human_verified=True)
    wb2 = get_manuscript_workbench(store, "0313Razi.Hawi", scope="not_in_dicts")
    assert wb2["progress"]["pct_complete"] == 50.0
    assert wb2["progress"]["open_terms"] == 1
    assert wb2["progress"]["verified_terms"] == 1
    store.close()


def test_manual_translations_persist_feed_into_prompt_and_survive_reanalysis(tmp_path: Path) -> None:
    from rediscover.core.llm.dossier import build_dossier_prompt

    store, c1, _ = _seed_store(tmp_path / "trans.db")
    detail0 = store.cluster_detail(c1)
    assert len(detail0["occurrences"]) == 2
    occ1 = int(detail0["occurrences"][0]["occ_id"])
    occ2 = int(detail0["occurrences"][1]["occ_id"])

    # 1. User manually clicks "Translate" on snippet #2 -> persisted!
    store.save_occurrence_translation(c1, occ2, "A Cairo prescription containing **wormwood** and black cumin.")
    detail1 = store.cluster_detail(c1)
    by_id = {int(o["occ_id"]): o["english_translation"] for o in detail1["occurrences"]}
    assert "Cairo prescription" in by_id[occ2]
    assert by_id[occ1] == ""

    # 2. Prompt includes existing manual translation as context AND asks to translate occ1!
    prompt = build_dossier_prompt(detail1)
    assert "Existing English translation" in prompt
    assert "Cairo prescription" in prompt
    assert f"occ_id={occ1}" in prompt and "[NEEDS TRANSLATION]" in prompt

    # 3. Re-analyze returns only occ1's translation -> occ2's manual translation MUST survive!
    mock = _MockRouter(
        [
            {
                "english_gloss": "Wormwood (Artemisia absinthium)",
                "transliteration": "Afsantīn",
                "category": "plant",
                "summary": "Medicinal bitter wormwood herb.",
                "etymology_and_variants": "From Greek apsinthion.",
                "confidence": "high",
                "is_mystery": False,
                "passage_translations": [
                    {"occ_id": occ1, "english": "Take **wormwood** with black cumin in syrup."}
                ],
            }
        ]
    )
    analyze_cluster(store, mock, c1, judge_evolution=False)
    detail2 = store.cluster_detail(c1)
    by_id2 = {int(o["occ_id"]): o["english_translation"] for o in detail2["occurrences"]}
    assert "Take **wormwood**" in by_id2[occ1]
    assert "Cairo prescription" in by_id2[occ2]
    store.close()


def test_iiif_url_propagates_to_cluster_occurrences_and_manuscript_workbench(tmp_path: Path) -> None:
    from rediscover.core.manuscripts import get_manuscript_workbench

    store, c1, _ = _seed_store(tmp_path / "iiif_meta.db")
    with store.conn:
        store.conn.execute(
            "UPDATE documents SET metadata_json = ? WHERE doc_id = 'PGP_1001'",
            ('{"IIIF": "https://cudl.lib.cam.ac.uk/iiif/MS-TS-TEST-1"}',),
        )
    det = store.cluster_detail(c1)
    pgp_occs = [o for o in det["occurrences"] if o["doc_id"] == "PGP_1001"]
    assert len(pgp_occs) == 1
    assert pgp_occs[0]["iiif_url"] == "https://cudl.lib.cam.ac.uk/iiif/MS-TS-TEST-1"

    wb = get_manuscript_workbench(store, "PGP_1001", scope="all_rare")
    assert wb["document"]["iiif_url"] == "https://cudl.lib.cam.ac.uk/iiif/MS-TS-TEST-1"
    store.close()


def test_manuscript_reader_chunk_translation_export_and_vault_survival(tmp_path: Path) -> None:
    from rediscover.core.manuscripts import get_manuscript_reader_page, render_bilingual_manuscript_markdown

    db_path = tmp_path / "reader.db"
    store, _, _ = _seed_store(db_path)

    page0 = get_manuscript_reader_page(store, "0313Razi.Hawi", page=1, page_size=5)
    assert page0["total_passages"] == 1
    assert page0["translated_count"] == 0
    assert len(page0["passages"][0]["terms"]) == 2

    store.save_passage_translation(
        "arabic_premodern", "0313Razi.Hawi", 0, "Take **wormwood** with **black cumin** in a syrup.", "mock-model"
    )
    page1 = get_manuscript_reader_page(store, "0313Razi.Hawi", page=1, page_size=5)
    assert page1["translated_count"] == 1
    assert "wormwood" in page1["passages"][0]["english"]
    assert page1["passages"][0]["model_used"] == "mock-model"

    md = render_bilingual_manuscript_markdown(store, "0313Razi.Hawi")
    assert "Passage #1" in md and "wormwood" in md

    # Survives full DB deletion via CurationVault!
    store.close()
    db_path.unlink()
    store2, _, _ = _seed_store(db_path)
    store2.restore_curation()
    page2 = get_manuscript_reader_page(store2, "0313Razi.Hawi", page=1, page_size=5)
    assert page2["translated_count"] == 1
    assert "wormwood" in page2["passages"][0]["english"]
    store2.close()


def test_glossary_hints_and_llm_disagreement_reporting(tmp_path: Path) -> None:
    from rediscover.core.llm.dossier import translate_passage
    from rediscover.core.manuscripts import get_manuscript_reader_page, render_bilingual_manuscript_markdown

    db_path = tmp_path / "hints.db"
    store, c1, _ = _seed_store(db_path)
    store.verify_dossier(c1, english_gloss="Myrrh-resin (old wrong guess)", category="plant", human_verified=False)

    pid = int(store.conn.execute("SELECT passage_id FROM passages WHERE doc_id='0313Razi.Hawi' LIMIT 1").fetchone()[0])
    hints = store.get_passage_glossary_hints(pid, "arabic_premodern")
    assert len(hints) == 1
    assert hints[0]["cluster_id"] == c1
    assert "Myrrh-resin" in hints[0]["gloss"]

    captured_prompts: list[str] = []

    class _DisagreeRouter:
        def chat_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> tuple[dict[str, Any], str]:
            captured_prompts.append(user_prompt)
            return (
                {
                    "english": "Take wormwood (afsantin) with black cumin in syrup.",
                    "disagreements": [
                        {
                            "cluster_id": c1,
                            "term": "afsantin",
                            "existing_gloss": "Myrrh-resin (old wrong guess)",
                            "suggested_reading": "Wormwood (Artemisia absinthium)",
                            "reason": "Paired with black cumin in a bitter stomachic syrup, clearly wormwood rather than myrrh.",
                        }
                    ],
                },
                "mock-lemonade-27b",
            )

    res = translate_passage(
        router=_DisagreeRouter(),
        arabic_text="ويؤخذ أفسنتين مع شونيز في شراب",
        domain="arabic_premodern",
        glossary_hints=hints,
    )
    assert "Myrrh-resin" in captured_prompts[0]
    assert len(res["disagreements"]) == 1
    assert res["disagreements"][0]["suggested_reading"] == "Wormwood (Artemisia absinthium)"

    store.save_passage_translation(
        "arabic_premodern",
        "0313Razi.Hawi",
        0,
        res["english"],
        model_used=res["model_used"],
        notes={"hints_used": res["hints_used"], "disagreements": res["disagreements"]},
    )
    reader = get_manuscript_reader_page(store, "0313Razi.Hawi")
    assert len(reader["passages"][0]["disagreements"]) == 1
    md = render_bilingual_manuscript_markdown(store, "0313Razi.Hawi")
    assert "Contextual Glossary Disagreements" in md
    assert "Wormwood (Artemisia absinthium)" in md
    store.close()


def test_scan_sifter_decks_and_vault_survival(tmp_path: Path) -> None:
    from rediscover.core.sifter import get_sifter_deck

    pgp_dir = tmp_path / "corpora" / "pgp"
    pgp_dir.mkdir(parents=True)
    (pgp_dir / "documents.csv").write_text(
        "pgpid,url,iiif_urls,shelfmark,type,tags,description,languages_primary,languages_secondary,region\n"
        "101,,https://cudl.lib.cam.ac.uk/iiif/MS-1,T-S Ar.40.1,,,,Arabic,,Egypt\n"
        "102,,https://cudl.lib.cam.ac.uk/iiif/MS-2,T-S Ar.41.2,Paraliterary text,medicine,Unedited prescription for eye salve,Arabic,,Fustat\n"
        "103,,https://cudl.lib.cam.ac.uk/iiif/MS-3,T-S 13J1.1,Letter,trade,Normal merchant letter about flax,Judaeo-Arabic,,Alexandria\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "sift.db"
    store = RediscoverStore(db_path)

    d_unclass = get_sifter_deck(store, tmp_path, deck="unclassified")
    assert d_unclass["pool_counts"]["total_untranscribed_iiif"] == 3
    assert len(d_unclass["items"]) == 1
    assert d_unclass["items"][0]["scan_id"] == "pgp:101"

    d_med = get_sifter_deck(store, tmp_path, deck="medical_untrans")
    assert len(d_med["items"]) == 1
    assert d_med["items"][0]["scan_id"] == "pgp:102"

    # Classify pgp:101 -> disappears from unreviewed queue AND survives full DB deletion!
    store.save_scan_classification(
        scan_id="pgp:101",
        verdict="medical_recipe",
        shelfmark="T-S Ar.40.1",
        manifest_url="https://cudl.lib.cam.ac.uk/iiif/MS-1",
        ai_summary="2-column Arabic drug recipe",
        note="Looks like an eye salve",
    )
    d_unclass2 = get_sifter_deck(store, tmp_path, deck="unclassified", unreviewed_only=True)
    assert len(d_unclass2["items"]) == 0
    assert d_unclass2["classified_stats"]["medical_recipe"] == 1

    store.close()
    db_path.unlink()
    store2 = RediscoverStore(db_path)
    store2.restore_curation()
    saved = store2.list_scan_classifications(verdict="medical_recipe")
    assert len(saved) == 1
    assert saved[0]["scan_id"] == "pgp:101"
    assert saved[0]["note"] == "Looks like an eye salve"
    store2.close()


def test_kraken_model_routing_and_hebrew_ocr_bridge(tmp_path: Path) -> None:
    from rediscover.core.pipeline import run_pipeline
    from rediscover.domains.arabic_premodern.pack import ArabicPremodernPack
    from rediscover.domains.arabic_premodern.rasm import romanize_arabic
    from rediscover.ocr.adapters.kraken_wsl import list_kraken_models, resolve_kraken_model
    from rediscover.ocr.schema import OcrDocument, OcrPage

    models = list_kraken_models()
    ids = {m["id"] for m in models}
    assert {"arabic_muharaf", "hebrew_biblia", "hebrew_sephardi", "arabic_tarima"} <= ids

    # Auto-routing respects Arabic-script Genizah vs Judaeo-Arabic / Hebrew / Sephardi
    assert resolve_kraken_model(preset="auto", languages="Arabic", title="T-S Ar.40.1")["id"] == "arabic_muharaf"
    assert resolve_kraken_model(preset="auto", languages="Judaeo-Arabic", title="T-S 13J1.1")["id"] == "hebrew_biblia"
    assert resolve_kraken_model(preset="auto", languages="Hebrew", script_guess="Sephardi")["id"] == "hebrew_sephardi"
    assert resolve_kraken_model(preset="auto", title="Wellcome MS Hebrew A16")["id"] == "hebrew_biblia"
    assert resolve_kraken_model(preset="hebrew_sephardi", languages="Arabic")["id"] == "hebrew_sephardi"

    # Hebrew-script Judaeo-Arabic romanization + rasm bridging from .ocr.json into OpenITI cluster
    assert romanize_arabic("אפסנתין") == "afsntīn"

    ocr_file = tmp_path / "genizah_heb_test.ocr.json"
    OcrDocument(
        doc_id="genizah_heb_test",
        title="Genizah Judaeo-Arabic Recipe",
        pages=[
            OcrPage(
                page_num=1,
                image_path="folio_0001.jpg",
                text="יוכד אפסנתין ושראב",
                engine="kraken_wsl",
                model_used="hebrew_biblia.mlmodel",
            )
        ],
    ).save(ocr_file)

    ar_file = tmp_path / "0313Razi.Test.mARkdown"
    ar_file.write_text("#OpenITI#\n#META#Header#End#\nويؤخذ أفسنتين مع عسل\n", encoding="utf-8")

    db_path = tmp_path / "heb_ocr.db"
    store = RediscoverStore(db_path)
    pack = ArabicPremodernPack(min_rasm_len=4)
    run_pipeline(
        pack=pack,
        store=store,
        corpus_files=[ocr_file, ar_file],
        metadata_by_filename={},
        reference_vocab=set(),
        high_freq_vocab=set(),
        min_docs=2,
    )
    rows = store.conn.execute("SELECT canonical_form, doc_count FROM clusters").fetchall()
    # Both Arabic 'أفسنتين' and Hebrew-script Kraken OCR 'אפסנתין' collapse into the SAME dotless rasm cluster!
    assert any(int(r["doc_count"]) == 2 for r in rows)
    store.close()


def test_vlm_repetition_loop_and_truncated_json_salvage() -> None:
    from rediscover.ocr.adapters.lemonade_vision import _has_repetition_loop, _salvage_truncated_ocr_json

    broken = (
        '```json\n{\n "confidence": 0.75,\n "damaged": true,\n '
        '"damage_notes": "Heavy staining",\n "lines": [\n '
        '"[?] תשיע וזכור תורת [?] תשיע וזכור תורת [?] תשיע וזכור תורת [?] תשיע וזכור תורת [?] תש'
    )
    assert _has_repetition_loop(broken) is True
    salvaged = _salvage_truncated_ocr_json(broken)
    assert salvaged["confidence"] == 0.75
    assert salvaged["damaged"] is True
    assert len(salvaged["lines"]) == 1
    assert "…" in salvaged["lines"][0]
    assert "truncated" in salvaged["damage_notes"].lower()


def test_discipline_taxonomy_filtering_and_cross_category_bridges(tmp_path: Path) -> None:
    from rediscover.core.disciplines import (
        analyze_cross_discipline_transfer,
        get_cross_discipline_bridges,
        infer_document_discipline,
    )

    assert infer_document_discipline("0440AbuRayhanBiruni.Jamahir") == "crafts_manufacturing"
    assert infer_document_discipline("0454IbnBadisSanhaji.CumdatKuttab") == "crafts_manufacturing"
    assert infer_document_discipline("0753CizzDinJaldaki.DurratGhawwas") == "alchemy_chemistry"
    assert infer_document_discipline("0590IbnNasrJalalDinShayzari.NihayatRutba") == "trade_guilds"
    assert infer_document_discipline("0025BCEVitruvius.DeArchitectura10_Machines") == "engineering"
    assert infer_document_discipline("0400Apicius.DeReCoquinaria", source_type="cookbook_dietetics") == "cooking"
    assert infer_document_discipline("0313IbnZakariyyaRazi.HawiFiTibb") == "medicine"

    db_path = tmp_path / "disc.db"
    store = RediscoverStore(db_path)
    p1 = store.upsert_document(
        DocumentRecord("0313Razi.Hawi", "0313Razi.Hawi", "Hawi", "Razi", 313, "Iraq", "medicine", "arabic_premodern", "openiti", 50),
        [PassageRecord(0, "p1", "1", "ويؤخذ نوشادر في كحل للعين")],
    )
    p2 = store.upsert_document(
        DocumentRecord("0454IbnBadisSanhaji.CumdatKuttab", "0454IbnBadisSanhaji.CumdatKuttab", "Umdat al-Kuttab", "Ibn Badis", 454, "Maghrib", "crafts", "arabic_premodern", "openiti", 50),
        [PassageRecord(0, "p1", "1", "ويذاب نوشادر مع زاج لعمل المداد")],
    )
    p3 = store.upsert_document(
        DocumentRecord("0753CizzDinJaldaki.DurratGhawwas", "0753CizzDinJaldaki.DurratGhawwas", "Durrat al-Ghawwas", "Jaldaki", 753, "Egypt", "alchemy", "arabic_premodern", "openiti", 50),
        [PassageRecord(0, "p1", "1", "وتصعيد نوشادر في القرعة والأنبيق")],
    )
    pmap = {
        ("0313Razi.Hawi", 0): p1[0],
        ("0454IbnBadisSanhaji.CumdatKuttab", 0): p2[0],
        ("0753CizzDinJaldaki.DurratGhawwas", 0): p3[0],
    }
    store.insert_clusters_and_occurrences(
        [
            ClusterRecord("arabic_premodern", "نوشادر", "نوشادر", {"نوشادر": 3}, 3, 3, 2.5, False, "", 0.2, 0.2, "independent"),
        ],
        {
            "نوشادر": [
                OccurrenceRecord("0313Razi.Hawi", 0, "نوشادر", "نوشادر", "نوشادر", 6, 12, "ويؤخذ", "في كحل"),
                OccurrenceRecord("0454IbnBadisSanhaji.CumdatKuttab", 0, "نوشادر", "نوشادر", "نوشادر", 6, 12, "ويذاب", "مع زاج"),
                OccurrenceRecord("0753CizzDinJaldaki.DurratGhawwas", 0, "نوشادر", "نوشادر", "نوشادر", 6, 12, "وتصعيد", "في القرعة"),
            ]
        },
        pmap,
    )
    # Filter by specific discipline AND cross_discipline
    assert len(store.top_clusters("arabic_premodern", discipline="alchemy_chemistry")) == 1
    assert len(store.top_clusters("arabic_premodern", discipline="engineering")) == 0
    assert len(store.top_clusters("arabic_premodern", discipline="cross_discipline")) == 1

    # Cross-discipline bridges & pair matrix
    cb = get_cross_discipline_bridges(store, domain="arabic_premodern", discipline_a="alchemy_chemistry", discipline_b="crafts_manufacturing")
    assert cb["filtered_count"] == 1
    assert set(cb["bridges"][0]["disciplines"]) == {"alchemy_chemistry", "crafts_manufacturing", "medicine"}
    assert len(cb["pair_matrix"]) == 3

    # Cross-discipline LLM transfer analysis
    cid = cb["bridges"][0]["cluster_id"]
    mock = _MockRouter(
        [
            {
                "material_or_concept": "Sal ammoniac (ammonium chloride)",
                "is_true_bridge": True,
                "bridge_type": "alchemical_craft_transfer",
                "cross_discipline_summary": "Used across eye salves, iron-gall inks, and alchemical sublimation.",
                "role_by_discipline": [
                    {"discipline": "Medicine", "role": "Ophthalmic caustic/cleanser in collyria"},
                    {"discipline": "Crafts", "role": "Mordant/modifier in ink production"},
                    {"discipline": "Alchemy", "role": "Volatile spirit sublimated in alembics"},
                ],
                "semantic_shift_notes": "Same chemical salt, differing in purity and calcination.",
            }
        ]
    )
    tr = analyze_cross_discipline_transfer(store, mock, cid)
    assert tr["analysis"]["bridge_type"] == "alchemical_craft_transfer"
    assert len(tr["disciplines"]) == 3
    store.close()


def test_master_catalog_and_author_citation_network(tmp_path: Path) -> None:
    from rediscover.core.authors import build_author_citation_network, get_author_profile
    from rediscover.core.manuscripts import list_manuscript_catalog

    db_path = tmp_path / "authors.db"
    store = RediscoverStore(db_path)
    store.upsert_document(
        DocumentRecord("0313IbnZakariyyaRazi.HawiFiTibb", "u1", "al-Hawi", "al-Razi", 313, "Iraq", "medicine", "arabic_premodern", "openiti", 200),
        [
            PassageRecord(seq_idx=0, heading="p1", page_ref="1", raw_text="قال جالينوس في الأدوية المفردة وذكر ديسقوريدوس هذا النبات"),
            PassageRecord(seq_idx=1, heading="p2", page_ref="2", raw_text="وقال أبقراط في الفصول إن هذا نافع"),
        ],
    )
    store.upsert_document(
        DocumentRecord("0646IbnBaytarAndalusi.JamicLiMufradat", "u2", "al-Jami", "Ibn al-Baytar", 646, "Andalus", "medicine", "arabic_premodern", "openiti", 180),
        [
            PassageRecord(seq_idx=0, heading="p1", page_ref="1", raw_text="ذكر الرازي في الحاوي عن جالينوس وديسقوريدوس"),
        ],
    )
    store.upsert_document(
        DocumentRecord("0454IbnBadisSanhaji.CumdatKuttab", "u3", "Umdat al-Kuttab", "Ibn Badis", 454, "Maghrib", "crafts", "arabic_premodern", "openiti", 90),
        [PassageRecord(seq_idx=0, heading="p1", page_ref="1", raw_text="صفة مداد جيد بالزاج والعفص")],
    )

    # Master catalog filtering & sorting
    cat_all = list_manuscript_catalog(store, domain="arabic_premodern", sort="date_asc")
    assert cat_all["total"] == 3
    assert cat_all["items"][0]["doc_id"] == "0313IbnZakariyyaRazi.HawiFiTibb"
    cat_crafts = list_manuscript_catalog(store, domain="arabic_premodern", discipline="crafts_manufacturing")
    assert cat_crafts["total"] == 1
    assert cat_crafts["items"][0]["author_id"] == "ibn_badis"

    # Author citation network mining + evidence snippets
    net = build_author_citation_network(store, domain="arabic_premodern", force=True)
    assert net["total_citations_mined"] >= 6
    pairs = {(e["src_author_id"], e["dst_author_id"]): e for e in net["citation_edges"]}
    assert ("razi", "galen") in pairs
    assert ("ibn_baytar", "razi") in pairs
    assert ("ibn_baytar", "dioscorides") in pairs
    assert pairs[("ibn_baytar", "razi")]["samples"][0]["doc_id"] == "0646IbnBaytarAndalusi.JamicLiMufradat"

    prof = get_author_profile(store, "arabic_premodern", "razi")
    assert any(e["dst_author_id"] == "galen" for e in prof["cites"])
    assert any(e["src_author_id"] == "ibn_baytar" for e in prof["cited_by"])
    store.close()


def test_procedure_sifter_variant_families_and_vault_survival(tmp_path: Path) -> None:
    from rediscover.core.procedures import analyze_procedure_family_evolution, build_procedure_index

    db_path = tmp_path / "procs.db"
    store = RediscoverStore(db_path)

    # Seed 3 dated Arabic works sharing a vinegar + saffron + myrrh + ginger formula
    # that evolves from honey (early medical) -> sugar + rosewater (later culinary/medical)
    store.upsert_document(
        DocumentRecord("0313Razi.Hawi", "u1", "al-Hawi", "al-Razi", 313, "Iraq", "medicine", "arabic_premodern", "openiti", 120),
        [
            PassageRecord(
                seq_idx=0,
                heading="صفة شراب",
                page_ref="1",
                raw_text="صفة شراب نافع: يؤخذ زعفران درهم وزنجبيل مثقال وخل وعسل ويدق ويسحق ويطبخ على نار لينة ويصفى.",
            ),
        ],
    )
    store.upsert_document(
        DocumentRecord("0623IbnAdim.Wusla", "u2", "al-Wusla ila al-Habib", "Ibn al-Adim", 623, "Levant", "cooking", "arabic_premodern", "cookbook_dietetics", 120),
        [
            PassageRecord(
                seq_idx=0,
                heading="صفة شراب بالسكر",
                page_ref="2",
                raw_text="صفة شراب لذيذ: يؤخذ زعفران درهم وزنجبيل مثقال وخل وسكر وماء ورد ويدق ويطبخ على نار لينة ويصفى.",
            ),
        ],
    )
    store.upsert_document(
        DocumentRecord("0454IbnBadis.CumdatKuttab", "u3", "Umdat al-Kuttab", "Ibn Badis", 454, "Maghrib", "crafts", "arabic_premodern", "openiti", 120),
        [
            PassageRecord(
                seq_idx=0,
                heading="صفة مداد",
                page_ref="3",
                raw_text="صفة مداد جيد: يؤخذ عفص درهم وزاج وصمغ عربي ويدق ويسحق ويخلط بماء ويصفى للكتابة.",
            ),
        ],
    )

    idx = build_procedure_index(store, domain="arabic_premodern", force=True)
    assert idx["total_extracted"] == 3
    assert idx["family_count"] >= 1

    fam = idx["families"][0]
    assert fam["manuscript_count"] == 2
    assert fam["is_cross_discipline"] is True
    assert fam["has_substitutions"] is True
    # Earliest witness is al-Razi (313 AH), later variant is Ibn al-Adim (623 AH) with Honey -> Sugar substitution!
    assert fam["variants"][0]["doc_id"] == "0313Razi.Hawi"
    assert fam["variants"][0]["is_base"] is True
    v2 = fam["variants"][1]
    assert v2["doc_id"] == "0623IbnAdim.Wusla"
    assert any("Honey" in s and "Sugar" in s for s in v2["substitutions"])
    assert any("Rosewater" in m for m in v2["added_materials"])

    # Mock Lemonade evolution synthesis
    mock = _MockRouter(
        [
            {
                "family_title": "Saffron-Ginger Oxymel / Spiced Syrup",
                "archetype_purpose": "Spiced sour-sweet syrup transitioning from pharmacy to courtly dining.",
                "core_backbone": ["saffron", "ginger", "vinegar", "grinding & simmering"],
                "evolution_narrative": "Between 10th-century Iraq and 13th-century Syria, cane sugar replaced honey and rosewater was added.",
                "key_modifications": [
                    {"witness": "0623IbnAdim.Wusla", "change_type": "substitution", "detail": "Replaced honey with sugar and added rosewater."}
                ],
                "historical_drivers": "Expansion of Levantine sugar production and elite culinary taste.",
            }
        ]
    )
    ev = analyze_procedure_family_evolution(store, mock, "arabic_premodern", fam["family_id"])
    assert ev["evolution"]["family_title"] == "Saffron-Ginger Oxymel / Spiced Syrup"

    # Curation Vault survival across full DB deletion!
    proc_id = v2["proc_id"]
    store.save_procedure_curation(
        domain="arabic_premodern",
        proc_id=proc_id,
        doc_id=v2["doc_id"],
        seq_idx=v2["seq_idx"],
        verdict="cross_craft_gem",
        custom_category="culinary_recipe",
        title="Spiced Syrup",
        note="Classic honey->sugar shift",
    )
    assert store.get_procedure_curation_stats("arabic_premodern")["cross_craft_gem"] == 1
    store.close()
    db_path.unlink()

    store2 = RediscoverStore(db_path)
    store2.restore_curation()
    cur = store2.list_procedure_curations("arabic_premodern")
    assert proc_id in cur
    assert cur[proc_id]["verdict"] == "cross_craft_gem"
    assert cur[proc_id]["note"] == "Classic honey->sugar shift"
    store2.close()


def test_restore_dossiers_preserves_evidence_and_curation_fields(tmp_path: Path) -> None:
    """Domain rebuilds (`snapshot_dossiers` -> `restore_dossiers`) must preserve evidence_json & curation fields."""
    store, c1, _ = _seed_store(tmp_path / "restore_ev.db")
    ev_snap = {"doc_count": 2, "source_types": {"openiti": 1, "genizah_pgp": 1}, "dict_status": "unattested"}
    store.upsert_dossier(
        {
            "cluster_id": c1,
            "model_used": "Gemma-4-31B-it-MTP-GGUF",
            "english_gloss": "Wormwood",
            "transliteration": "afsantīn",
            "category": "plant",
            "summary": "Bitter herb.",
            "etymology_and_variants": "Greek apsinthion",
            "confidence": "high",
            "is_mystery": False,
            "evidence_snapshot": ev_snap,
        }
    )
    store.verify_dossier(c1, english_gloss="Wormwood (verified)", category="plant", human_verified=True, curator_note="Checked")

    snap = store.snapshot_dossiers("arabic_premodern")
    with store.conn:
        store.conn.execute("DELETE FROM dossiers")
    assert store.restore_dossiers("arabic_premodern", snap) == 1

    restored = store.get_dossier(c1)
    assert restored is not None
    assert bool(restored["human_verified"]) is True
    assert restored["curator_note"] == "Checked"
    assert restored["evidence_snapshot"]["doc_count"] == 2
    assert restored["evidence_snapshot"]["dict_status"] == "unattested"
    store.close()
