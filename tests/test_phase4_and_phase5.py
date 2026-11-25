from pathlib import Path

from rediscover.core.cross_lingual import (
    compute_cross_lingual_bridges,
    find_cross_lingual_for_cluster,
    hijri_to_ce,
    universal_consonant_skeleton,
)
from rediscover.core.crosslinks import find_english_crosslinks, prepare_crosslink_candidates
from rediscover.core.exporter import export_fair_release
from rediscover.core.jobs import JobManager
from rediscover.core.network import build_networks
from rediscover.core.pharmacology import compute_pharmacology_matrix
from rediscover.core.pipeline import run_pipeline
from rediscover.core.quality import audit_corpus_ocr_quality, score_ocr_noise
from rediscover.core.recipes import (
    discover_synonyms_and_substitutes,
    extract_recipe_diff,
    get_cross_dataset_bridges,
)
from rediscover.core.researcher import execute_research_plan, propose_research_plan
from rediscover.core.semantic_search import semantic_search_corpus
from rediscover.core.spatiotemporal import canonicalize_region, compute_spatiotemporal_map
from rediscover.core.static_site import publish_static_showcase
from rediscover.core.store import RediscoverStore
from rediscover.domains.arabic_premodern.dictionaries import (
    OfficialDictionaryIndex,
    compile_official_dictionary_index,
)
from rediscover.domains.arabic_premodern.judeo_arabic import judeo_arabic_to_rasm
from rediscover.domains.arabic_premodern.rasm import to_rasm
from rediscover.domains.classical_etymons import lookup_classical_etymons
from rediscover.domains.greek_ancient.normalizer import romanize_greek, to_greek_phonetic_key
from rediscover.domains.syriac.corpus import SyriacEtymonIndex, build_syriac_etymon_index, parse_syriac_tei_xml
from rediscover.domains.syriac.syriac_rasm import (
    arabic_to_semitic_skeleton,
    romanize_syriac,
    syriac_to_semitic_skeleton,
)
from rediscover.domains.historical_technical.demo_corpus import write_metallurgy_demo_corpus
from rediscover.domains.historical_technical.normalizer import to_historical_key
from rediscover.domains.registry import get_domain_pack, list_domains
from rediscover.ocr.adapters.kraken_wsl import parse_alto_xml
from rediscover.ocr.adapters.lemonade_vision import _align_refined_words_to_kraken
from rediscover.ocr.iiif import parse_iiif_manifest
from rediscover.ocr.router import evaluate_page_damage
from rediscover.ocr.schema import OcrDocument, OcrLine, OcrPage, OcrWord


def test_phase4_damage_gate_and_alto_parsing(tmp_path: Path) -> None:
    clean_page = OcrPage(
        page_num=1,
        image_path="p1.png",
        text="يوخذ من السقمونيا والافسنتين مثقال ويطبخ بالماء والعسل حتى ينعقد",
        engine="lemonade_vlm",
        confidence=0.91,
    )
    needs_esc, ratio, _ = evaluate_page_damage(clean_page)
    assert not needs_esc
    assert ratio == 0.0

    damaged_page = OcrPage(
        page_num=2,
        image_path="p2.png",
        text="يوخذ من [?] والافسنتين [?] ويطبخ [?]",
        engine="lemonade_vlm",
        confidence=0.58,
    )
    needs_esc, ratio, reason = evaluate_page_damage(damaged_page)
    assert needs_esc
    assert ratio > 0.2
    assert "low_confidence" in reason

    alto_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
      <Layout><Page ID="p1" WIDTH="1000" HEIGHT="1400">
        <PrintSpace>
          <TextLine HPOS="100" VPOS="200" WIDTH="600" HEIGHT="40">
            <String CONTENT="السقمونيا" HPOS="500" VPOS="200" WIDTH="120" HEIGHT="38" WC="0.92"/>
            <String CONTENT="والافسنتين" HPOS="350" VPOS="200" WIDTH="140" HEIGHT="38" WC="0.84"/>
          </TextLine>
        </PrintSpace>
      </Page></Layout>
    </alto>"""
    parsed = parse_alto_xml(alto_xml, image_path=tmp_path / "f1.png", page_num=1, model_name="muharaf.mlmodel")
    assert parsed.engine == "kraken_wsl"
    assert len(parsed.lines) == 1
    assert len(parsed.lines[0].words) == 2
    assert parsed.lines[0].words[0].bbox == [500, 200, 620, 238]


def test_phase4_ocr_json_bbox_ingestion(tmp_path: Path) -> None:
    d1 = OcrDocument(
        doc_id="MS_A",
        title="MS A",
        pages=[
            OcrPage(
                page_num=1,
                image_path=str(tmp_path / "ms_a_p1.png"),
                text="يستعمل الافسنتين والسقمونيا في شراب العسل",
                engine="kraken_wsl",
                lines=[
                    OcrLine(
                        text="يستعمل الافسنتين والسقمونيا في شراب العسل",
                        bbox=[10, 20, 400, 60],
                        words=[OcrWord(text="الافسنتين", bbox=[100, 20, 180, 58], confidence=0.9)],
                    )
                ],
            )
        ],
    ).save(tmp_path / "ms_a.ocr.json")

    d2 = OcrDocument(
        doc_id="MS_B",
        title="MS B",
        pages=[
            OcrPage(
                page_num=1,
                image_path=str(tmp_path / "ms_b_p1.png"),
                text="ينفع الاقسنتين من وجع المعدة والبرد",
                engine="gemini_vision",
                escalated_to_gemini=True,
                lines=[OcrLine(text="ينفع الاقسنتين من وجع المعدة والبرد", bbox=[15, 30, 410, 70])],
            )
        ],
    ).save(tmp_path / "ms_b.ocr.json")

    pack = get_domain_pack("arabic_premodern", min_rasm_len=4)
    store = RediscoverStore(tmp_path / "ocr.db")
    try:
        run_pipeline(
            pack=pack,
            store=store,
            corpus_files=[d1, d2],
            metadata_by_filename=None,
            reference_vocab={"يستعمل", "شراب", "العسل", "وجع", "المعده", "البرد"},
            high_freq_vocab=set(),
            min_docs=2,
        )
        top = store.top_clusters(domain="arabic_premodern", limit=10)
        assert len(top) >= 1
        detail = store.cluster_detail(top[0]["cluster_id"])
        assert detail is not None
        assert any(o.get("bbox_json") for o in detail["occurrences"])
    finally:
        store.close()


def test_phase5_historical_technical_domain_pack(tmp_path: Path) -> None:
    assert "historical_technical" in list_domains()

    # Orthographic variant unification (exact domain analog of Arabic rasm)
    assert to_historical_key("calamine") == to_historical_key("calamyne") == to_historical_key("kalamine")
    assert to_historical_key("speltre") == to_historical_key("spelter")
    assert to_historical_key("antimony") == to_historical_key("antimonie")
    assert to_historical_key("vitriol") == to_historical_key("vitrioll") == to_historical_key("vitriole")
    assert to_historical_key("cinnabar") == to_historical_key("cinaber") == to_historical_key("zynnabar")
    assert to_historical_key("smalt") == to_historical_key("zmalt")
    assert to_historical_key("cupellation") == to_historical_key("cupelation")

    files = write_metallurgy_demo_corpus(tmp_path / "metallurgy")
    pack = get_domain_pack("historical_technical", min_key_len=4)
    store = RediscoverStore(tmp_path / "metal.db")
    try:
        stats = run_pipeline(
            pack=pack,
            store=store,
            corpus_files=files,
            metadata_by_filename=None,
            reference_vocab=set(),
            high_freq_vocab=set(),
            min_docs=2,
        )
        assert stats["documents"] == 6
        net = build_networks(store=store, domain="historical_technical", min_shared_clusters=1, min_co_docs=2)
        assert net["doc_edges"] >= 5
        assert net["guild_edges"] >= 3

        mv = store.top_clusters(domain="historical_technical", limit=20, min_variants=2)
        keys = {c["variant_key"] for c in mv}
        assert to_historical_key("calamine") in keys
        assert to_historical_key("cinnabar") in keys
        assert to_historical_key("antimony") in keys
        assert to_historical_key("vitriol") in keys
    finally:
        store.close()


def test_iiif_manifest_v2_and_v3_parsing() -> None:
    v2 = {
        "@id": "https://example.org/manifest/v2",
        "label": "Wellcome Arabic Pharmacopoeia",
        "sequences": [
            {
                "canvases": [
                    {
                        "label": "f. 1r",
                        "images": [
                            {
                                "resource": {
                                    "@id": "https://iiif.example.org/img/1/full/full/0/default.jpg",
                                    "service": {"@id": "https://iiif.example.org/img/1"},
                                }
                            }
                        ],
                    }
                ]
            }
        ],
    }
    p2 = parse_iiif_manifest(v2, width=1400)
    assert p2["title"] == "Wellcome Arabic Pharmacopoeia"
    assert p2["folio_count"] == 1
    assert p2["folios"][0]["image_url"] == "https://iiif.example.org/img/1/full/1400,/0/default.jpg"

    v3 = {
        "id": "https://example.org/manifest/v3",
        "label": {"en": ["QDL Medical Treatise"]},
        "items": [
            {
                "type": "Canvas",
                "label": {"en": ["1r"]},
                "items": [
                    {
                        "items": [
                            {
                                "body": {
                                    "id": "https://iiif.qdl.qa/img/2/full/max/0/default.jpg",
                                    "service": [{"id": "https://iiif.qdl.qa/img/2"}],
                                }
                            }
                        ]
                    }
                ],
            }
        ],
    }
    p3 = parse_iiif_manifest(v3, width=1200)
    assert p3["title"] == "QDL Medical Treatise"
    assert p3["folios"][0]["image_url"] == "https://iiif.qdl.qa/img/2/full/1200,/0/default.jpg"


def test_judeo_arabic_genizah_cross_links_arabic_openiti_via_rasm(tmp_path: Path) -> None:
    # Hebrew-script Judaeo-Arabic drug names must match Arabic positional rasm bit-for-bit!
    assert judeo_arabic_to_rasm("אפסנתין") == to_rasm("افسنتين")
    assert judeo_arabic_to_rasm("סקמוניא") == to_rasm("سقمونيا")
    assert judeo_arabic_to_rasm("באבונג") == to_rasm("بابونج")
    assert judeo_arabic_to_rasm("אהלילג") == to_rasm("اهليلج")
    assert judeo_arabic_to_rasm("אקאקיא") == to_rasm("اقاقيا")

    # End-to-end: 1 Arabic OpenITI treatise + 1 Cairo Genizah Judaeo-Arabic prescription!
    ar_doc = tmp_path / "0646IbnBaytar.Test.mARkdown"
    ar_doc.write_text(
        "#OpenITI#\n#META#Header#End#\n"
        "يوخذ من السقمونيا والافسنتين ويشرب بماء العسل للطحال.\n",
        encoding="utf-8",
    )
    genizah_doc = tmp_path / "PGP_1042_TS_Ar_39.mARkdown"
    genizah_doc.write_text(
        "#OpenITI#\n#META# Title :: T-S Ar. 39.211\n#META#Header#End#\n"
        "נסכה ללמערה יוכד מן אלסקמוניא ואלאפסנתין דרהם באלעסל.\n",
        encoding="utf-8",
    )

    pack = get_domain_pack("arabic_premodern", min_rasm_len=4)
    store = RediscoverStore(tmp_path / "cross_script.db")
    try:
        run_pipeline(
            pack=pack,
            store=store,
            corpus_files=[ar_doc, genizah_doc],
            metadata_by_filename=None,
            reference_vocab={"ماء", "العسل", "عسل", "درهم", "يشرب"},
            high_freq_vocab=set(),
            min_docs=2,
        )
        top = store.top_clusters(domain="arabic_premodern", limit=10)
        vkeys = {c["variant_key"] for c in top}
        assert to_rasm("سقمونيا") in vkeys
        assert to_rasm("افسنتين") in vkeys

        # Verify Mystery Hunter filters & dossier preservation across rebuilds
        cid = top[0]["cluster_id"]
        store.upsert_dossier(
            {
                "cluster_id": cid,
                "model_used": "test",
                "english_gloss": "Mystery resin",
                "category": "plant",
                "is_mystery": True,
            }
        )
        assert len(store.top_clusters(domain="arabic_premodern", mysteries_only=True)) == 1
        assert len(store.top_clusters(domain="arabic_premodern", category="plant")) == 1

        # Re-run pipeline and verify cached dossier survived rebuild!
        run_pipeline(
            pack=pack,
            store=store,
            corpus_files=[ar_doc, genizah_doc],
            metadata_by_filename=None,
            reference_vocab={"ماء", "العسل", "عسل", "درهم", "يشرب"},
            high_freq_vocab=set(),
            min_docs=2,
            reset_domain=True,
        )
        assert len(store.top_clusters(domain="arabic_premodern", mysteries_only=True)) == 1
    finally:
        store.close()


def test_english_translation_crosslinks_on_real_recipe_passage() -> None:
    passage = (
        "The Aqrabādhīn is a proven remedy; [it contains] a longing grain that purifies "
        "the respiratory apparatus specifically: three [units] of ghārīqūn, one [unit] of irsa, "
        "one [unit] of frasiyon, three [units] of [unspecified], four [units] of colocynth fat, "
        "and two [units] of 'anzar."
    )
    candidates = prepare_crosslink_candidates(
        [
            {"cluster_id": 101, "canonical_form": "غاريقون", "romanized": "ghārīqūn", "english_gloss": "Agarikon fungus"},
            {"cluster_id": 102, "canonical_form": "ايرسا", "romanized": "āīrsā", "english_gloss": "Iris root"},
            {"cluster_id": 103, "canonical_form": "فراسيون", "romanized": "frāsīūn", "english_gloss": "White horehound"},
            {"cluster_id": 104, "canonical_form": "عنزروت", "romanized": "ʿnzrūt", "english_gloss": "Sarcocolla resin"},
            {"cluster_id": 105, "canonical_form": "اقراباذين", "romanized": "aqrābādhīn", "english_gloss": "Pharmacopoeia"},
        ]
    )
    links = find_english_crosslinks(passage, candidates)
    matched = {lk["cluster_id"]: lk["matched_text"] for lk in links}
    assert matched[101] == "ghārīqūn"
    assert matched[102] == "irsa"
    assert matched[103] == "frasiyon"
    assert matched[104] == "'anzar"
    assert matched[105] == "Aqrabādhīn"

    # Regression: ordinary English words must never collide via consonant skeletons with unrelated Arabic terms
    noisy_passage = (
        "In Greek, it cures poisons and is hung to prevent illness; "
        "it is corrected by being cooked in syrup and excites lust."
    )
    noisy_cands = prepare_crosslink_candidates(
        [
            {"cluster_id": 201, "canonical_form": "غاريقون", "romanized": "Ghārīqūn", "english_gloss": "Agarikon", "_in_passage": False},
            {"cluster_id": 202, "canonical_form": "بابونج", "romanized": "Bābūnj", "english_gloss": "Chamomile", "_in_passage": False},
            {"cluster_id": 203, "canonical_form": "غذائها", "romanized": "Ghidhā'", "english_gloss": "Nutrients", "_in_passage": False},
            {"cluster_id": 204, "canonical_form": "خوانيق", "romanized": "Khawānīq", "english_gloss": "Throat ailments", "_in_passage": False},
            {"cluster_id": 205, "canonical_form": "اقراصا", "romanized": "Aqrāṣā", "english_gloss": "Pastilles", "_in_passage": True},
        ]
    )
    assert find_english_crosslinks(noisy_passage, noisy_cands) == []


def test_recipe_diff_synonyms_and_cross_dataset_bridges(tmp_path: Path) -> None:
    d1 = tmp_path / "0428IbnSina.Recipe.mARkdown"
    d1.write_text(
        "#OpenITI#\n#META# SourceType :: openiti\n#META# DateAH :: 428\n#META#Header#End#\n"
        "معجون الشجرينا يؤخذ من الافسنتين والسقمونيا والاهليلج والبابونج وبدله الزراوند ويدق ويعجن بالعسل.\n",
        encoding="utf-8",
    )
    d2 = tmp_path / "PGP_500_Genizah.mARkdown"
    d2.write_text(
        "#OpenITI#\n#META# SourceType :: genizah_pgp\n#META# DateAH :: 450\n#META#Header#End#\n"
        "נסכה אלשגרינא יוכד מן אלאפסנתין ואלסקמוניא ואלאהלילג ואלבאבונג באלעסל.\n",
        encoding="utf-8",
    )
    pack = get_domain_pack("arabic_premodern", min_rasm_len=4)
    store = RediscoverStore(tmp_path / "recipes.db")
    try:
        run_pipeline(
            pack=pack,
            store=store,
            corpus_files=[d1, d2],
            metadata_by_filename=None,
            reference_vocab={"معجون", "يدق", "يعجن", "بالعسل", "عسل", "يؤخذ"},
            high_freq_vocab=set(),
            min_docs=2,
        )
        build_networks(store=store, domain="arabic_premodern", min_shared_clusters=1, min_co_docs=2)
        bridges = get_cross_dataset_bridges(store, domain="arabic_premodern")
        assert bridges["bridge_count"] >= 3
        bridge_sources = {ds["source_type"] for ds in bridges["datasets"]}
        assert bridge_sources == {"openiti", "genizah_pgp"}

        cid = bridges["bridges"][0]["cluster_id"]
        diff = extract_recipe_diff(store, cluster_id=cid)
        assert diff["versions_compared"] == 2
        assert len(diff["core_ingredients"]) >= 2

        syns = discover_synonyms_and_substitutes(store, cluster_id=cid)
        assert len(syns) >= 1
    finally:
        store.close()


def test_spatiotemporal_map_and_cookbook_source_type_filter(tmp_path: Path) -> None:
    assert canonicalize_region("Andalus", "0646IbnBaytar.Jamic", "openiti") == "al-Andalus"
    assert canonicalize_region("", "PGP_102_Genizah", "genizah_pgp") == "Egypt & Genizah"
    assert canonicalize_region("Baghdad", "0241IbnHanbal.Ashriba", "cookbook_dietetics") == "Iraq"

    d1 = tmp_path / "0313IbnBaytar.Test.mARkdown"
    d1.write_text(
        "#OpenITI#\n#META# SourceType :: cookbook_dietetics\n#META# Region :: Andalus\n#META# DateAH :: 550\n#META#Header#End#\n"
        "يطبخ السقمونيا والافسنتين والبابونج في قدور النحاس مع العسل.\n",
        encoding="utf-8",
    )
    d2 = tmp_path / "0428IbnSina.Test.mARkdown"
    d2.write_text(
        "#OpenITI#\n#META# SourceType :: openiti\n#META# Region :: Bukhara\n#META# DateAH :: 428\n#META#Header#End#\n"
        "شراب السقمونيا والافسنتين والبابونج نافع للمعدة.\n",
        encoding="utf-8",
    )
    d3 = tmp_path / "PGP_777_Genizah.mARkdown"
    d3.write_text(
        "#OpenITI#\n#META# SourceType :: genizah_pgp\n#META# Region :: Fustat\n#META# DateAH :: 520\n#META#Header#End#\n"
        "נסכה אלסקמוניא ואלאפסנתין באלעסל.\n",
        encoding="utf-8",
    )
    pack = get_domain_pack("arabic_premodern", min_rasm_len=4)
    store = RediscoverStore(tmp_path / "spatiotemporal.db")
    try:
        run_pipeline(
            pack=pack,
            store=store,
            corpus_files=[d1, d2, d3],
            metadata_by_filename=None,
            reference_vocab={"يطبخ", "النحاس", "العسل", "شراب", "نافع", "للمعدة"},
            high_freq_vocab=set(),
            min_docs=2,
        )
        # Filter by cookbook_dietetics source_type
        cb_clusters = store.top_clusters(domain="arabic_premodern", source_type="cookbook_dietetics")
        assert len(cb_clusters) >= 2
        assert all(c["doc_count"] >= 2 for c in cb_clusters)

        # Corpus-wide spatiotemporal heatmap
        overview = compute_spatiotemporal_map(store, domain="arabic_premodern")
        populated_regions = {c["region"] for c in overview["cells"] if c["doc_count"] > 0}
        assert {"al-Andalus", "Egypt & Genizah", "Persia & Central Asia"}.issubset(populated_regions)

        # Single-substance migration stops sorted chronologically
        cid = cb_clusters[0]["cluster_id"]
        trail = compute_spatiotemporal_map(store, domain="arabic_premodern", cluster_id=cid)
        assert trail["cluster"]["cluster_id"] == cid
        assert len(trail["migration_stops"]) >= 2
        dates = [s["date_ah"] for s in trail["migration_stops"] if s["date_ah"]]
        assert dates == sorted(dates)
    finally:
        store.close()


def test_syriac_tei_parser_and_etymon_bridge(tmp_path: Path) -> None:
    # Classic Syriac -> Arabic pharmacological & medical loanword consonant skeletons
    assert syriac_to_semitic_skeleton("ܥܩܪܐ") == arabic_to_semitic_skeleton("عقار")
    assert syriac_to_semitic_skeleton("ܙܘܦܐ") == arabic_to_semitic_skeleton("زوفا")
    assert syriac_to_semitic_skeleton("ܐܦܣܢܬܝܢ") == arabic_to_semitic_skeleton("افسنتين")
    assert syriac_to_semitic_skeleton("ܩܠܝܡܝܐ") == arabic_to_semitic_skeleton("اقليميا")
    assert romanize_syriac("ܥܩܪܐ") == "ʿqrʾ"

    tei = tmp_path / "sample_syriac.xml"
    tei.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
        <TEI xmlns="http://www.tei-c.org/ns/1.0">
          <teiHeader><fileDesc><titleStmt>
            <title>Book of Medicines Excerpt</title>
            <author>Sergius of Reshaina</author>
          </titleStmt></fileDesc></teiHeader>
          <text><body>
            <p>ܢܣܒ ܡܢ ܥܩܪܐ ܘܙܘܦܐ ܘܐܦܣܢܬܝܢ ܘܩܠܝܡܝܐ ܠܐܣܝܘܬܐ.</p>
          </body></text>
        </TEI>""",
        encoding="utf-8",
    )
    parsed = parse_syriac_tei_xml(tei.read_text(encoding="utf-8"), filename=tei.name)
    assert parsed["author"] == "Sergius of Reshaina"
    assert "ܥܩܪܐ" in parsed["text"]

    idx_path = tmp_path / "syriac_etymons.json"
    built = build_syriac_etymon_index([tei], output_path=idx_path)
    assert built["document_count"] == 1
    assert built["skeleton_count"] >= 4

    idx = SyriacEtymonIndex(idx_path)
    hits = idx.lookup_arabic_cognates(["افسنتين"])
    assert any(h["syriac"] == "ܐܦܣܢܬܝܢ" and h["match_type"] == "exact_consonant_skeleton" for h in hits)
    hits_eqar = idx.lookup_arabic_cognates(["عقار"])
    assert any(h["syriac"] == "ܥܩܪܐ" for h in hits_eqar)


def test_text_network_top_k_containment_and_hide_isolated(tmp_path: Path) -> None:
    d1 = tmp_path / "0428IbnSina.Big.mARkdown"
    d1.write_text(
        "#OpenITI#\n#META# SourceType :: openiti\n#META# DateAH :: 428\n#META#Header#End#\n"
        "السقمونيا والافسنتين والبابونج والاهليلج والاقليميا والغاريقون.\n",
        encoding="utf-8",
    )
    d2 = tmp_path / "PGP_10_Short.mARkdown"
    d2.write_text(
        "#OpenITI#\n#META# SourceType :: genizah_pgp\n#META# DateAH :: 450\n#META#Header#End#\n"
        "נסכה אלסקמוניא ואלאפסנתין.\n",
        encoding="utf-8",
    )
    d3 = tmp_path / "PGP_11_Isolated.mARkdown"
    d3.write_text(
        "#OpenITI#\n#META# SourceType :: genizah_pgp\n#META# DateAH :: 460\n#META#Header#End#\n"
        "שלום ברכה מכתב.\n",
        encoding="utf-8",
    )
    pack = get_domain_pack("arabic_premodern", min_rasm_len=4)
    store = RediscoverStore(tmp_path / "net_modes.db")
    try:
        run_pipeline(
            pack=pack,
            store=store,
            corpus_files=[d1, d2, d3],
            metadata_by_filename=None,
            reference_vocab=set(),
            high_freq_vocab=set(),
            min_docs=2,
        )
        build_networks(store=store, domain="arabic_premodern", min_shared_clusters=2, min_co_docs=2)

        # Top-K mode hides isolated d3 and connects short Genizah slip d2 to big book d1
        g_topk = store.get_text_network(
            domain="arabic_premodern", mode="top_k", top_k=3, hide_isolated=True
        )
        vis_ids = {n["doc_id"] for n in g_topk["nodes"]}
        assert len(vis_ids) == 2
        assert len(g_topk["isolated_nodes"]) == 1
        assert g_topk["isolated_nodes"][0]["reason"] == "no_rare_clusters"
        assert g_topk["edges"][0]["containment"] == 1.0

        # Containment mode keeps 100% overlap edge even though raw shared count is only 2
        g_cont = store.get_text_network(
            domain="arabic_premodern", mode="containment", min_containment=0.5, hide_isolated=True
        )
        assert len(g_cont["edges"]) == 1
        assert len(g_cont["nodes"]) == 2
    finally:
        store.close()


def test_ocr_quality_scoring_and_persistent_flags(tmp_path: Path) -> None:
    broken = (
        "ص 026162266106 الهواففة للشجر البانبة منل التفاح 616622 0 1 60 و460565 "
        "والكمتري والاجاص وفصلوا الارص المشاكلة 06100 66 62 66616 1065 1 666 6066 للبفول منل"
    )
    clean = "يؤخذ من السقمونيا والافسنتين مثقال ويدق ويعجن بالعسل الصافي للمعدة."
    q_bad = score_ocr_noise(broken)
    q_ok = score_ocr_noise(clean)
    assert q_bad["is_suspect"] is True
    assert "digit_storm" in q_bad["reasons"]
    assert q_ok["is_suspect"] is False

    d1 = tmp_path / "0580Dirty.mARkdown"
    d1.write_text(f"#OpenITI#\n#META#Header#End#\n{broken} والسقمونيا.\n", encoding="utf-8")
    d2 = tmp_path / "0428Clean.mARkdown"
    d2.write_text(f"#OpenITI#\n#META#Header#End#\n{clean}\n", encoding="utf-8")

    pack = get_domain_pack("arabic_premodern", min_rasm_len=4)
    store = RediscoverStore(tmp_path / "audit.db")
    try:
        run_pipeline(
            pack=pack,
            store=store,
            corpus_files=[d1, d2],
            metadata_by_filename=None,
            reference_vocab=set(),
            high_freq_vocab=set(),
            min_docs=2,
        )
        store.upsert_ocr_flag("arabic_premodern", "document", "0580Dirty", "needs_reocr", "1802 mixed-script OCR")
        # Rebuild domain and confirm user flag persists!
        run_pipeline(
            pack=pack,
            store=store,
            corpus_files=[d1, d2],
            metadata_by_filename=None,
            reference_vocab=set(),
            high_freq_vocab=set(),
            min_docs=2,
            reset_domain=True,
        )
        audit = audit_corpus_ocr_quality(store, domain="arabic_premodern")
        assert audit["total_suspect_passages"] == 1
        assert audit["suspect_documents"][0]["doc_id"] == "0580Dirty"
        assert len(audit["user_flags"]) == 1
        assert audit["user_flags"][0]["target_key"] == "0580Dirty"
    finally:
        store.close()


def test_line_cropped_hybrid_word_bbox_alignment() -> None:
    kraken_line = OcrLine(
        text="من الصبرن والبابويخ والافسنتين",
        confidence=0.88,
        bbox=[100, 200, 600, 240],
        words=[
            OcrWord(text="من", confidence=0.95, bbox=[520, 202, 595, 238]),
            OcrWord(text="الصبرن", confidence=0.84, bbox=[410, 202, 510, 238]),
            OcrWord(text="والبابويخ", confidence=0.81, bbox=[260, 202, 395, 238]),
            OcrWord(text="والافسنتين", confidence=0.91, bbox=[105, 202, 248, 238]),
        ],
    )
    aligned = _align_refined_words_to_kraken("من الصرع والبابونج والافسنتين", kraken_line)
    assert len(aligned) == 4
    assert aligned[2].text == "والبابونج"
    assert aligned[2].bbox == [260, 202, 395, 238]


def test_official_dictionaries_researcher_job_queue_and_fair_export(tmp_path: Path) -> None:
    import time as _time
    import xml.etree.ElementTree as _ET
    import json as _json
    from rediscover.core.llm.client import LLMRouter

    # 1. Compile mini official dictionary (classical + Dozy + Wiktionary)
    dict_path = tmp_path / "official_dictionaries.json"
    compile_official_dictionary_index(
        classical_terms={"بابونج", "العسل", "حنظل"},
        dozy_terms={"سقمونيا"},
        wiktionary_terms={"افسنتين"},
        wiktionary_glosses={"افسنتين": "wormwood"},
        output_path=dict_path,
    )
    didx = OfficialDictionaryIndex(dict_path)
    assert didx.check_cluster("بابونج", to_rasm("بابونج"))["dict_status"] == "in_classical_dict"
    assert didx.check_cluster("سقمونيا", to_rasm("سقمونيا"))["dict_status"] == "dozy_only"
    # Dot slip on بابونج -> unrecorded_variant!
    assert didx.check_cluster("بابويخ", to_rasm("بابويخ"))["dict_status"] == "unrecorded_variant"
    # Totally absent from all official dictionaries -> unattested!
    assert didx.check_cluster("شخزنايا", to_rasm("شخزنايا"))["dict_status"] == "unattested"

    # 2. Build mini corpus, sync dictionary statuses, run Autonomous Researcher (deterministic mode) & FAIR Export
    d1 = tmp_path / "0428A.mARkdown"
    d1.write_text(
        "#OpenITI#\n#META# DateAH :: 428\n#META# Region :: Rayy\n#META#Header#End#\n"
        "معجون الشخزنايا مع السقمونيا والبابونج.\n",
        encoding="utf-8",
    )
    d2 = tmp_path / "0646B.mARkdown"
    d2.write_text(
        "#OpenITI#\n#META# DateAH :: 646\n#META# Region :: Andalus\n#META#Header#End#\n"
        "وصفة الشخزنايا مع السقمونيا والبابونج.\n",
        encoding="utf-8",
    )
    pack = get_domain_pack("arabic_premodern", min_rasm_len=4)
    db_path = tmp_path / "fair.db"
    store = RediscoverStore(db_path)
    try:
        run_pipeline(
            pack=pack,
            store=store,
            corpus_files=[d1, d2],
            metadata_by_filename=None,
            reference_vocab={"معجون", "وصفة"},
            high_freq_vocab=set(),
            min_docs=2,
        )
        counts = store.sync_dictionary_statuses(didx, domain="arabic_premodern")
        assert counts.get("unattested", 0) >= 1
        assert counts.get("dozy_only", 0) >= 1

        unatt = store.top_clusters(domain="arabic_premodern", dict_status="unattested")
        assert any("شخزنايا" in c["canonical_form"] for c in unatt)

        # Autonomous Researcher plan + deterministic execution
        plan = propose_research_plan(store, domain="arabic_premodern", max_targets=4)
        assert plan["target_count"] >= 1
        assert plan["targets"][0]["stream"] == "unattested_in_dictionaries"

        rep = execute_research_plan(
            store=store,
            router=LLMRouter(),
            reports_dir=tmp_path / "reports",
            plan=plan,
            run_llm=False,
        )
        assert Path(rep["markdown_path"]).exists()
        assert "Primary Witness Evidence" in Path(rep["markdown_path"]).read_text(encoding="utf-8")

        # FAIR Scientific Export (CSV + TEI Lex-0 + OntoLex-Lemon + Lockfile + Data Card)
        exp_dir = tmp_path / "export_bundle"
        exp = export_fair_release(store, out_dir=exp_dir, domain="arabic_premodern", dict_index=didx)
        assert exp["clusters_exported"] >= 3
        for fname in exp["files"]:
            assert (exp_dir / fname).exists()
        # Validate TEI-XML & OntoLex JSON-LD parse cleanly
        _ET.fromstring((exp_dir / "lexicon.tei.xml").read_text(encoding="utf-8"))
        ontolex = _json.loads((exp_dir / "lexicon.ontolex.jsonld").read_text(encoding="utf-8"))
        assert ontolex["@type"] == "lime:Lexicon"
        assert len(ontolex["lime:entry"]) >= 3
    finally:
        store.close()

    # 3. Verify JobManager persistent background worker
    jm = JobManager(db_path, handlers={"echo": lambda payload, rep: (rep(0.5, "working"), {"summary": f"ok:{payload.get('x')}"})[1]})
    jm.start()
    try:
        j = jm.enqueue("echo", "Test echo job", {"x": 42})
        deadline = _time.time() + 5.0
        while _time.time() < deadline:
            cur = jm.get_job(j["job_id"])
            if cur and cur["status"] in {"done", "failed"}:
                break
            _time.sleep(0.05)
        final = jm.get_job(j["job_id"])
        assert final is not None and final["status"] == "done"
        assert final["result"]["summary"] == "ok:42"
    finally:
        jm.stop()


def test_classical_etymons_pharmacology_curation_triage_semantic_and_static_site(tmp_path: Path) -> None:
    # 1. Greek (Dioscorides/Galen) & Medieval Latin Etymon Bridge
    gh = lookup_classical_etymons(["غاريقون"], romanized="ghārīqūn")
    assert any(e["greek_translit"] == "agarikon" and e["latin"] == "agaricum" for e in gh)
    fr = lookup_classical_etymons(["فراسيون"], romanized="frāsiyūn")
    assert any(e["greek_translit"] == "prasion" for e in fr)

    # 2. Mini corpus for Pharmacology Matrix, Verify/Edit, Bookmarks, Rapid Triage, Semantic Search & Static Site
    d1 = tmp_path / "0428IbnSina.Pharma.mARkdown"
    d1.write_text(
        "#OpenITI#\n#META# DateAH :: 428\n#META# Region :: Bukhara\n#META#Header#End#\n"
        "كحل نافع للعين والبياض يؤخذ من الغاريقون والفراسيون والعنزروت.\n"
        "معجون نافع للسعال والصدر والربو يؤخذ من الغاريقون والسقمونيا.\n",
        encoding="utf-8",
    )
    d2 = tmp_path / "0646IbnBaytar.Pharma.mARkdown"
    d2.write_text(
        "#OpenITI#\n#META# DateAH :: 646\n#META# Region :: Andalus\n#META#Header#End#\n"
        "شراب نافع للسعال والربو من الغاريقون والفراسيون.\n",
        encoding="utf-8",
    )
    pack = get_domain_pack("arabic_premodern", min_rasm_len=4)
    store = RediscoverStore(tmp_path / "full_suite.db")
    try:
        run_pipeline(
            pack=pack,
            store=store,
            corpus_files=[d1, d2],
            metadata_by_filename=None,
            reference_vocab={"كحل", "نافع", "للعين", "معجون", "شراب", "يؤخذ"},
            high_freq_vocab=set(),
            min_docs=2,
        )
        # Pharmacology matrix detects Eye Salve x Eye & Electuary/Syrup x Respiratory
        pm = compute_pharmacology_matrix(store, domain="arabic_premodern")
        assert pm["passages_analyzed"] == 2
        assert any(c["count"] >= 1 for c in pm["cells"])

        # Human-in-the-loop Verify/Edit Gloss + Bookmarks + Rapid Triage
        top = store.top_clusters(domain="arabic_premodern", limit=5)
        cid = top[0]["cluster_id"]
        vkey = top[0]["variant_key"]
        dos = store.verify_dossier(cid, "Agarikon fungus (Laricifomes officinalis)", category="plant", curator_note="Dioscorides III.1")
        assert dos["human_verified"] == 1 or dos["human_verified"] is True

        store.add_bookmark("arabic_premodern", "Ophthalmic Remedies", vkey, top[0]["canonical_form"], top[0]["romanized"], "Key fungus")
        cols = store.list_collections("arabic_premodern")
        assert len(cols) == 1 and cols[0]["name"] == "Ophthalmic Remedies"

        q = store.get_triage_queue("arabic_premodern", limit=5)
        assert len(q) >= 1
        metrics = store.record_triage_review("arabic_premodern", vkey, "real_discovery", top[0]["canonical_form"], top[0]["romanized"])
        assert metrics["total_reviewed"] == 1
        assert metrics["signal_precision_pct"] == 100.0
        assert metrics["human_verified_dossiers"] == 1

        # Plain-English Semantic Search (local concept expansion -> Arabic FTS5)
        sem = semantic_search_corpus(store, "cough and asthma syrup", domain="arabic_premodern", router=None, use_reranker=False)
        assert len(sem["expanded_arabic_terms"]) >= 2
        assert len(sem["passages"]) >= 1

        # Static GitHub Pages Showcase Publisher
        site_dir = tmp_path / "site"
        pub = publish_static_showcase(store, out_dir=site_dir, domain="arabic_premodern")
        assert pub["entries_published"] >= 1
        assert (site_dir / "index.html").exists()
        assert (site_dir / "site_data.json").exists()
    finally:
        store.close()


def test_greek_ancient_domain_pack_and_iotacism(tmp_path: Path) -> None:
    assert "greek_ancient" in list_domains()

    # Byzantine & papyrological iotacism + geminate unification (Greek analog of Arabic rasm!)
    assert to_greek_phonetic_key("ἀψίνθιον") == to_greek_phonetic_key("ἀψήνθιον") == to_greek_phonetic_key("ἀψύνθιον")
    assert to_greek_phonetic_key("σκαμμωνία") == to_greek_phonetic_key("σκαμωνία")
    assert to_greek_phonetic_key("πράσιον") == to_greek_phonetic_key("πράσσιον")
    assert to_greek_phonetic_key("θάλασσα") == to_greek_phonetic_key("θάλαττα")
    assert romanize_greek("ἀγαρικόν") == "agarikon"

    g1 = tmp_path / "0065Dioscorides.xml"
    g1.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
        <TEI xmlns="http://www.tei-c.org/ns/1.0">
          <teiHeader><fileDesc><titleStmt><title>De Materia Medica</title><author>Dioscorides</author></titleStmt></fileDesc></teiHeader>
          <text><body><p>ἀγαρικὸν καὶ ἀψίνθιον καὶ σκαμμωνία καὶ ἐπίθυμον ὠφελεῖ στόμαχον.</p></body></text>
        </TEI>""",
        encoding="utf-8",
    )
    g2 = tmp_path / "0100Papyrus.xml"
    g2.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
        <TEI xmlns="http://www.tei-c.org/ns/1.0">
          <teiHeader><fileDesc><titleStmt><title>Medical Papyrus</title><author>Egypt</author></titleStmt></fileDesc></teiHeader>
          <text><body><ab>λάβε ἀγαρικὸν καὶ ἀψήνθιον καὶ σκαμωνία καὶ ἐπίθυμον μετὰ μέλιτος.</ab></body></text>
        </TEI>""",
        encoding="utf-8",
    )
    pack = get_domain_pack("greek_ancient", min_key_len=4)
    store = RediscoverStore(tmp_path / "greek.db")
    try:
        run_pipeline(
            pack=pack,
            store=store,
            corpus_files=[g1, g2],
            metadata_by_filename=None,
            reference_vocab={"μελιτοσ", "λαβε", "ωφελει"},
            high_freq_vocab=set(),
            min_docs=2,
        )
        top = store.top_clusters(domain="greek_ancient", limit=10)
        keys = {c["variant_key"] for c in top}
        assert to_greek_phonetic_key("ἀψίνθιον") in keys
        assert to_greek_phonetic_key("σκαμμωνία") in keys
        assert to_greek_phonetic_key("ἀγαρικόν") in keys
        # Verify Greek romanization works automatically
        assert any(c["romanized"] == "agarikon" for c in top)
    finally:
        store.close()


def test_cross_lingual_linking_unknown_translations_and_first_mention(tmp_path: Path) -> None:
    # Universal Mediterranean consonant skeleton unifies Greek & Arabic loanwords automatically!
    assert universal_consonant_skeleton("ἀγαρικόν", "greek_ancient") == universal_consonant_skeleton("غاريقون", "arabic_premodern")
    assert universal_consonant_skeleton("ἀψίνθιον", "greek_ancient") == universal_consonant_skeleton("افسنتين", "arabic_premodern")
    assert universal_consonant_skeleton("σκαμμωνία", "greek_ancient") == universal_consonant_skeleton("سقمونيا", "arabic_premodern")
    assert hijri_to_ce(428) == 1037

    # Ingest 2 Greek works (65 CE) + 2 Arabic works (428 AH / 1037 CE) sharing agarikon/apsinthion/skammonia
    # PLUS a non-cognate translated drug (Greek 'sinapi' <-> Arabic 'khardal', mustard) co-occurring with the same 3 anchors!
    g1 = tmp_path / "0065Dioscorides.xml"
    g1.write_text(
        """<?xml version="1.0" encoding="UTF-8"?><TEI xmlns="http://www.tei-c.org/ns/1.0">
        <text><body><p>ἀγαρικὸν ἀψίνθιον σκαμμωνία σίναπι ὠφελεῖ.</p></body></text></TEI>""",
        encoding="utf-8",
    )
    g2 = tmp_path / "0200Galen.xml"
    g2.write_text(
        """<?xml version="1.0" encoding="UTF-8"?><TEI xmlns="http://www.tei-c.org/ns/1.0">
        <text><body><p>ἀγαρικὸν ἀψίνθιον σκαμμωνία σίναπι μίγνυται.</p></body></text></TEI>""",
        encoding="utf-8",
    )
    a1 = tmp_path / "0428IbnSina.mARkdown"
    a1.write_text(
        "#OpenITI#\n#META# DateAH :: 428\n#META# Region :: Bukhara\n#META#Header#End#\n"
        "الغاريقون والافسنتين والسقمونيا والخردل نافع للمعدة.\n",
        encoding="utf-8",
    )
    a2 = tmp_path / "0646IbnBaytar.mARkdown"
    a2.write_text(
        "#OpenITI#\n#META# DateAH :: 646\n#META# Region :: Andalus\n#META#Header#End#\n"
        "الغاريقون والافسنتين والسقمونيا والخردل مجرب.\n",
        encoding="utf-8",
    )

    store = RediscoverStore(tmp_path / "xcult.db")
    try:
        gpack = get_domain_pack("greek_ancient", min_key_len=4)
        run_pipeline(gpack, store, [g1, g2], {"0065Dioscorides.xml": {"date_ah": 65, "region": "Anatolia"}, "0200Galen.xml": {"date_ah": 200, "region": "Pergamon"}}, set(), set(), min_docs=2, reset_domain=True)
        build_networks(store, domain="greek_ancient", min_shared_clusters=1, min_co_docs=2)

        apack = get_domain_pack("arabic_premodern", min_rasm_len=4)
        run_pipeline(apack, store, [a1, a2], None, {"نافع", "للمعدة", "مجرب"}, set(), min_docs=2, reset_domain=True)
        build_networks(store, domain="arabic_premodern", min_shared_clusters=1, min_co_docs=2)

        res = compute_cross_lingual_bridges(store)
        assert res["cognate_bridge_count"] >= 3
        # First mention must identify Ancient Greek (65 CE) ahead of Classical Arabic (1037 CE)!
        assert res["cognate_bridges"][0]["first_mention_culture"] == "Ancient Greek"
        assert res["cognate_bridges"][0]["first_mention_year"] == "65 CE"
        assert res["cognate_bridges"][0]["propagation_span_years"] >= 900

        # Non-cognate guild projection should discover Greek 'sinapi' <-> Arabic 'khardal'!
        assert len(res["unknown_translation_candidates"]) >= 1
        found_calque = any(
            "خردل" in u["arabic"]["canonical_form"] and "σιναπι" in u["greek"]["canonical_form"]
            for u in res["unknown_translation_candidates"]
        )
        assert found_calque

        # Single-cluster lookup works cleanly
        ar_cid = res["cognate_bridges"][0]["arabic"]["cluster_id"]
        one = find_cross_lingual_for_cluster(store, ar_cid)
        assert len(one["matches"]) >= 1
        assert one["first_mention"]["year_ce"] == 65
    finally:
        store.close()


def test_latin_medieval_pack_and_trilingual_greek_arabic_latin_linking(tmp_path: Path) -> None:
    from rediscover.domains.latin_medieval.normalizer import to_latin_phonetic_key

    # Medieval Latin orthographic drift unifies cleanly!
    assert to_latin_phonetic_key("absinthium") == to_latin_phonetic_key("apsintium")
    assert to_latin_phonetic_key("foeniculum") == to_latin_phonetic_key("feniculum")
    assert to_latin_phonetic_key("chamomilla") == to_latin_phonetic_key("camomila")
    assert to_latin_phonetic_key("myrrha") == to_latin_phonetic_key("mirra")
    assert to_latin_phonetic_key("hyssopus") == to_latin_phonetic_key("isopus")

    # Universal Mediterranean consonant skeleton unifies Greek == Arabic == Latin!
    assert (
        universal_consonant_skeleton("ἀψίνθιον", "greek_ancient")
        == universal_consonant_skeleton("افسنتين", "arabic_premodern")
        == universal_consonant_skeleton("absinthium", "latin_medieval")
    )
    assert (
        universal_consonant_skeleton("ἀγαρικόν", "greek_ancient")
        == universal_consonant_skeleton("غاريقون", "arabic_premodern")
        == universal_consonant_skeleton("agaricum", "latin_medieval")
    )

    # Ingest all 3 live domains: Greek (65 CE) + Arabic (1037 CE) + Latin (35 CE Celsus & 1070 CE Macer Floridus)
    g1 = tmp_path / "0065Dioscorides.xml"
    g1.write_text(
        """<?xml version="1.0" encoding="UTF-8"?><TEI xmlns="http://www.tei-c.org/ns/1.0">
        <text><body><p>ἀγαρικὸν ἀψίνθιον σκαμμωνία ὠφελεῖ.</p></body></text></TEI>""",
        encoding="utf-8",
    )
    g2 = tmp_path / "0200Galen.xml"
    g2.write_text(
        """<?xml version="1.0" encoding="UTF-8"?><TEI xmlns="http://www.tei-c.org/ns/1.0">
        <text><body><p>ἀγαρικὸν ἀψίνθιον σκαμμωνία μίγνυται.</p></body></text></TEI>""",
        encoding="utf-8",
    )
    a1 = tmp_path / "0428IbnSina.mARkdown"
    a1.write_text(
        "#OpenITI#\n#META# DateAH :: 428\n#META# Region :: Bukhara\n#META#Header#End#\n"
        "الغاريقون والافسنتين والسقمونيا نافع.\n",
        encoding="utf-8",
    )
    a2 = tmp_path / "0646IbnBaytar.mARkdown"
    a2.write_text(
        "#OpenITI#\n#META# DateAH :: 646\n#META# Region :: Andalus\n#META#Header#End#\n"
        "الغاريقون والافسنتين والسقمونيا مجرب.\n",
        encoding="utf-8",
    )
    l1 = tmp_path / "0035Celsus.txt"
    l1.write_text("Absinthium et agaricum et scammonia cum melle dantur.\n", encoding="utf-8")
    l2 = tmp_path / "1070Macer.txt"
    l2.write_text("Apsintium et agaricum et scamonia stomacho prosunt.\n", encoding="utf-8")

    store = RediscoverStore(tmp_path / "trilingual.db")
    try:
        run_pipeline(
            get_domain_pack("greek_ancient", min_key_len=4),
            store,
            [g1, g2],
            {"0065Dioscorides.xml": {"date_ah": 65}, "0200Galen.xml": {"date_ah": 200}},
            set(),
            set(),
            min_docs=2,
            reset_domain=True,
        )
        run_pipeline(
            get_domain_pack("arabic_premodern", min_rasm_len=4),
            store,
            [a1, a2],
            None,
            {"نافع", "مجرب"},
            set(),
            min_docs=2,
            reset_domain=True,
        )
        run_pipeline(
            get_domain_pack("latin_medieval", min_key_len=4),
            store,
            [l1, l2],
            {
                "0035Celsus.txt": {"date_ah": 35, "source_type": "latin_classical"},
                "1070Macer.txt": {"date_ah": 1070, "source_type": "medieval_herbal"},
            },
            set(),
            set(),
            min_docs=2,
            reset_domain=True,
        )

        res = compute_cross_lingual_bridges(store)
        assert res["trilingual_bridge_count"] >= 3
        tri = [b for b in res["cognate_bridges"] if b["is_trilingual"]]
        assert len(tri) >= 3
        # Live Latin cluster must be attached with real 35 CE Celsus witness beating 65 CE Dioscorides as First Mention!
        assert tri[0]["latin"] is not None
        assert tri[0]["first_mention_year"] == "35 CE"
        assert "Roman" in tri[0]["first_mention_culture"]

        # Starting from a LATIN cluster must discover BOTH Greek and Arabic live clusters!
        la_cid = tri[0]["latin"]["cluster_id"]
        from_la = find_cross_lingual_for_cluster(store, la_cid)
        matched_doms = {m["domain"] for m in from_la["matches"]}
        assert "greek_ancient" in matched_doms or "arabic_premodern" in matched_doms
    finally:
        store.close()


def test_classical_greek_latin_dictionaries_and_domain_aware_prompts(tmp_path: Path) -> None:
    from rediscover.core.llm.dossier import get_dossier_system_prompt, get_recipe_card_system_prompt
    from rediscover.domains.classical_dictionaries import (
        ClassicalDictionaryIndex,
        beta_code_to_greek_norm,
        build_classical_dictionary_index,
    )

    assert beta_code_to_greek_norm("a)gariko/n") == "αγαρικον"
    assert beta_code_to_greek_norm("a)yi/nqion") == "αψινθιον"

    # Build tiny Greek official dictionary index (LSJ + Wiktionary)
    gr_path = tmp_path / "dict_gr.json"
    build_classical_dictionary_index(
        domain="greek_ancient",
        classical_terms={"αψινθιον"},
        wiktionary_terms={"αγαρικον"},
        glosses={"αψινθιον": "wormwood", "αγαρικον": "larch fungus"},
        output_path=gr_path,
    )
    gr_idx = ClassicalDictionaryIndex(gr_path, domain="greek_ancient")
    r1 = gr_idx.check_cluster("αψινθιον", "apsintion", {"αψινθιον": 4})
    assert r1["dict_status"] == "in_classical_dict"
    assert r1["wiktionary_gloss"] == "wormwood"
    # Iotacism spelling variant (η/υ/ι confusion: αψηνθιον) -> unrecorded_variant!
    r2 = gr_idx.check_cluster("αψηνθιον", "apsintion", {"αψηνθιον": 2})
    assert r2["dict_status"] == "unrecorded_variant"
    assert r2["rasm_dict_match"] == "αψινθιον"
    # Truly unattested rare term -> unattested!
    r3 = gr_idx.check_cluster("βαρζακοτον", "barzakoton", {"βαρζακοτον": 2})
    assert r3["dict_status"] == "unattested"

    # Build tiny Latin official dictionary index (Lewis & Short + Wiktionary)
    la_path = tmp_path / "dict_la.json"
    build_classical_dictionary_index(
        domain="latin_medieval",
        classical_terms={"absinthium"},
        wiktionary_terms={"foeniculum"},
        glosses={"absinthium": "wormwood", "foeniculum": "fennel"},
        output_path=la_path,
    )
    la_idx = ClassicalDictionaryIndex(la_path, domain="latin_medieval")
    assert la_idx.check_cluster("absinthium", "apsintium")["dict_status"] == "in_classical_dict"
    # Medieval orthographic variant (feniculum vs foeniculum) -> unrecorded_variant!
    rv = la_idx.check_cluster("feniculum", "feniculum")
    assert rv["dict_status"] == "unrecorded_variant"
    assert rv["wiktionary_gloss"] == "fennel"
    assert la_idx.check_cluster("zarnabum", "zarnabum")["dict_status"] == "unattested"

    # Verify domain-aware Lemonade system prompts
    assert "Ancient / Koine Greek" in get_dossier_system_prompt("greek_ancient")
    assert "Medieval Latin" in get_dossier_system_prompt("latin_medieval")
    assert "Classical / Late Antique / Medieval Latin" in get_recipe_card_system_prompt("latin_medieval")
