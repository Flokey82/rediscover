from pathlib import Path

from rediscover.core.llm.client import extract_json_object
from rediscover.core.network import build_networks
from rediscover.core.pipeline import run_pipeline
from rediscover.core.reuse import classify_cluster_attestation
from rediscover.core.store import RediscoverStore
from rediscover.domains.arabic_premodern.openiti import parse_openiti_file
from rediscover.domains.arabic_premodern.pack import ArabicPremodernPack
from rediscover.domains.arabic_premodern.rasm import (
    detect_fused_known_words,
    is_known_arabic,
    levenshtein_is_one,
    normalize_arabic,
    romanize_arabic,
    strip_safe_clitics,
    to_rasm,
)
from rediscover.ui.server import create_app


def test_positional_rasm_groups_tashif_and_preserves_finals() -> None:
    # Classic dot-shift variant on an unfamiliar drug name: افسنتين vs اقسنتين vs افسبيين
    r1 = to_rasm("افسنتين")
    r2 = to_rasm("اقسنتين")
    r3 = to_rasm("افسبتين")
    assert r1 is not None
    assert r1 == r2 == r3
    assert r1.endswith("ں")

    # Positional rasm distinguishes final ن (ں) from final ي (ى) and final ب (ٮ)
    assert to_rasm("سقمونين") != to_rasm("سقمونيا")
    assert to_rasm("سقمونين") != to_rasm("سقمونيب")

    # Short words (< min_len) are excluded to prevent rasm collisions
    assert to_rasm("بيت", min_len=4) is None
    assert to_rasm("نبت", min_len=4) is None


def test_conservative_clitic_handling_preserves_loanwords() -> None:
    vocab = {"زنجبيل", "حراره", "كبد", "معني"}
    assert is_known_arabic(normalize_arabic("وبالزنجبيل"), vocab)
    assert is_known_arabic(normalize_arabic("حرارته"), vocab)
    assert is_known_arabic(normalize_arabic("للكبد"), vocab)
    assert is_known_arabic(normalize_arabic("معناها"), vocab)

    # Foreign drug starting with ف (فرفيون / euphorbium) must NOT be stripped if رفيون isn't attested
    assert strip_safe_clitics("فرفيون", known_corpus_stems={"فرفيون"}) == "فرفيون"
    # Definite article + conjunction IS stripped safely
    assert strip_safe_clitics("وبالفرفيون", known_corpus_stems={"فرفيون"}) == "فرفيون"
    # Bare proclitic و IS stripped when bare stem is independently attested
    assert strip_safe_clitics("وفرفيون", known_corpus_stems={"فرفيون"}) == "فرفيون"


def test_levenshtein_one() -> None:
    assert levenshtein_is_one("زنجبيل", "زنجبيل")
    assert levenshtein_is_one("زنجبيل", "زنجيل")
    assert levenshtein_is_one("زنجبيل", "زنجبول")
    assert not levenshtein_is_one("زنجبيل", "افسنتين")


def test_reuse_classification() -> None:
    # Verbatim copied passage across two docs
    s_a = {"اخذ", "عسل", "مصفى", "يطبخ", "نار", "لينه", "ساعه", "يسقي", "مريض"}
    s_b = {"اخذ", "عسل", "مصفى", "يطبخ", "نار", "لينه", "ساعه", "يسقي"}
    _, _, kind_reuse = classify_cluster_attestation([("doc1", s_a), ("doc2", s_b)])
    assert kind_reuse == "verbatim_reuse"

    # Independent usage (medical remedy vs cookbook recipe)
    s_cook = {"لحم", "ضأن", "خل", "كراويه", "زعفران", "قدر", "طعام", "ملح"}
    _, _, kind_indep = classify_cluster_attestation([("doc1", s_a), ("doc2", s_cook)])
    assert kind_indep == "independent"


def test_end_to_end_openiti_pipeline(tmp_path: Path) -> None:
    doc1 = tmp_path / "0313Razi.Hawi.Shamela001.mARkdown"
    doc2 = tmp_path / "0646IbnBaytar.Jami.Shamela002.mARkdown"

    doc1.write_text(
        "#OpenITI#\n#META# Author :: al-Razi\n#META#Header#End#\n"
        "### | باب في الادوية\n"
        "يوخذ من السقمونيا والافسنتين وشيء من الخربق الابيض ويطبخ بالماء والعسل PageV01P010 .\n",
        encoding="utf-8",
    )
    doc2.write_text(
        "#OpenITI#\n#META# Author :: Ibn al-Baytar\n#META#Header#End#\n"
        "### | حرف الالف\n"
        "الاقسنتين نبات مر الطعم يستعمل مع لحم الضأن والخل في الطبخ القديم PageV02P044 .\n"
        "وفي بعض الكتب يسمى سقمونيا ولا يعرفه العامة.\n",
        encoding="utf-8",
    )

    parsed_doc, passages = parse_openiti_file(doc1)
    assert parsed_doc.date_ah == 313
    assert parsed_doc.author == "al-Razi"
    assert len(passages) == 1
    assert "PageV01P010" not in passages[0].raw_text

    # General vocab knows common words, NOT سقمونيا or افسنتين/اقسنتين
    ref_vocab = {"نبات", "الطعم", "يستعمل", "لحم", "الضأن", "الطبخ", "القديم", "الكتب", "العامه", "الابيض", "ادويه", "الادويه", "بعض"}
    pack = ArabicPremodernPack(min_rasm_len=4)
    store = RediscoverStore(tmp_path / "test.db")
    try:
        stats = run_pipeline(
            pack=pack,
            store=store,
            corpus_files=[doc1, doc2],
            metadata_by_filename=None,
            reference_vocab=ref_vocab,
            high_freq_vocab=ref_vocab,
            min_docs=2,
        )
        assert stats["documents"] == 2
        assert stats["clusters_clean"] >= 2

        top = store.top_clusters(limit=10, exclude_near_known=True)
        keys = {c["variant_key"]: c for c in top}
        # افسنتين (doc1) and اقسنتين (doc2) must merge into ONE rasm cluster!
        afsan_rasm = to_rasm("افسنتين")
        assert afsan_rasm in keys
        assert keys[afsan_rasm]["doc_count"] == 2
        assert set(keys[afsan_rasm]["variant_forms"].keys()) == {"افسنتين", "اقسنتين"}
        assert keys[afsan_rasm]["attestation_kind"] == "independent"

        # Phase 2: Build weighted networks & Leiden communities
        net = build_networks(store=store, min_shared_clusters=1, min_co_docs=2)
        assert net["doc_edges"] == 1
        assert net["guild_edges"] >= 1

        # Phase 2: Verify network queries & FastAPI route registration cleanly
        text_graph = store.get_text_network(min_shared=1)
        assert len(text_graph["nodes"]) == 2
        assert len(text_graph["edges"]) == 1
        clusters_api = store.top_clusters(limit=10)
        assert len(clusters_api) >= 2
        detail = store.cluster_detail(clusters_api[0]["cluster_id"])
        assert detail is not None
        assert len(detail["occurrences"]) >= 2

        app = create_app(db_path=tmp_path / "test.db")
        route_paths = {r.path for r in app.routes}
        assert "/api/stats" in route_paths
        assert "/api/graph/texts" in route_paths
        assert "/api/graph/guilds" in route_paths
        assert "/api/clusters/{cluster_id}" in route_paths
        assert "/api/search" in route_paths
    finally:
        store.close()


def test_editorial_persian_filter_and_fused_word_guard(tmp_path: Path) -> None:
    doc = tmp_path / "0440Biruni.Saydana.Test.mARkdown"
    doc.write_text(
        "#OpenITI#\n#META#Header#End#\n"
        "يوخذ من الافسنتين مثقال ويشرب بالماء الحار.\n"
        "اين نسخه خطى را دكتر ماكس مايرهوف در سال 1930 م. چاپ كرده است.\n"
        "ينظر تعاليق الدكتور مايرهوف ص 178 في ترجمته لشرح ابن ميمون (p. 42).\n",
        encoding="utf-8",
    )
    _, passages = parse_openiti_file(doc)
    combined = " ".join(p.raw_text for p in passages)
    assert "الافسنتين" in combined
    assert "مايرهوف" not in combined
    assert "دكتر" not in combined

    vocab = {"يكون", "ماء", "بماء", "يمكن", "عسل"}
    assert detect_fused_known_words("قديكون", vocab) == "قد+يكون"
    assert detect_fused_known_words("اوبماء", vocab) == "او+بماء"
    assert detect_fused_known_words("افسنتين", vocab) is None


def test_romanization_and_llm_json_parsing(tmp_path: Path) -> None:
    assert romanize_arabic("غاريقون") == "ghārīqūn"
    assert romanize_arabic("شجرينا") == "shjrīnā"
    assert romanize_arabic("افتيمون") == "aftīmūn"

    raw = '<think>reasoning...</think>\n```json\n{"english_gloss": "Agarikon fungus", "is_mystery": false}\n```'
    parsed = extract_json_object(raw)
    assert parsed["english_gloss"] == "Agarikon fungus"
    assert parsed["is_mystery"] is False

    # Verify dossier persistence & join onto cluster_detail
    store = RediscoverStore(tmp_path / "dos.db")
    try:
        from rediscover.core.models import ClusterRecord, DocumentRecord, OccurrenceRecord, PassageRecord

        doc = DocumentRecord(doc_id="d1", uri="d1", title="T1")
        pids = store.upsert_document(doc, [PassageRecord(seq_idx=0, raw_text="test")])
        store.insert_clusters_and_occurrences(
            [
                ClusterRecord(
                    domain="arabic_premodern",
                    variant_key="عارٮڡوں",
                    canonical_form="غاريقون",
                    variant_forms={"غاريقون": 2},
                    doc_count=2,
                    total_occurrences=2,
                    idf_score=1.5,
                )
            ],
            {
                "عارٮڡوں": [
                    OccurrenceRecord(
                        doc_id="d1",
                        passage_seq=0,
                        surface_form="غاريقون",
                        normalized_form="غاريقون",
                        variant_key="عارٮڡوں",
                        char_start=0,
                        char_end=4,
                        context_before="before",
                        context_after="after",
                    )
                ]
            },
            {("d1", 0): pids[0]},
        )
        cid = store.top_clusters(limit=1)[0]["cluster_id"]
        occ_id = store.cluster_detail(cid)["occurrences"][0]["occ_id"]
        store.upsert_dossier(
            {
                "cluster_id": cid,
                "model_used": "test-model",
                "english_gloss": "Agarikon medicinal fungus",
                "transliteration": "Ghārīqūn",
                "category": "plant",
                "summary": "Polypore fungus from Dioscorides.",
                "etymology_and_variants": "From Greek agarikon.",
                "confidence": "high",
                "is_mystery": False,
                "passage_translations": [{"occ_id": occ_id, "english": "Translated **agarikon**."}],
            }
        )
        detail = store.cluster_detail(cid)
        assert detail["dossier"]["english_gloss"] == "Agarikon medicinal fungus"
        assert detail["occurrences"][0]["english_translation"] == "Translated **agarikon**."
    finally:
        store.close()
