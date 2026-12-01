"""Tests for scientific rigor safeguards: PGP translation filtering, Hebrew code-switching,
Arabic/Greek/Latin morphological dictionary matching, botanical cross-lingual vetoes,
and manuscript OCR image preprocessing + CER/Rasm-CER metrics.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from rediscover.core.cross_lingual import gloss_compatible
from rediscover.domains.arabic_premodern.dictionaries import (
    OfficialDictionaryIndex,
    compile_official_dictionary_index,
)
from rediscover.domains.arabic_premodern.judeo_arabic import (
    is_known_hebrew_word,
    is_likely_translation_text,
)
from rediscover.domains.classical_dictionaries import (
    ClassicalDictionaryIndex,
    build_classical_dictionary_index,
)
from rediscover.ocr.benchmark import compute_ocr_metrics
from rediscover.ocr.preprocess import (
    PREPROCESS_RECIPES,
    apply_preprocess_recipe,
    project_page_bboxes_to_original,
    score_ocr_page_unsupervised,
)
from rediscover.ocr.schema import OcrLine, OcrPage, OcrWord


def test_pgp_translation_detector_blocks_english_french_and_modern_hebrew() -> None:
    eng = "Recto\nIn Thy Name, oh Merciful! The purpose of these lines is to inform Your Honor, our Master may he Live for ever."
    fr = "#79, pp. 274-5 [Au nom de Dieu, le Clément,] le Miséricordieux. Que Ses bénédictions et Son salut soient sur notre seigneur."
    mod_heb = (
        "אני כותב לך, אדוני ורבי הנכבד, ייתן לך אלוהים אריכות ימים. "
        "כבר פירטתי לך, אדוני, את החשבון שהשאיר אצלי אדוני אבו עלי הכהן, אקווה שקראת אותו."
    )
    genuine_ja = (
        "בשמך רחמ\nוצל כתאב חצרה מולאי אלשיך אלגליל אטאל אללה בקאה פי אגל אלדוא "
        "אלדי דכרתה מן אלאפסנתין ואלאהלילג ואלסכנגבין עלי אלרסם אלמערוף"
    )
    assert is_likely_translation_text(eng) is True
    assert is_likely_translation_text(fr) is True
    assert is_likely_translation_text(mod_heb) is True
    assert is_likely_translation_text(genuine_ja) is False


def test_hebrew_code_switching_vs_judeo_arabic_drugs() -> None:
    assert is_known_hebrew_word("הכהן") is True
    assert is_known_hebrew_word("רבינו") is True
    assert is_known_hebrew_word("ישראל") is True
    assert is_known_hebrew_word("שטרות") is True
    # Real Judaeo-Arabic drug words must NOT be mistaken for ordinary Hebrew
    assert is_known_hebrew_word("אלאפסנתין") is False
    assert is_known_hebrew_word("סקמוניא") is False


def test_arabic_morphological_enclitics_proper_names_and_hebrew_status(tmp_path: Path) -> None:
    dict_path = tmp_path / "ar_dict.json"
    compile_official_dictionary_index(
        classical_terms={"انضاج", "رطوبه", "رطوبات", "تجويف", "يلطف", "تفتيح", "ترطيب", "غضروف", "استفرغ", "متخلخل", "مستسقي"},
        dozy_terms=set(),
        wiktionary_terms={"عفوصه"},
        wiktionary_glosses={"رطوبه": "moisture"},
        output_path=dict_path,
    )
    idx = OfficialDictionaryIndex(dict_path)

    # Enclitic pronouns & inflections must resolve to in_classical_dict!
    for w in ("انضاجها", "رطوباتها", "تجويفها", "يلطفه", "تفتيحه", "ترطيبه", "غضروفيه", "يستفرغه", "متخلخلا", "مستسقين"):
        res = idx.check_cluster(w, "dummy")
        assert res["dict_status"] == "in_classical_dict", f"{w} failed: {res}"

    # Hippocrates must be recognized as classical proper name, NOT unattested!
    hip = idx.check_cluster("بقراط", "ٮڡراط")
    assert hip["dict_status"] == "in_classical_dict"
    assert "Hippocrates" in hip["wiktionary_gloss"]

    # Genizah Hebrew & Aramaic legal formulas must be tagged hebrew_known, NOT Arabic unattested!
    for h_ar, h_orig in (("هكهن", "הכהן"), ("معكشيو", "מעכשיו"), ("دكتيب", "דכתיב"), ("مرينو", "מרינו")):
        heb = idx.check_cluster(h_ar, h_ar, variant_forms={h_orig: 10})
        assert heb["dict_status"] == "hebrew_known", f"Genizah Hebrew/Aramaic {h_ar} failed: {heb}"

    # Classical Greek treatise/author names & Form X stems
    ep = idx.check_cluster("ابيذيميا", "اٮىذىمىا")
    assert ep["dict_status"] == "in_classical_dict"

    # Genuinely unattested rare drug stays unattested
    rare = idx.check_cluster("زرقنباش", "ررڡٮٮاس")
    assert rare["dict_status"] == "unattested"


def test_greek_and_latin_lemmatization_and_ocr_artifact_guard(tmp_path: Path) -> None:
    from rediscover.domains.classical_dictionaries import parse_morpheus_greek_lemmata

    # Verify Perseus Morpheus TSV parser maps Beta Code inflections -> normalized Greek lemmas
    m_tsv = tmp_path / "morpheus.txt"
    m_tsv.write_text(
        "metabai/nw\t1\tmetaba/s (aor part)\tmetabh=nai (aor inf)\tmetaba/ntes (aor part)\n"
        "stafi/s\t2\tstafi/dos (fem gen sg)\n"
        "prw/ios\t3\tprwiaite/ron (comp)\n",
        encoding="utf-8",
    )
    mmap = parse_morpheus_greek_lemmata(m_tsv)
    assert mmap["μεταβασ"] == "μεταβαινω"
    assert mmap["μεταβηναι"] == "μεταβαινω"
    assert mmap["σταφιδοσ"] == "σταφισ"

    gr_path = tmp_path / "gr.json"
    build_classical_dictionary_index(
        "greek_ancient",
        {"περισσωμα", "θερμασια", "προλεγω", "εναντιοσ", "φυω", "ξηροτησ", "εκφυσισ", "ψαυω", "απεργαζομαι", "παραγιγνομαι", "διοριζω", "ελαιον", "ογκια", "μικροτησ", "ναρδοσταχυσ", "σηπεδων", "παρακειμαι", "οθονιον", "υγροσ", "πρωιοσ"},
        set(),
        {"περισσωμα": "residue, excrement", "θερμασια": "heat", "ξηροτησ": "dryness"},
        output_path=gr_path,
    )
    gidx = ClassicalDictionaryIndex(gr_path, "greek_ancient")
    for gw in (
        "περιττωματων",
        "περιττωματα",
        "θερμασιασ",
        "θερμασιαν",
        "προειρημενα",
        "ταναντια",
        "πεφυκοτα",
        "ξηροτητα",
        "ξηροτητοσ",
        "εκφυσιν",
        "ψαυειν",
        "απεργαζεται",
        "παραγινεται",
        "διωρισται",
        "τουλαιον",
        "ουγκιασ",
        "σμικροτητα",
        "ναρδοσταχυοσ",
        "σηπεδονοσ",
        "παρακειται",
        "οθονιω",
        "υγροτεραν",
        "πρωιαιτερον",
    ):
        res = gidx.check_cluster(gw, gw)
        assert res["dict_status"] == "in_classical_dict", f"Greek {gw} failed: {res}"

    la_path = tmp_path / "la.json"
    build_classical_dictionary_index(
        "latin_medieval",
        {"semipes", "circinatio", "condyloma", "vomitio", "alvus", "dysentericus", "illino", "illitus", "commixtio", "minus"},
        set(),
        {"semipes": "half a foot", "condyloma": "knuckle/swelling"},
        output_path=la_path,
    )
    lidx = ClassicalDictionaryIndex(la_path, "latin_medieval")
    for lw in ("semipedem", "circinationis", "condylomata", "vomitiones", "alvom", "dysintericis", "inlita", "inlitum", "conmixtione", "minusue"):
        res = lidx.check_cluster(lw, lw)
        assert res["dict_status"] == "in_classical_dict", f"Latin {lw} failed: {res}"
    assert lidx.check_cluster("nbsp", "nbsp")["dict_status"] == "ocr_artifact"

    # 19th-c. OCR artifact 'terrain' (for 'terram') must be caught explicitly
    art = lidx.check_cluster("terrain", "terain")
    assert art["dict_status"] == "ocr_artifact"


def test_botanical_veto_prevents_false_cross_lingual_conflations() -> None:
    assert gloss_compatible("Black cumin (Nigella sativa)", "cuminum cumin") is False
    assert gloss_compatible("Horned poppy juice (Glaucium corniculatum)", "papaveris poppy") is False
    assert gloss_compatible("Pitch / pine tar (pissa)", "pineis pine nut") is False
    assert gloss_compatible("Rock parsley (Petroselinum)", "apio celery") is False
    # True matches still pass
    assert gloss_compatible("Wormwood (Artemisia absinthium)", "wormwood") is True
    assert gloss_compatible("Sweet marjoram (Origanum majorana)", "marjoram") is True


def test_ocr_preprocessing_recipes_bbox_projection_and_metrics(tmp_path: Path) -> None:
    # Synthesize a stained parchment fragment inside a dark studio border
    img = np.full((360, 460, 3), (22, 22, 24), dtype=np.uint8)
    # Warm yellowed parchment patch in the center with a dark water stain + ink-like lines
    img[60:300, 80:380] = (155, 200, 220)  # BGR warm tan
    cv2.circle(img, (180, 180), 45, (110, 145, 175), -1)  # yellow-brown stain
    for y in range(95, 265, 32):
        cv2.line(img, (110, y), (340, y), (35, 38, 42), 3)
    src = tmp_path / "fragment.png"
    cv2.imwrite(str(src), img)

    for rec in PREPROCESS_RECIPES:
        out = tmp_path / f"out_{rec}.png"
        prep = apply_preprocess_recipe(src, out, recipe=rec)
        assert out.exists() and out.stat().st_size > 200
        if rec != "raw":
            # Foreground crop should strip the dark border
            assert prep.crop_x0 > 20 and prep.crop_y0 > 20

    # Verify bbox back-projection maps cropped coords back to original frame
    prep = apply_preprocess_recipe(src, tmp_path / "p.png", recipe="bg_div_red_clahe")
    page = OcrPage(
        page_num=1,
        image_path=str(prep.image_path),
        text="افسنتين سقمونيا بابونج",
        engine="kraken_wsl",
        confidence=0.88,
        lines=[
            OcrLine(
                text="افسنتين سقمونيا بابونج",
                confidence=0.88,
                bbox=[10, 20, 100, 45],
                words=[OcrWord(text="افسنتين", confidence=0.9, bbox=[10, 20, 40, 45])],
            )
        ],
    )
    project_page_bboxes_to_original(page, prep, src)
    assert page.lines[0].bbox[0] == 10 + prep.crop_x0
    assert page.lines[0].words[0].bbox[1] == 20 + prep.crop_y0
    assert score_ocr_page_unsupervised(page, script="arabic") > 0.5

    # Verify Rasm-CER tolerates dot slips (افسنتين vs اقسنتين -> Rasm-CER == 0.0!)
    m = compute_ocr_metrics("اقسنتين وبابويخ", "افسنتين وبابونج", script="arabic")
    assert m["cer"] > 0.0
    assert m["rasm_cer"] == 0.0
    assert m["rasm_token_recall"] == 1.0


def test_agentic_researcher_disk_space_and_fetch_guards(tmp_path: Path) -> None:
    from rediscover.core.agentic_researcher import AgenticResearcher
    from rediscover.core.llm.client import LLMRouter
    from rediscover.core.store import RediscoverStore

    store = RediscoverStore(tmp_path / "t.db", enable_vault=False)
    try:
        router = LLMRouter()
        # 1. Impossible disk floor (999,999 GB) must block fetch_and_ocr_iiif even when allow_fetch=True
        agent_low_disk = AgenticResearcher(
            store=store,
            router=router,
            data_root=tmp_path,
            allow_fetch=True,
            min_free_gb=999_999.0,
        )
        budget = agent_low_disk.check_disk_budget()
        assert budget["ok"] is False
        assert "Low disk space" in budget["reason"]
        res = agent_low_disk._exec_tool("fetch_and_ocr_iiif", {"manifest_url": "https://example.org/manifest.json"})
        assert res.get("blocked") is True
        assert "Disk/fetch safety guard" in res.get("reason", "")

        # 2. Per-run fetch budget = 0 must also block downloads
        agent_cap = AgenticResearcher(
            store=store,
            router=router,
            data_root=tmp_path,
            allow_fetch=True,
            min_free_gb=1.0,
            max_fetches_per_run=0,
        )
        res2 = agent_cap._exec_tool("fetch_and_ocr_iiif", {"manifest_url": "https://example.org/manifest.json"})
        assert res2.get("blocked") is True
        assert "fetch budget" in res2.get("reason", "")
    finally:
        store.close()


def test_hypothesis_memory_corpus_gaps_and_skeptic_gate(tmp_path: Path) -> None:
    import json
    from dataclasses import dataclass

    from rediscover.core.agentic_researcher import AgenticResearcher, find_corpus_gaps
    from rediscover.core.llm.client import LLMRouter, extract_json_object
    from rediscover.core.researcher import list_research_reports
    from rediscover.core.store import RediscoverStore
    from rediscover.ui.server import create_app

    # Ensure real LLMRouter exposes both methods + heavyweight 'agent' role preference!
    from rediscover.core.llm.client import ROLE_PREFERENCES

    real_rt = LLMRouter()
    assert hasattr(real_rt, "chat_messages") and hasattr(real_rt, "chat_json")
    assert ROLE_PREFERENCES["agent"][0] in {"Qwen3.6-27B-MTP-GGUF", "Gemma-4-31B-it-MTP-GGUF"}

    class _FakeRouter:
        def __init__(self, replies: list[str]) -> None:
            self._replies = list(replies)

        def pick_best_model(self, role: str = "dossier", requested: str | None = None) -> str:
            return requested or "fake-local-model"

        def chat_messages(self, **_kwargs) -> tuple[str, str]:
            return self._replies.pop(0), "fake-local-model"

        def chat_json(self, **_kwargs) -> tuple[dict, str]:
            return extract_json_object(self._replies.pop(0)), "fake-local-model"

    db_path = tmp_path / "db" / "rediscover.db"
    store = RediscoverStore(db_path)
    try:
        # 1. Corpus-Gap Planner & external catalog lookup
        gaps = find_corpus_gaps(store, domain="arabic_premodern", limit=5)
        assert "catalog_summary" in gaps and len(gaps["catalog_summary"]) >= 5

        # 2. Scientist + Skeptic end-to-end loop: Skeptic DEBUNKS an overstated lead -> status must be 'refuted'
        fake_router = _FakeRouter(
            [
                json.dumps(
                    {
                        "thought": "Check external catalogs for missing 4th-8th c. bridges.",
                        "tool": "query_external_catalogs",
                        "args": {"gap_type": "late_antique_bridge"},
                    }
                ),
                json.dumps(
                    {
                        "thought": "Ready to submit draft.",
                        "tool": "finish_report",
                        "args": {
                            "title": "Test Claim: Melanthion equals Cuminum",
                            "verdict": "cross_cultural_link",
                            "primary_term": {"variant_key": "سوىر", "canonical_form": "شونيز", "romanized": "shuniz"},
                            "executive_summary": "Claims Nigella sativa is identical to Cuminum cyminum.",
                            "primary_evidence": ["0313Razi: mentions shuniz"],
                            "working_hypotheses": ["Shuniz is cumin."],
                            "recommended_sources_to_pull": [],
                            "open_questions_for_domain_expert": ["Verify botanical family."],
                        },
                    }
                ),
                # Skeptic Philologist pass debunks the botanical conflation!
                json.dumps(
                    {
                        "overall_verdict": "debunked",
                        "recommended_hypothesis_status": "supported",  # intentionally contradictory -> hard gate must force 'refuted'!
                        "summary": "Botanical conflation: Nigella sativa (black seed) is NOT Cuminum cyminum (true cumin).",
                        "challenges": [{"check": "botanical", "severity": "high", "detail": "Different botanical families."}],
                        "surviving_leads": [],
                        "debunked_claims": ["Shuniz is cumin."],
                    }
                ),
            ]
        )
        reports_dir = tmp_path / "db" / "research_reports"
        agent = AgenticResearcher(
            store=store,
            router=fake_router,  # type: ignore[arg-type]
            data_root=tmp_path / "db",
            enable_skeptic=True,
            auto_save_hypothesis=True,
        )
        res = agent.run(goal="Test botanical bridge", domain="arabic_premodern", max_steps=4, reports_dir=reports_dir)
        assert res["skeptic_review"]["overall_verdict"] == "debunked"
        assert res["skeptic_review"]["recommended_hypothesis_status"] == "refuted"
        assert res["hypothesis"]["status"] == "refuted"
        assert Path(res["md_path"]).exists()
        assert "Skeptic Philologist Critique" in Path(res["md_path"]).read_text(encoding="utf-8")

        # 3. list_research_reports surfaces agent_*.json alongside plan_*.json
        reps = list_research_reports(reports_dir)
        assert len(reps) == 1 and reps[0]["kind"] == "agentic" and reps[0]["skeptic_verdict"] == "debunked"

        # 4. Hypothesis memory survives full DB deletion via CurationVault!
        hyp_id = res["hypothesis"]["hyp_id"]
        assert store.hypothesis_stats()["refuted"] == 1
        store.update_hypothesis_status(hyp_id, "needs_expert", note="Check with botanist", human_verified=True)
        store.close()

        for suf in ("", "-wal", "-shm"):
            p = Path(str(db_path) + suf)
            if p.exists():
                p.unlink()

        store2 = RediscoverStore(db_path)
        try:
            store2.restore_curation()
            hyps = store2.list_hypotheses()
            assert len(hyps) == 1
            assert hyps[0]["hyp_id"] == hyp_id
            assert hyps[0]["status"] == "needs_expert"
            assert hyps[0]["human_verified"] is True

            # 5. Verify new FastAPI endpoints are registered cleanly
            app = create_app(db_path=db_path)
            paths = {r.path for r in app.routes}
            assert "/api/agent/disk" in paths
            assert "/api/agent/corpus-gaps" in paths
            assert "/api/agent/run" in paths
            assert "/api/hypotheses" in paths
            assert "/api/hypotheses/{hyp_id}/status" in paths
        finally:
            store2.close()
    finally:
        try:
            store.close()
        except Exception:
            pass


def test_epidoc_greek_parser_and_dclp_medical_filter(tmp_path: Path) -> None:
    from rediscover.domains.greek_ancient.fetcher import _inspect_dclp_medical_xml
    from rediscover.domains.greek_ancient.normalizer import parse_greek_tei_file

    med_xml = tmp_path / "59150.xml"
    med_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader>
    <fileDesc>
      <titleStmt><title>P. Oxy. 2 234</title></titleStmt>
      <publicationStmt>
        <idno type="dclp">59150</idno>
        <idno type="TM">59150</idno>
      </publicationStmt>
      <sourceDesc>
        <msDesc>
          <history>
            <origin>
              <origDate notBefore="0350" notAfter="0450">350 - 450</origDate>
              <origPlace>Found: Oxyrhynchos (Egypt); written: Egypt</origPlace>
            </origin>
          </history>
        </msDesc>
      </sourceDesc>
    </fileDesc>
    <profileDesc>
      <textClass>
        <keywords>
          <term>prose</term>
          <term>medicine</term>
          <term type="overview">Medical prescription for eye salve</term>
        </keywords>
      </textClass>
    </profileDesc>
  </teiHeader>
  <text>
    <body>
      <div type="edition" xml:lang="grc">
        <ab>
          <lb n="1"/><supplied reason="lost">σπα</supplied>σμῶν θερα<lb n="2" break="no"/>πεύειν
          <choice><reg>κολλύριον</reg><orig>κολλούριν</orig></choice>
          <expan><abbr>δραχ</abbr><ex>μάς</ex></expan>
          <unclear>ὀπίου</unclear> κρόκου σμύρνης ἀλόης λιθάργυρος μέλιτος ὄξους
          <app><lem>ἐπιληπτικόν</lem><rdg>ἐπιληπτικούς</rdg></app>
          χαλαστικοῖς φάρμακον ξηρίον σκευασία <gap reason="lost" quantity="3"/>
          ἔμπλαστρον ἀρσενικοῦ στυπτηρίας λιβάνου πεπέρεως
        </ab>
      </div>
      <div type="apparatus"><p>Modern English apparatus note should not leak.</p></div>
    </body>
  </text>
</TEI>
""",
        encoding="utf-8",
    )

    doc, passages = parse_greek_tei_file(med_xml, metadata={"doc_id": "DCLP_59150"})
    assert doc.doc_id == "DCLP_59150"
    assert len(passages) == 1
    txt = passages[0].raw_text
    # Inline EpiDoc tags must join without breaking words!
    assert "σπασμῶν" in txt
    assert "θεραπεύειν" in txt
    assert "κολλύριον" in txt and "κολλούριν" not in txt
    assert "δραχμάς" in txt
    assert "ἐπιληπτικόν" in txt and "ἐπιληπτικούς" not in txt
    assert "Modern English apparatus" not in txt

    rec = _inspect_dclp_medical_xml(med_xml, min_greek_words=10)
    assert rec is not None
    assert rec["doc_id"] == "DCLP_59150"
    assert rec["date_ah"] == 400
    assert rec["source_type"] == "greek_papyrus"
    assert "Oxyrhynchos" in rec["region"]

    # Non-medical Christian amulet must be rejected
    amulet_xml = tmp_path / "62319.xml"
    amulet_xml.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<TEI xmlns="http://www.tei-c.org/ns/1.0">
  <teiHeader>
    <fileDesc><titleStmt><title>TM 62319</title></titleStmt></fileDesc>
    <profileDesc><textClass><keywords><term>magic</term><term>religion</term></keywords></textClass></profileDesc>
  </teiHeader>
  <text><body><div type="edition"><ab>κύριε βοήθει ἀμήν ἅγιος ἅγιος ἅγιος ψαλμὸς εὐαγγέλιον</ab></div></body></text>
</TEI>
""",
        encoding="utf-8",
    )
    assert _inspect_dclp_medical_xml(amulet_xml, min_greek_words=4) is None


def test_sanskrit_ayurveda_pack_conllu_and_cologne_dictionary(tmp_path: Path) -> None:
    from rediscover.domains.registry import get_domain_pack
    from rediscover.domains.sanskrit_ayurveda.dictionaries import (
        SanskritDictionaryIndex,
        build_sanskrit_dictionary_index,
        parse_cologne_csl_file,
    )
    from rediscover.domains.sanskrit_ayurveda.normalizer import (
        slp1_to_iast,
        to_sanskrit_phonetic_key,
    )

    assert slp1_to_iast("harItakI") == "harītakī"
    assert slp1_to_iast("aSvaganDA") == "aśvagandhā"
    assert slp1_to_iast("SilAjatu") == "śilājatu"

    # Prakrit / manuscript orthographic drift (v<->b, ś<->s, vowel length) must unify!
    assert to_sanskrit_phonetic_key("vibhītaka") == to_sanskrit_phonetic_key("bibhītaka")
    assert to_sanskrit_phonetic_key("śuṇṭhī") == to_sanskrit_phonetic_key("suṇṭhī")

    # DCS CoNLL-U parser must skip multi-word range rows & extract clean pre-sandhi-split lemmas
    conllu = tmp_path / "sample.conllu"
    conllu.write_text(
        "## text: Carakasaṃhitā\n"
        "# text = harītakī vibhītakāmalakī cūrṇam\n"
        "1\tharītakī\tharītakī\tNOUN\t_\t_\t_\t_\t_\t_\n"
        "2-3\tvibhītakāmalakī\t_\t_\t_\t_\t_\t_\t_\t_\n"
        "2\tvibhītaka\tvibhītaka\tNOUN\t_\tCase=Cpd\t_\t_\t_\t_\n"
        "3\tāmalakī\tāmalakī\tNOUN\t_\t_\t_\t_\t_\t_\n"
        "4\tcūrṇam\tcūrṇa\tNOUN\t_\t_\t_\t_\t_\t_\n\n",
        encoding="utf-8",
    )
    pack = get_domain_pack("sanskrit_ayurveda")
    doc, passages = pack.parse_file(conllu, metadata={"doc_id": "0100Caraka.Test", "date_ah": 100})
    assert doc.domain == "sanskrit_ayurveda"
    assert len(passages) == 1
    assert "harītakī" in passages[0].raw_text
    assert "vibhītaka" in passages[0].raw_text
    assert "āmalakī" in passages[0].raw_text
    assert "vibhītakāmalakī" not in passages[0].raw_text

    # Cologne CSL parser + SanskritDictionaryIndex
    csl = tmp_path / "mw.txt"
    csl.write_text(
        "<L>100<pc>1,1<k1>harItakI<k2>harItakI\n<s>harItakI</s> ¦ f. yellow myrobalan tree (Terminalia chebula).\n<LEND>\n"
        "<L>101<pc>1,1<k1>viBItaka<k2>viBItaka\n<s>viBItaka</s> ¦ m. Terminalia bellerica.\n<LEND>\n",
        encoding="utf-8",
    )
    terms, glosses = parse_cologne_csl_file(csl, extract_english=True)
    assert "harītakī" in terms and "vibhītaka" in terms
    assert "myrobalan" in glosses["harītakī"]

    idx_path = tmp_path / "skt_dict.json"
    build_sanskrit_dictionary_index(terms, glosses, output_path=idx_path)
    sidx = SanskritDictionaryIndex(idx_path)
    r_exact = sidx.check_cluster("harītakī", to_sanskrit_phonetic_key("harītakī") or "")
    assert r_exact["dict_status"] == "in_classical_dict"
    assert "myrobalan" in r_exact["wiktionary_gloss"]
    r_vb = sidx.check_cluster("bibhītaka", to_sanskrit_phonetic_key("bibhītaka") or "")
    assert r_vb["dict_status"] == "in_classical_dict"
    r_rare = sidx.check_cluster("zarkunbāśa", to_sanskrit_phonetic_key("zarkunbāśa") or "")
    assert r_rare["dict_status"] == "unattested"


def test_bloodletting_cupping_and_leeching_procedures_avoid_homographs() -> None:
    from rediscover.core.pharmacology import DOSAGE_FORMS
    from rediscover.core.procedures import BASE_MATERIALS, OPERATION_RULES, _strip_diacritics

    op_map = dict(OPERATION_RULES)
    mat_map = {m[0]: m[2] for m in BASE_MATERIALS}

    # Positive matches across Arabic, Greek, Latin
    assert op_map["BLOODLET_LEECH"]["arabic_premodern"].search("ينفعه إرسال العلق على الصدغين وبالحجامة وبالفصد")
    assert mat_map["leeches"]["arabic_premodern"].search("يخرج ما هو وراء ذلك بالعلق والثالث بالفصد")
    gr_op = _strip_diacritics(op_map["BLOODLET_LEECH"]["greek_ancient"].pattern)
    gr_mat = _strip_diacritics(mat_map["leeches"]["greek_ancient"].pattern)
    import re as _re

    assert _re.search(gr_op, _strip_diacritics("φλεβοτομία καὶ βδέλλας ἐπιθετέον"), _re.I)
    assert _re.search(gr_mat, _strip_diacritics("βδέλλας ἐπιθετέον"), _re.I)
    assert op_map["BLOODLET_LEECH"]["latin_medieval"].search("hirudines et sanguisugae adhibendae sunt")
    assert mat_map["leeches"]["latin_medieval"].search("sanguisugae impositae")

    # Homograph safety: Arabic colocynth (العلقم) / treasure (العلق النفيس) and Greek bdellium resin (βδέλλιον)
    assert not mat_map["leeches"]["arabic_premodern"].search("الحنظل والعلقم وأشباهها")
    assert not mat_map["leeches"]["arabic_premodern"].search("المتاع العلق النفيس")
    assert not _re.search(gr_mat, _strip_diacritics("βδέλλιον καὶ σμύρνα"), _re.I)
    assert not _re.search(gr_op, _strip_diacritics("βδέλλιον καὶ σμύρνα"), _re.I)

    # Pharmacology matrix includes the new Bloodletting, Cupping & Leeching form
    bloodlet_form = [f for f in DOSAGE_FORMS if "Leeching" in f[0]]
    assert len(bloodlet_form) == 1
    assert bloodlet_form[0][2].search("بفصد والحجامة على القفا أو إرسال العلق")


def test_full_auto_batch_selectors_and_timeline_enrichment(tmp_path: Path) -> None:
    from rediscover.core.memory import compute_batch_staleness
    from rediscover.core.store import RediscoverStore
    from rediscover.ui.server import create_app

    db_path = tmp_path / "batch_timeline.db"
    store = RediscoverStore(db_path)
    try:
        with store.conn:
            store.conn.execute(
                "INSERT INTO documents (doc_id, uri, domain, title, author, date_ah, region, source_type) "
                "VALUES ('doc1', 'dcs:Rasarnava', 'sanskrit_ayurveda', 'Rasarnava', 'Anon', 1100, 'India', 'dcs_rasasastra')"
            )
            store.conn.execute(
                "INSERT INTO clusters (domain, variant_key, canonical_form, variant_forms_json, total_occurrences, doc_count, idf_score, attestation_kind, near_known_flag, dict_status) "
                "VALUES ('sanskrit_ayurveda', 'taptakhalva', 'taptakhalva', '{\"taptakhalva\": 5}', 5, 3, 2.5, 'independent', 0, 'unattested')"
            )
            store.conn.execute(
                "INSERT INTO clusters (domain, variant_key, canonical_form, variant_forms_json, total_occurrences, doc_count, idf_score, attestation_kind, near_known_flag, dict_status) "
                "VALUES ('sanskrit_ayurveda', 'garbhayantra', 'garbhayantra', '{\"garbhayantra\": 4}', 4, 2, 2.8, 'independent', 0, 'unattested')"
            )
            store.conn.execute(
                "INSERT INTO clusters (domain, variant_key, canonical_form, variant_forms_json, total_occurrences, doc_count, idf_score, attestation_kind, near_known_flag, dict_status) "
                "VALUES ('sanskrit_ayurveda', 'hamsapaka', 'haṃsapāka', '{\"haṃsapāka\": 3}', 3, 2, 2.9, 'transmission', 0, 'unattested')"
            )
        cids = [
            int(r["cluster_id"])
            for r in store.conn.execute("SELECT cluster_id FROM clusters ORDER BY cluster_id ASC").fetchall()
        ]
        # Analyze cluster 2 with Model-A (mystery, low conf, unverified) and cluster 3 with Model-B (mystery, verified)
        store.upsert_dossier(
            {
                "cluster_id": cids[1],
                "model_used": "Model-A",
                "english_gloss": "womb apparatus",
                "transliteration": "garbhayantra",
                "category": "process_technique",
                "summary": "Alchemical vessel.",
                "confidence": "low",
                "is_mystery": True,
                "evidence_snapshot": {"doc_count": 1, "total_occurrences": 1, "source_types": {}, "explicit_synonym_count": 0, "xling_bridge_count": 0, "dict_status": "unchecked"},
            }
        )
        store.upsert_dossier(
            {
                "cluster_id": cids[2],
                "model_used": "Model-B",
                "english_gloss": "swan-heat apparatus",
                "transliteration": "haṃsapāka",
                "category": "process_technique",
                "summary": "Gentle alchemical heating.",
                "confidence": "high",
                "is_mystery": True,
            }
        )
        store.verify_dossier(cids[2], "swan-heat apparatus", human_verified=True)
        store.add_bookmark("sanskrit_ayurveda", "Alchemy Gear", "garbhayantra", "garbhayantra", "garbhayantra")
        store.record_triage_review("sanskrit_ayurveda", "garbhayantra", "true_mystery", "garbhayantra", "garbhayantra")
        store.save_cluster_note("sanskrit_ayurveda", "garbhayantra", "Check Rasaratnasamuccaya", "garbhayantra", "garbhayantra")
        store.log_activity("sanskrit_ayurveda", "garbhayantra", "analyzed", "garbhayantra", "garbhayantra", "womb apparatus")

        # 1. Full-auto unanalyzed finds only cluster 1
        unana = store.select_clusters_for_auto_batch(mode="unanalyzed", domain="sanskrit_ayurveda", dict_status="unattested", limit=None)
        assert [r["cluster_id"] for r in unana] == [cids[0]]

        # 2. Full-auto cohort re-research for mysteries on Model-B skips Model-B & human-verified
        coh = store.select_clusters_for_auto_batch(
            mode="reanalyze_cohort",
            domain="sanskrit_ayurveda",
            scope="mysteries",
            target_model="Model-B",
            only_different_model=True,
            skip_human_verified=True,
            limit=None,
        )
        assert [r["cluster_id"] for r in coh] == [cids[1]]

        # 3. Activity Timeline returns confidence, mystery, model, tags, collections, triage, note
        acts = store.list_activity(domain="sanskrit_ayurveda", event_type="analyzed", limit=10)
        assert len(acts) == 1
        a0 = acts[0]
        assert a0["confidence"] == "low"
        assert a0["is_mystery"] is True
        assert a0["model_used"] == "Model-A"
        assert a0["category"] == "process_technique"
        assert a0["dict_status"] == "unattested"
        assert a0["attestation_kind"] == "independent"
        assert a0["collections"] == ["Alchemy Gear"]
        assert a0["triage_verdict"] == "true_mystery"
        assert a0["has_note"] is True

        # 4. Staleness with limit=None returns ALL stale items with enriched metadata
        stale = compute_batch_staleness(store, domain="sanskrit_ayurveda", limit=None)
        assert stale["stale_count"] >= 1
        s0 = next(x for x in stale["items"] if x["cluster_id"] == cids[1])
        assert s0["confidence"] == "low"
        assert s0["model_used"] == "Model-A"
        assert s0["collections"] == ["Alchemy Gear"]

        # 5. FastAPI /api/batch/preview endpoint registered
        app = create_app(db_path=db_path)
        assert "/api/batch/preview" in {r.path for r in app.routes}

        # 6. Robust JSON extraction handles trailing commas and truncated dossier tails on retry
        from rediscover.core.llm.client import extract_json_object

        parsed_tc = extract_json_object('{"english_gloss": "Erasistrateans", "is_mystery": false,}')
        assert parsed_tc["english_gloss"] == "Erasistrateans"
        trunc = (
            '{"english_gloss": "Erasistrateans — followers of Erasistratus", '
            '"transliteration": "erasistrateioi", "category": "person_source", '
            '"summary": "Medical school following Erasistratus.", '
            '"passage_translations": [{"occ_id": 1, "english": "Galen criticizes the Erasistrateans for'
        )
        salvaged = extract_json_object(trunc, allow_truncated_salvage=True)
        assert salvaged["english_gloss"].startswith("Erasistrateans")
        assert salvaged["category"] == "person_source"
    finally:
        store.close()


def test_recipe_evolution_skeptic_and_llm_procedure_extractor(tmp_path: Path) -> None:
    from rediscover.core.procedures import (
        analyze_procedure_family_evolution,
        build_procedure_index,
        extract_structured_procedures,
    )
    from rediscover.core.store import RediscoverStore
    from rediscover.ui.server import create_app

    db_path = tmp_path / "proc_skeptic_llm.db"
    store = RediscoverStore(db_path)
    try:
        with store.conn:
            for did, title, yr, disc in (
                ("doc_a", "Aqrabadhin I", 950, "medicine"),
                ("doc_b", "Aqrabadhin II", 1100, "medicine"),
                ("doc_c", "Kitab al-Tabikh", 1226, "cooking"),
            ):
                store.conn.execute(
                    "INSERT INTO documents (doc_id, uri, domain, title, author, date_ah, date_ce, region, source_type, discipline) "
                    "VALUES (?, ?, 'arabic_premodern', ?, 'Anon', ?, ?, 'Baghdad', 'openiti', ?)",
                    (did, f"uri:{did}", title, yr - 600, yr, disc),
                )
            # Three passages sharing honey + vinegar + salt + boil + grind so clustering groups them
            p_texts = [
                ("doc_a", 1, "صفة دواء ينفع للعين يؤخذ عسل وخل وملح وكحل ويطبخ على نار ويسحق جيدا ويطلى به درهم"),
                ("doc_b", 1, "صفة مرهم ينفع للعين يؤخذ عسل وخل وملح وكحل وزعفران يطبخ على نار ويدق ويطلى به مثقال"),
                ("doc_c", 1, "صفة طبيخ اللحم يؤخذ لحم وعسل وخل وملح وفلفل يطبخ على نار حتى ينضج ويؤكل درهم"),
            ]
            for did, sq, txt in p_texts:
                store.conn.execute(
                    "INSERT INTO passages (doc_id, seq_idx, raw_text) VALUES (?, ?, ?)",
                    (did, sq, txt),
                )

        idx = build_procedure_index(store, domain="arabic_premodern", force=True)
        assert idx["family_count"] >= 1
        fam = idx["families"][0]
        pids = [v["proc_id"] for v in fam["variants"]]
        outlier_pid = next((p for p in pids if p.startswith("doc_c:")), pids[-1])
        core_pids = [p for p in pids if p != outlier_pid]

        class _FakeProcRouter:
            def __init__(self, responses: list[dict]) -> None:
                self._resps = list(responses)

            def chat_json(self, **kwargs):
                return self._resps.pop(0), "Fake-Heavy-31B"

        # 1. Evolution Synthesis + Adversarial Skeptic audit flags doc_c as unrelated culinary lump
        fake_router = _FakeProcRouter(
            [
                {
                    "family_title": "Honey-Vinegar Eye Salve",
                    "archetype_purpose": "Ophthalmic ointment",
                    "core_backbone": ["honey", "vinegar", "salt"],
                    "evolution_narrative": "Evolved from simple salve to saffron-enriched variant.",
                    "key_modifications": [],
                    "historical_drivers": "Regional spice availability.",
                },
                {
                    "coherence_verdict": "coherent",  # intentionally contradictory -> hard guard must downgrade to mixed_family!
                    "coherence_score": 0.65,
                    "summary": "doc_c is a meat stew lumped in because it shares honey, vinegar, and salt.",
                    "true_core_proc_ids": core_pids,
                    "flagged_outliers": [
                        {
                            "proc_id": outlier_pid,
                            "witness": "Kitab al-Tabikh (1226 CE)",
                            "flag_type": "unrelated_recipe",
                            "severity": "high",
                            "reason": "Culinary meat stew, unrelated to the ophthalmic eye salves.",
                            "suggested_verdict": "unrelated_lump",
                        }
                    ],
                    "suggested_subgroups": [
                        {"label": "Eye Salve", "proc_ids": core_pids, "purpose": "Ophthalmic ointment"},
                        {"label": "Sweet-Sour Meat Stew", "proc_ids": [outlier_pid], "purpose": "Culinary dish"},
                    ],
                    "evolution_critique": "Only doc_a -> doc_b is a valid lineage.",
                },
            ]
        )
        ev_out = analyze_procedure_family_evolution(
            store=store,
            router=fake_router,
            domain="arabic_premodern",
            family_id=fam["family_id"],
            include_skeptic=True,
        )
        sk = ev_out["skeptic"]
        assert sk is not None
        assert sk["coherence_verdict"] == "mixed_family"
        assert sk["outlier_count"] == 1
        assert sk["flagged_outliers"][0]["proc_id"] == outlier_pid
        assert sk["flagged_outliers"][0]["suggested_verdict"] == "unrelated_lump"
        assert len(sk["suggested_subgroups"]) == 2

        # 2. LLM Structured Multi-Procedure Extractor + SQLite persistence + non-recipe rejection
        ext_router = _FakeProcRouter(
            [
                {
                    "has_procedure": True,
                    "passage_kind": "alchemical_process",
                    "procedures": [
                        {
                            "title": "Sublimation of Mercury in Garbhayantra",
                            "original_name": "garbhayantra svedana",
                            "category": "alchemical_procedure",
                            "preparation_type": "sublimation",
                            "ingredients": [
                                {"name": "mercury", "original_term": "pārada", "quantity": "1", "unit": "part", "role": "active", "preparation_note": "purified"},
                                {"name": "sulfur", "original_term": "gandhaka", "quantity": "1", "unit": "part", "role": "reagent", "preparation_note": "powdered"},
                            ],
                            "apparatus_and_tools": ["garbhayantra", "clay lute"],
                            "operations": ["GRIND", "DISTILL_SUBLIME"],
                            "method_steps": ["Grind mercury and sulfur together.", "Seal inside garbhayantra and heat gently."],
                            "application_or_dosage": "Used as alchemical base",
                            "indications_or_purpose": ["mercury fixation"],
                            "authority_cited": "Rasārṇava",
                            "cautions_and_tests": "Keep heat steady so vessel does not crack",
                            "confidence": "high",
                        }
                    ],
                },
                {
                    "has_procedure": False,
                    "passage_kind": "theoretical_non_recipe",
                    "procedures": [],
                    "notes": "Philosophical discussion of doshas with no recipe.",
                },
            ]
        )
        ext1 = extract_structured_procedures(
            router=ext_router,
            text="pāradaṃ gandhakaṃ caiva garbhayantre nidhāpayet...",
            domain="sanskrit_ayurveda",
            doc_id="rasarnava",
            doc_title="Rasārṇava",
            seq_idx=4,
            store=store,
            persist=True,
        )
        assert ext1["has_procedure"] is True
        assert ext1["saved_count"] == 1
        assert ext1["procedures"][0]["apparatus_and_tools"] == ["garbhayantra", "clay lute"]

        lib = store.list_extracted_procedures(domain="sanskrit_ayurveda", q="garbhayantra")
        assert lib["total"] == 1
        assert lib["items"][0]["data"]["authority_cited"] == "Rasārṇava"

        ext2 = extract_structured_procedures(
            router=ext_router,
            text="tridoṣāḥ vāta pitta kapha...",
            domain="sanskrit_ayurveda",
            doc_id="caraka",
            seq_idx=2,
            store=store,
            persist=True,
        )
        assert ext2["has_procedure"] is False
        assert ext2["saved_count"] == 0

        assert store.delete_extracted_procedure("sanskrit_ayurveda", "rasarnava", 4, 0) is True
        assert store.list_extracted_procedures(domain="sanskrit_ayurveda")["total"] == 0

        # 3. Verify new FastAPI endpoints are registered
        app = create_app(db_path=db_path)
        paths = {r.path for r in app.routes}
        assert "/api/procedures/family/{family_id}/skeptic" in paths
        assert "/api/procedures/extract-llm" in paths
        assert "/api/procedures/extracted" in paths
    finally:
        store.close()


def test_scaling_upgrades_delta_vault_two_lane_jobs_and_sqlite_dicts(tmp_path: Path) -> None:
    import json
    from rediscover.core.dict_sqlite import compile_vocabs_to_sqlite
    from rediscover.core.jobs import JobManager, job_lane_for
    from rediscover.core.store import RediscoverStore
    from rediscover.domains.sanskrit_ayurveda.dictionaries import SanskritDictionaryIndex

    # 1. Delta CurationVault + stable corpus_signature across dossier writes
    db_path = tmp_path / "scale.db"
    store = RediscoverStore(db_path)
    try:
        with store.conn:
            store.conn.execute(
                "INSERT INTO clusters (domain, variant_key, canonical_form, variant_forms_json, total_occurrences, doc_count, idf_score, attestation_kind, near_known_flag, dict_status) "
                "VALUES ('greek_ancient', 'melanthion', 'μελανθιον', '{\"μελανθιον\": 3}', 3, 2, 2.5, 'independent', 0, 'unattested')"
            )
        cid = int(store.conn.execute("SELECT cluster_id FROM clusters").fetchone()[0])
        sig_before = store.corpus_signature("greek_ancient")
        store.upsert_dossier(
            {
                "cluster_id": cid,
                "model_used": "Test-Model",
                "english_gloss": "black cumin",
                "transliteration": "melanthion",
                "category": "plant",
                "summary": "Nigella sativa seed.",
            }
        )
        store.log_activity("greek_ancient", "melanthion", "analyzed", "μελανθιον", "melanthion", "black cumin")
        # Corpus signature must NOT churn when dossiers are written!
        assert store.corpus_signature("greek_ancient") == sig_before
        # Delta vault already mirrored the single dossier & activity WITHOUT needing full export yet
        assert store.vault is not None
        assert store.vault.stats()["dossiers"] == 1
        assert store.vault.stats()["activity_log"] == 1
    finally:
        store.close()
    # Clean close flushes debounced JSON export automatically
    assert (tmp_path / "curation" / "curation_export.json").exists()

    # 2. Two-lane JobManager: fast IO job runs even while LLM lane is busy
    assert job_lane_for("analyze_batch") == "llm"
    assert job_lane_for("dict_sync") == "io"
    assert job_lane_for("fair_export") == "io"

    import threading

    llm_started = threading.Event()
    llm_release = threading.Event()
    io_done = threading.Event()

    def _slow_llm(payload, report):
        llm_started.set()
        llm_release.wait(timeout=5.0)
        return {"summary": "llm done"}

    def _fast_io(payload, report):
        io_done.set()
        return {"summary": "io done"}

    jm = JobManager(db_path, handlers={"analyze_batch": _slow_llm, "dict_sync": _fast_io})
    jm.start()
    try:
        jm.enqueue("analyze_batch", "Slow LLM", {})
        assert llm_started.wait(timeout=3.0)
        jm.enqueue("dict_sync", "Fast IO", {})
        # IO lane completes immediately without waiting for LLM lane!
        assert io_done.wait(timeout=3.0)
    finally:
        llm_release.set()
        jm.stop()

    # 3. Zero-RAM SQLite dictionary store compiles JSON and matches identically
    vdir = tmp_path / "vocabs"
    vdir.mkdir()
    sk_json = vdir / "official_dict_sanskrit.json"
    sk_json.write_text(
        json.dumps(
            {
                "domain": "sanskrit_ayurveda",
                "sources": [{"name": "Monier-Williams", "tier": "classical", "terms_indexed": 2}],
                "counts": {"classical": 2, "glosses": 1, "phonetic_keys": 1, "total_unique_terms": 2},
                "classical": ["harītaka", "triphalā"],
                "glosses": {"harītaka": "chebulic myrobalan"},
                "phonetic_samples": {"haritaka": "harītaka"},
            }
        ),
        encoding="utf-8",
    )
    comp = compile_vocabs_to_sqlite(vdir)
    assert (vdir / "dictionaries.sqlite").exists()
    assert comp["domains"]["sanskrit_ayurveda"]["classical"] == 2

    sidx = SanskritDictionaryIndex(sk_json)
    assert sidx.stats()["loaded"] is True
    from rediscover.domains.sanskrit_ayurveda.normalizer import to_sanskrit_phonetic_key

    res = sidx.check_cluster("harītakī", to_sanskrit_phonetic_key("harītakī") or "")
    assert res["dict_status"] == "in_classical_dict"
    assert "myrobalan" in res["wiktionary_gloss"]


def test_social_graph_gossip_extractor_and_prosopography_skeptic(tmp_path: Path) -> None:
    from rediscover.social.extractor import (
        audit_actor_prosopography,
        build_signed_social_graph,
        extract_letter_social_graph,
    )
    from rediscover.social.router import create_social_app
    from rediscover.social.store import SocialStore

    sdb = tmp_path / "social.db"
    st = SocialStore(sdb)
    try:
        st.upsert_letter(
            {
                "letter_id": "test:1",
                "archive": "cairo_genizah_letters",
                "language": "Judaeo-Arabic",
                "title": "Merchant Complaint from Fustat",
                "origin_place": "Fustat",
                "dest_place": "Alexandria",
                "date_ce": 1055,
                "date_display": "1055 CE",
                "english_text": "Nahray writes to Yeshu'a warning him that Yusuf sold adulterated camphor and refuses to repay his debt.",
            }
        )
        # Same name 'Yusuf' 250 years later must NOT auto-merge into 1055 CE Yusuf!
        y_old = st.upsert_actor(archive="cairo_genizah_letters", name="Yusuf", date_ce=1055)
        y_later = st.upsert_actor(archive="cairo_genizah_letters", name="Yusuf", date_ce=1310)
        assert y_old != y_later

        class _FakeSocialRouter:
            def __init__(self, payloads: list[dict]) -> None:
                self._p = list(payloads)

            def chat_json(self, **kwargs):
                return self._p.pop(0), "Fake-Social-31B"

        fake = _FakeSocialRouter(
            [
                {
                    "english_translation": "Nahray writes to Yeshu'a warning that Yusuf sold adulterated camphor.",
                    "english_summary": "Nahray warns Yeshu'a about Yusuf's adulterated camphor and unpaid debt.",
                    "tone": "angry",
                    "topics": ["trade", "fraud", "debt", "gossip"],
                    "sender": {"name": "Nahray b. Nissim", "patronymic_or_role": "merchant in Fustat"},
                    "recipient": {"name": "Yeshu'a b. Isma'il", "patronymic_or_role": "merchant in Alexandria"},
                    "mentioned_people": [{"name": "Yusuf", "patronymic_or_role": "spice dealer", "role_in_letter": "rival"}],
                    "interactions": [
                        {
                            "src": "Nahray b. Nissim",
                            "dst": "Yeshu'a b. Isma'il",
                            "kind": "warns",
                            "sign": "positive",
                            "polarity": 0.6,
                            "topic": "trade",
                            "summary": "Nahray warns his trusted partner Yeshu'a.",
                            "quote": "Do not buy camphor from him.",
                            "confidence": "high",
                        },
                        {
                            "src": "Nahray b. Nissim",
                            "dst": "Yusuf",
                            "kind": "accuses",
                            "sign": "negative",
                            "polarity": -0.85,
                            "topic": "fraud",
                            "summary": "Nahray accuses Yusuf of selling adulterated camphor.",
                            "quote": "Yusuf sold adulterated camphor and refuses to repay.",
                            "confidence": "high",
                        },
                    ],
                    "opinions": [
                        {
                            "speaker": "Nahray b. Nissim",
                            "audience": "Yeshu'a b. Isma'il",
                            "target": "Yusuf",
                            "polarity": -0.85,
                            "stance": "accusation",
                            "topic": "fraud",
                            "claim": "Yusuf adulterates camphor and dodges debts.",
                            "quote": "Yusuf sold adulterated camphor and refuses to repay his debt.",
                            "is_gossip": True,
                            "confidence": "high",
                        }
                    ],
                },
                {
                    "verdict": "coherent",
                    "risk_score": 0.1,
                    "summary": "All mentions consistently refer to Yusuf the spice dealer in 1055 CE Fustat.",
                    "suspected_identities": [],
                },
            ]
        )

        ext = extract_letter_social_graph(st, fake, "test:1")
        assert ext["interactions_extracted"] == 2
        assert ext["opinions_extracted"] == 1

        graph = build_signed_social_graph(st, archive="cairo_genizah_letters")
        assert len(graph["nodes"]) >= 3
        assert any(e["channel"] == "gossip" for e in graph["edges"])
        assert any(e["sign"] == "negative" for e in graph["edges"])

        ops = st.list_opinions(archive="cairo_genizah_letters", gossip_only=True)
        assert len(ops) == 1
        assert ops[0]["target_name"] == "Yusuf"
        assert ops[0]["polarity"] < -0.5

        audit = audit_actor_prosopography(st, fake, y_old)
        assert audit["verdict"] == "coherent"

        app = create_social_app(social_db_path=sdb)
        paths = {r.path for r in app.routes}
        assert "/social" in paths
        assert "/api/social/graph" in paths
        assert "/api/social/opinions" in paths
        assert "/api/social/actors/{actor_id}/skeptic" in paths
    finally:
        st.close()
