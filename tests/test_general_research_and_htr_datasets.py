"""Tests for Option 1 (General-Purpose Lenses & Protocols), Option 3 (Unified HTR Dataset Pipeline),
and Option 4 (Research Playbooks, Skeptic Rubrics & Expanded Agentic Tools).
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from PIL import Image

from rediscover.core.agentic_researcher import AgenticResearcher
from rediscover.core.disciplines import infer_document_discipline, list_disciplines
from rediscover.core.lenses import build_explorer_schema, get_research_lens, list_research_lenses
from rediscover.core.llm.dossier import get_dossier_system_prompt, get_recipe_card_system_prompt
from rediscover.core.models import DocumentRecord, PassageRecord
from rediscover.core.procedures import (
    PROCEDURE_CATEGORIES,
    _classify_procedure_category,
    extract_structured_procedures,
    get_structured_procedure_extraction_prompt,
)
from rediscover.core.research_playbooks import (
    build_agent_system_prompt,
    build_skeptic_system_prompt,
    list_external_source_catalog,
    list_research_playbooks,
)
from rediscover.core.store import RediscoverStore
from rediscover.ocr.datasets.converters import (
    convert_alto_to_page,
    convert_cvat_to_page,
    convert_line_pairs_to_page,
    normalize_gt_text,
    scrub_macos_junk,
)
from rediscover.ocr.datasets.preflight import render_preflight_markdown, run_preflight_audit
from rediscover.ocr.datasets.registry import (
    COMMERCIAL_SAFE_HF_REPO,
    NC_HF_REPO,
    combine_licenses,
    compute_effective_model_license,
    filter_datasets,
    get_dataset_spec,
    load_dataset_registry,
    validate_hf_release_target,
)


class _FakeLLMRouter:
    """Minimal mock LLMRouter for deterministic unit tests (zero network/GPU)."""

    def __init__(self, json_payload: dict[str, Any] | None = None) -> None:
        self.json_payload = json_payload or {}
        self.last_system_prompt = ""
        self.last_user_prompt = ""

    def pick_best_model(self, role: str = "agent", requested: str | None = None) -> str:
        return requested or "mock-model"

    def chat_json(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> tuple[dict[str, Any], str]:
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        return self.json_payload, "mock-model"


# ---------------------------------------------------------------------------
# Option 1: Pluggable Research Lenses, Disciplines & Universal Protocols
# ---------------------------------------------------------------------------


def test_builtin_and_custom_research_lenses(tmp_path: Path) -> None:
    lenses = list_research_lenses(data_root=tmp_path)
    ids = {l["id"] for l in lenses}
    assert {"general_research", "medicine_pharmacology", "chemistry_alchemy", "ritual_magic_liturgy", "civic_festival_admin", "legal_diplomatic"} <= ids

    # User-authored custom lens in data/lenses/*.yaml
    lens_dir = tmp_path / "lenses"
    lens_dir.mkdir(parents=True)
    (lens_dir / "epigraphy.yaml").write_text(
        "id: epigraphic_decrees\nlabel: Epigraphic Decrees\nshort: Epigraphy\nrole_focus: civic inscriptions\n",
        encoding="utf-8",
    )
    custom = get_research_lens("epigraphic_decrees", data_root=tmp_path)
    assert custom["id"] == "epigraphic_decrees"
    assert custom["is_custom"] is True


def test_generalized_disciplines_and_protocol_classification() -> None:
    disc_ids = {d["id"] for d in list_disciplines()}
    assert {"ritual_magic_liturgy", "civic_festival_admin", "legal_diplomatic", "astronomy_calendar_math", "general_humanities"} <= disc_ids

    assert infer_document_discipline("PGM_IV_ritual", title="Greek Magical Papyrus Rituals") == "ritual_magic_liturgy"
    assert infer_document_discipline("civic_fest_1200", title="Annual Harvest Festival Procession Ordinance") == "civic_festival_admin"
    assert infer_document_discipline("basel_charter_1480", title="Kanzlei Charter and Court Decree") == "legal_diplomatic"
    assert infer_document_discipline("zij_al_sindhind", title="Astronomical Zij and Astrolabe Tables") == "astronomy_calendar_math"
    assert infer_document_discipline("custom_diary_01", title="Merchant Travel Diary", source_type="custom", domain="custom") == "general_humanities"

    assert _classify_procedure_category("ritual_magic_liturgy", "Inscribe the amulet and invoke the name", ["INSCRIBE_SEAL", "INVOKE_RECITE"], set()) == "ritual_magic_protocol"
    assert _classify_procedure_category("civic_festival_admin", "Stage the procession and allocate banquet torches", ["PROCESSION_GATHER", "ALLOCATE_PROVISION"], set()) == "civic_festival_protocol"
    assert _classify_procedure_category("legal_diplomatic", "Swear oath before witnesses and ratify charter", ["SWEAR_WITNESS"], set()) == "legal_admin_protocol"


def test_universal_protocol_extractor_ritual_and_festival(tmp_path: Path) -> None:
    cat_ids = {c["id"] for c in PROCEDURE_CATEGORIES}
    assert {"ritual_magic_protocol", "civic_festival_protocol", "legal_admin_protocol", "general_instruction"} <= cat_ids

    fake_router = _FakeLLMRouter(
        json_payload={
            "has_procedure": True,
            "passage_kind": "civic_festival_plan",
            "procedures": [
                {
                    "title": "Midwinter Torchlight Procession & Banquet",
                    "original_name": "Pompa Brumalis",
                    "category": "civic_festival_protocol",
                    "preparation_type": "festival_plan",
                    "ingredients": [
                        {"name": "Beeswax torches", "original_term": "faces", "quantity": "40", "unit": "torches", "role": "provision", "preparation_note": "freshly dipped"}
                    ],
                    "actors_and_roles": [
                        {"role": "Aedile", "responsibilities": "Inspect route and distribute torches"},
                        {"role": "Guild musicians", "responsibilities": "Lead procession from east gate"},
                    ],
                    "conditions_and_timing": "Eve of winter solstice at dusk",
                    "locations_and_setting": ["East Gate", "Civic Forum"],
                    "apparatus_and_tools": ["Banners", "Bronze braziers"],
                    "spoken_formulas_or_clauses": ["Peace and abundance to the city!"],
                    "operations": ["SCHEDULE_TIME", "ALLOCATE_PROVISION", "PROCESSION_GATHER", "INVOKE_RECITE"],
                    "method_steps": [
                        "Three days prior, requisition 40 beeswax torches from the chandlers' guild.",
                        "Assemble musicians and magistrates at the East Gate at dusk.",
                        "Proclaim the civic blessing upon reaching the Forum.",
                    ],
                    "application_or_dosage": "Annual municipal observance",
                    "indications_or_purpose": ["Civic unity", "Seasonal festival"],
                    "authority_cited": "Municipal Council Decree",
                    "cautions_and_tests": "Fine of 5 denarii for unlit braziers",
                    "confidence": "high",
                }
            ],
            "notes": "",
        }
    )

    out = extract_structured_procedures(
        router=fake_router,
        text="On the eve of the solstice, the Aedile shall assemble the guilds with 40 torches...",
        domain="latin_medieval",
        lens="civic_festival_admin",
        persist=False,
    )
    assert out["has_procedure"] is True
    assert out["lens"] == "civic_festival_admin"
    proc = out["procedures"][0]
    assert proc["category"] == "civic_festival_protocol"
    assert len(proc["actors_and_roles"]) == 2
    assert proc["conditions_and_timing"] == "Eve of winter solstice at dusk"
    assert proc["spoken_formulas_or_clauses"] == ["Peace and abundance to the city!"]
    assert "Festivals, Civic & Logistics" in fake_router.last_system_prompt

    # Prompt helpers should accept lenses cleanly
    assert "Ritual, Magic & Liturgy" in get_dossier_system_prompt("greek_ancient", lens="ritual_magic_liturgy")
    assert "actors_and_roles" in get_recipe_card_system_prompt("latin_medieval", lens="civic_festival_admin")
    assert "ritual_magic_protocol" in get_structured_procedure_extraction_prompt("greek_ancient", lens="ritual_magic_liturgy")


def test_explorer_schema_hydrates_live_datasets_and_presets(tmp_path: Path) -> None:
    store = RediscoverStore(tmp_path / "test.db")
    try:
        doc = DocumentRecord(
            doc_id="pgm_demo_1",
            uri="pgm_demo_1",
            title="PGM IV Ritual Manual",
            author="Anonymous",
            date_ah=350,
            region="Egypt",
            genre="ritual",
            domain="greek_ancient",
            source_type="papyrus_dclp",
            token_count=10,
        )
        store.upsert_document(
            doc,
            [PassageRecord(seq_idx=0, heading="Ritual", page_ref="1", raw_text="Inscribe the silver lamella at dawn.")],
        )
        schema = build_explorer_schema(store, domain="greek_ancient", lens_id="ritual_magic_liturgy", data_root=tmp_path)
        assert schema["active_lens"]["id"] == "ritual_magic_liturgy"
        assert any(ds["id"] == "papyrus_dclp" for ds in schema["datasets"])
        assert any(p["id"] == "papyri" for p in schema["presets"])
        assert any(p["id"] == "disc:ritual_magic_liturgy" for p in schema["presets"])
        ritual_disc = next(d for d in schema["disciplines"] if d["id"] == "ritual_magic_liturgy")
        assert ritual_disc["documents"] == 1
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Option 4: Research Playbooks, Skeptic Rubrics & Expanded Agent Tools
# ---------------------------------------------------------------------------


def test_playbooks_skeptic_rubrics_and_external_catalog(tmp_path: Path) -> None:
    pbs = list_research_playbooks(data_root=tmp_path)
    pb_ids = {p["id"] for p in pbs}
    assert {"mystery_lexicon", "protocol_evolution", "ritual_civic_inquiry", "social_institution_audit", "custom_brief"} <= pb_ids

    cat = list_external_source_catalog(data_root=tmp_path)
    cat_ids = {c["id"] for c in cat}
    assert "pgm_greek_magical_papyri" in cat_ids
    assert "phi_epigraphic_civic_festivals" in cat_ids
    assert "monasterium_medieval_charters" in cat_ids

    agent_prompt = build_agent_system_prompt(
        playbook_id="ritual_civic_inquiry",
        lens_id="civic_festival_admin",
        custom_instructions="Compare municipal festival torches and officiants across witnesses.",
        data_root=tmp_path,
    )
    assert "extract_protocol" in agent_prompt
    assert "query_social_graph" in agent_prompt
    assert "Compare municipal festival torches" in agent_prompt

    skeptic_prompt = build_skeptic_system_prompt("ritual_civic_inquiry", "civic_festival_admin", data_root=tmp_path)
    assert "prescriptive_vs_descriptive" in skeptic_prompt
    assert "role_conflation" in skeptic_prompt


def test_agentic_researcher_new_tools(tmp_path: Path) -> None:
    store = RediscoverStore(tmp_path / "agent.db")
    try:
        doc = DocumentRecord(
            doc_id="fest_doc_1",
            uri="fest_doc_1",
            title="Civic Festival Decree",
            author="Council",
            date_ah=120,
            region="Ephesus",
            genre="civic",
            domain="latin_medieval",
            source_type="perseus_latin",
            token_count=12,
        )
        store.upsert_document(
            doc,
            [PassageRecord(seq_idx=0, heading="Decree", page_ref="1", raw_text="Ordo pompae festi: convene at dawn with forty torches.")],
        )
        router = _FakeLLMRouter(
            json_payload={
                "has_procedure": True,
                "passage_kind": "civic_festival_plan",
                "procedures": [{"title": "Dawn Procession", "category": "civic_festival_protocol", "method_steps": ["Convene at dawn"]}],
            }
        )
        agent = AgenticResearcher(store=store, router=router, data_root=tmp_path, enable_skeptic=False)
        agent._current_domain = "latin_medieval"
        agent._current_lens = "civic_festival_admin"

        # 1. query_external_catalogs finds non-medical ritual/festival archives
        cat_res = agent._exec_tool("query_external_catalogs", {"gap_type": "civic_festival_protocol"})
        assert any(m["id"] == "phi_epigraphic_civic_festivals" for m in cat_res["matches"])

        # 2. extract_protocol reads passage from DB and runs generalized extractor
        ext_res = agent._exec_tool("extract_protocol", {"doc_id": "fest_doc_1", "seq_idx": 0, "domain": "latin_medieval"})
        assert ext_res["has_procedure"] is True
        assert ext_res["procedures"][0]["category"] == "civic_festival_protocol"

        # 3. search_procedures works cleanly on empty/small DB
        sp_res = agent._exec_tool("search_procedures", {"domain": "latin_medieval", "category": "civic_festival_protocol"})
        assert "saved_llm_protocols" in sp_res and "variant_families" in sp_res

        # 4. query_social_graph degrades gracefully when social.db does not exist
        soc_res = agent._exec_tool("query_social_graph", {"query": "Aedile"})
        assert soc_res["available"] is False
    finally:
        store.close()


# ---------------------------------------------------------------------------
# Option 3: Unified HTR Dataset Registry, Converters & Pre-Flight Audit
# ---------------------------------------------------------------------------


def test_htr_dataset_registry_and_local_override(tmp_path: Path) -> None:
    reg = load_dataset_registry(data_root=tmp_path)
    assert "s13_syriac_alqosh65" in reg
    assert get_dataset_spec("s13_sanskrit_himalaya", data_root=tmp_path).commercial_safe is True

    comm_latin = filter_datasets(script="latin", commercial_safe_only=True, data_root=tmp_path)
    assert len(comm_latin) >= 5

    # Local YAML override
    local_dir = tmp_path / "corpora_htr"
    local_dir.mkdir(parents=True)
    (local_dir / "registry_local.yaml").write_text(
        "datasets:\n"
        "  - id: my_custom_charters\n"
        "    title: Custom Charters\n"
        "    source_kind: local\n"
        "    format: line_pairs\n"
        "    script: latin\n"
        "    route_bucket: german_kanzlei\n"
        "    license: CC0\n"
        "    commercial_safe: true\n"
        "  - id: split_nc_image_dataset\n"
        "    title: Split License Dataset\n"
        "    source_kind: local\n"
        "    format: page_xml\n"
        "    script: greek\n"
        "    route_bucket: greek_byzantine\n"
        "    annotation_license: CC-BY-4.0\n"
        "    image_license: Gallica-BnF-Institutional-NC\n"
        "    commercial_safe: true\n",
        encoding="utf-8",
    )
    sp = get_dataset_spec("my_custom_charters", data_root=tmp_path)
    assert sp.license == "CC0"
    assert sp.commercial_safe is True

    # Guardrail: even if commercial_safe: true is mistakenly declared, NC image_license forces False!
    sp_nc = get_dataset_spec("split_nc_image_dataset", data_root=tmp_path)
    assert sp_nc.annotation_license == "CC-BY-4.0"
    assert sp_nc.image_license == "Gallica-BnF-Institutional-NC"
    assert sp_nc.effective_license == "CC-BY-NC-4.0"
    assert sp_nc.commercial_safe is False


def test_dual_layer_license_guardrail_and_hf_release_gate(tmp_path: Path) -> None:
    # 1. Built-in split-image datasets must never pass commercial_safe_only
    for nc_img_id in ("s13_syriac_alqosh65", "s13_greek_bnf1360", "s13_coptic_scam_b", "em_italian_episearch_18c", "s13_arabic_muharaf_pagexml"):
        sp = get_dataset_spec(nc_img_id, data_root=tmp_path)
        assert sp.commercial_safe is False, f"{nc_img_id} should not be commercial_safe"

    # 2. License lattice covers all key audit combinations
    assert combine_licenses("Apache-2.0", "CC0-1.0") == "Apache-2.0"
    assert combine_licenses("CC-BY-4.0", "Apache-2.0") == "CC-BY-4.0"
    assert combine_licenses("CC-BY-SA-4.0", "CC-BY-NC-4.0") == "CC-BY-NC-SA-4.0"
    assert combine_licenses("CC-BY-4.0", "CC-BY-NC-SA-4.0") == "CC-BY-NC-SA-4.0"
    assert combine_licenses("CC-BY-4.0", "unknown") == "NC-or-Verify"

    # 3. Model-level audit catches CATMuS CC-BY-4.0 base + Apache-2.0 data -> CC-BY-4.0 (commercial-safe)
    skt = compute_effective_model_license("CC-BY-4.0", ["s13_sanskrit_himalaya"], data_root=tmp_path)
    assert skt["effective_license"] == "CC-BY-4.0"
    assert skt["commercial_safe"] is True
    assert skt["recommended_hf_repo"] == COMMERCIAL_SAFE_HF_REPO
    ok, _ = validate_hf_release_target(COMMERCIAL_SAFE_HF_REPO, skt)
    assert ok is True

    # 4. Muharaf CC-BY-4.0 base + Muharaf PageXML CC-BY-NC-SA-4.0 -> blocked from commercial-safe HF repo
    ar = compute_effective_model_license(
        "CC-BY-4.0",
        ["s13_arabic_agapet", "s13_arabic_muharaf_pagexml"],
        extra_licenses=["Apache-2.0"],
        data_root=tmp_path,
    )
    assert ar["effective_license"] == "CC-BY-NC-SA-4.0"
    assert ar["commercial_safe"] is False
    assert ar["requires_share_alike"] is True
    assert ar["recommended_hf_repo"] == NC_HF_REPO
    ok_comm, msg = validate_hf_release_target(COMMERCIAL_SAFE_HF_REPO, ar)
    assert ok_comm is False
    assert "s13_arabic_muharaf_pagexml" in msg
    ok_nc, _ = validate_hf_release_target(NC_HF_REPO, ar)
    assert ok_nc is True

    # 5. PTA CC-BY-SA-4.0 base + Hell-Date NC -> CC-BY-NC-SA-4.0 (preserves ShareAlike!)
    grk = compute_effective_model_license("CC-BY-SA-4.0", ["s13_greek_helldate"], data_root=tmp_path)
    assert grk["effective_license"] == "CC-BY-NC-SA-4.0"
    assert grk["requires_share_alike"] is True

    # 6. McCATMuS CC-BY-4.0 + EpiSearch (CC-BY-SA XML, CC-BY-NC-SA-3.0 images) -> blocked from commercial repo!
    eu = compute_effective_model_license(
        "CC-BY-4.0",
        ["s13_french_cremma17", "s13_french_cremma18", "em_italian_episearch_18c"],
        data_root=tmp_path,
    )
    assert eu["effective_license"] == "CC-BY-NC-SA-4.0"
    assert eu["commercial_safe"] is False
    assert any("em_italian_episearch_18c:image" in b for b in eu["blocking_nc_inputs"])


def test_htr_converters_alto_cvat_linepairs_and_downscale(tmp_path: Path) -> None:
    # 1. Line-pairs converter with oversized width downscaling + macOS junk scrubbing
    lp_in = tmp_path / "lp_in"
    lp_in.mkdir()
    Image.new("RGB", (2400, 120), color=(240, 235, 220)).save(lp_in / "line_001.png")
    (lp_in / "line_001.gt.txt").write_text("  In principio\x00 erat   verbum  ", encoding="utf-8")
    (lp_in / "._line_001.png").write_bytes(b"junk")

    lp_out = tmp_path / "lp_page"
    res_lp = convert_line_pairs_to_page(lp_in, lp_out, unicode_norm="NFC", max_width=1200)
    assert res_lp["lines_converted"] == 1
    assert not (lp_in / "._line_001.png").exists()
    with Image.open(lp_out / "line_001.jpg") as im:
        assert im.size[0] == 1200
        assert im.size[1] == 60
    xml_txt = (lp_out / "line_001.xml").read_text(encoding="utf-8")
    assert "In principio erat verbum" in xml_txt
    assert "Baseline" in xml_txt

    # 2. ALTO -> PAGE converter
    alto_in = tmp_path / "alto_in"
    alto_in.mkdir()
    Image.new("RGB", (800, 600), color=(255, 250, 240)).save(alto_in / "folio_1.jpg")
    (alto_in / "folio_1.xml").write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
        <alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
          <Description><sourceImageInformation><fileName>folio_1.jpg</fileName></sourceImageInformation></Description>
          <Layout><Page WIDTH="800" HEIGHT="600"><PrintSpace>
            <TextBlock><TextLine ID="l1" HPOS="40" VPOS="80" WIDTH="500" HEIGHT="40" BASELINE="40 112 540 112">
              <String CONTENT="Salve" /><String CONTENT="mundi" />
            </TextLine></TextBlock>
          </PrintSpace></Page></Layout>
        </alto>""",
        encoding="utf-8",
    )
    alto_out = tmp_path / "alto_page"
    res_alto = convert_alto_to_page(alto_in, alto_out)
    assert res_alto["pages_converted"] == 1
    assert res_alto["lines_converted"] == 1
    assert "Salve mundi" in (alto_out / "folio_1.xml").read_text(encoding="utf-8")

    # 3. CVAT -> PAGE converter
    cvat_in = tmp_path / "cvat_in"
    cvat_in.mkdir()
    Image.new("RGB", (600, 400), color=(255, 255, 255)).save(cvat_in / "coptic_01.jpg")
    cvat_xml = cvat_in / "annotations.xml"
    cvat_xml.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
        <annotations>
          <image id="0" name="coptic_01.jpg" width="600" height="400">
            <box label="line" xtl="20" ytl="50" xbr="520" ybr="95">
              <attribute name="text">Ⲁⲅⲁⲡⲏ</attribute>
            </box>
          </image>
        </annotations>""",
        encoding="utf-8",
    )
    cvat_out = tmp_path / "cvat_page"
    res_cvat = convert_cvat_to_page(cvat_xml, cvat_in, cvat_out)
    assert res_cvat["pages_converted"] == 1
    assert "Ⲁⲅⲁⲡⲏ" in (cvat_out / "coptic_01.xml").read_text(encoding="utf-8")
    assert normalize_gt_text("  a\u0301  ", form="NFC") == "á"
    assert scrub_macos_junk(tmp_path / "nonexistent") == 0


def test_htr_preflight_catches_oversized_eval_leak_and_script_leakage(tmp_path: Path) -> None:
    # Create a fake held-out eval pack containing `secret_folio_01`
    eval_root = tmp_path / "eval"
    pack_dir = eval_root / "packs" / "gold_test_pack"
    pack_dir.mkdir(parents=True)
    (pack_dir / "manifest.json").write_text(
        json.dumps({"items": [{"item_id": "secret_folio_01", "shelfmark": "MS-Test-1"}]}),
        encoding="utf-8",
    )

    # Create a training dir with: (1) an oversized 2200px line, (2) eval-leaking stem, (3) Georgian script inside Armenian
    ds_dir = tmp_path / "train_arm"
    ds_dir.mkdir()
    Image.new("RGB", (2200, 100), color=(230, 230, 230)).save(ds_dir / "secret_folio_01.png")
    (ds_dir / "secret_folio_01.gt.txt").write_text("ოც զմեզ խաղաղութիւն", encoding="utf-8")

    rep = run_preflight_audit(
        ds_dir,
        expected_script="armenian",
        eval_root=eval_root,
        max_recommended_line_width=1600,
    )
    assert rep["verdict"] == "FAIL"
    codes = {i["code"] for i in rep["issues"]}
    assert "eval_leakage" in codes
    assert "oversized_lines" in codes
    assert "script_leakage" in codes
    assert rep["eval_leak_count"] == 1
    assert rep["oversized_lines"] == 1

    md = render_preflight_markdown(rep)
    assert "HTR Pre-Flight Audit" in md
    assert "eval_leakage" in md


# ---------------------------------------------------------------------------
# Option 2: Bring-Your-Own-Source-Material Generic Custom Collection Importer
# ---------------------------------------------------------------------------


def test_custom_collection_multi_format_folder_ingest_and_networks(tmp_path: Path) -> None:
    from rediscover.core.procedures import build_procedure_index
    from rediscover.domains.custom_collection import (
        ingest_custom_collection,
        list_custom_collections,
    )
    from rediscover.domains.registry import get_domain_pack

    src_dir = tmp_path / "festival_sources"
    src_dir.mkdir()

    # 1. Markdown with YAML frontmatter (civic festival planning)
    (src_dir / "ephesus_decree.md").write_text(
        """---
title: Ephesus Torchlight Festival Ordinance
author: Municipal Council
date_ce: 140
region: Ephesus
genre: civic_festival_admin
---

## Eve Preparation
On the eve of the winter solstice, the archons shall allocate forty beeswax torches and banners for the procession.

## Main Procession
Gather the guild musicians and magistrates at the East Gate at dawn, proclaim the civic oath, and proceed to the sanctuary banquet.
""",
        encoding="utf-8",
    )

    # 2. Plain text with Key: Value headers (ritual + festival overlap sharing rare terms: 'lamella', 'archons', 'solstice', 'beeswax')
    (src_dir / "smyrna_ritual.txt").write_text(
        """Title: Smyrna Purification & Solstice Ritual
Author: Temple Rubric
Date: 185 CE
Region: Smyrna
Genre: ritual_magic_liturgy

At the hour of the winter solstice, purify the sanctuary with frankincense and inscribe the silver lamella while the archons recite the sacred invocation and distribute beeswax torches to the initiates.
""",
        encoding="utf-8",
    )

    # 3. CSV tabular source
    (src_dir / "pergamon_accounts.csv").write_text(
        "title,date_ce,region,genre,heading,text\n"
        "Pergamon Festival Accounts,160,Pergamon,civic_festival_admin,Supplies,\"Requisition fifty beeswax torches, silver lamella tablets, and frankincense for the archons leading the annual procession and banquet.\"\n",
        encoding="utf-8",
    )

    # 4. JSONL source
    (src_dir / "miletus_charter.jsonl").write_text(
        json.dumps(
            {
                "heading": "Oath Clause",
                "text": "The archons swear the solemn oath before witnesses and ratify the charter with beeswax seals at the sanctuary.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # 5. TEI-XML source
    (src_dir / "delphi_inscription.xml").write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
        <TEI><teiHeader><fileDesc><titleStmt><title>Delphi Procession Decree</title></titleStmt></fileDesc></teiHeader>
        <body><p>Before the solstice festival, the magistrates purify the altar, schedule the procession, and distribute beeswax torches to the guild choirs.</p></body></TEI>""",
        encoding="utf-8",
    )

    data_root = tmp_path / "data"
    store = RediscoverStore(data_root / "custom_test.db")
    try:
        res = ingest_custom_collection(
            src_dir,
            store=store,
            domain="festivals_and_rituals",
            title="Aegean Festivals & Rituals",
            language_profile="multilingual_unicode",
            default_lens="civic_festival_admin",
            min_docs=2,
            data_root=data_root,
        )
        assert res["domain"] == "custom_festivals_and_rituals"
        assert res["files_ingested"] == 5
        assert res["pipeline"]["documents"] == 5
        assert res["pipeline"]["clusters_total"] >= 3

        # Shared cross-manuscript rare terms ('archons', 'beeswax', 'solstice', 'lamella') should cluster cleanly!
        top = store.top_clusters(domain="custom_festivals_and_rituals", limit=50, exclude_near_known=False, min_docs=2)
        forms = {c["canonical_form"].lower() for c in top}
        assert "archons" in forms or "beeswax" in forms or "solstice" in forms

        # Config persisted and discoverable
        cols = list_custom_collections(data_root=data_root)
        assert len(cols) == 1
        assert cols[0]["domain"] == "custom_festivals_and_rituals"
        assert cols[0]["default_lens"] == "civic_festival_admin"

        # Registry resolves dynamic `custom_*` domains automatically
        pack = get_domain_pack("custom_festivals_and_rituals")
        assert pack.name == "custom_festivals_and_rituals"

        # Explorer schema hydrates custom collection metadata & live disciplines
        schema = build_explorer_schema(store, domain="custom_festivals_and_rituals", lens_id="civic_festival_admin", data_root=data_root)
        assert schema["custom_collection"] is not None
        assert schema["custom_collection"]["title"] == "Aegean Festivals & Rituals"

        # Procedure sifter runs cleanly on custom English/multilingual domain without falling back to Arabic regexes
        pidx = build_procedure_index(store, domain="custom_festivals_and_rituals", force=True)
        assert pidx["domain"] == "custom_festivals_and_rituals"
    finally:
        store.close()


def test_custom_collection_inline_paste_ingest(tmp_path: Path) -> None:
    from rediscover.domains.custom_collection import ingest_inline_texts

    data_root = tmp_path / "data"
    store = RediscoverStore(data_root / "paste_test.db")
    try:
        res = ingest_inline_texts(
            items=[
                {
                    "title": "Blue Pigment Workshop Note",
                    "date_ce": 1410,
                    "genre": "alchemy_chemistry",
                    "text": "Grind ultramarine lapis lazuli with gum arabic and temper carefully on a porphyry slab.",
                },
                {
                    "title": "Florentine Illuminator Manual",
                    "date_ce": 1455,
                    "genre": "crafts_manufacturing",
                    "text": "Wash ultramarine lapis on porphyry, blend with gum arabic, and test the pigment on vellum.",
                },
            ],
            store=store,
            domain="pigments_demo",
            title="Medieval Pigments Demo",
            language_profile="english_historical",
            default_lens="chemistry_alchemy",
            min_docs=2,
            data_root=data_root,
        )
        assert res["domain"] == "custom_pigments_demo"
        assert res["files_ingested"] == 2
        assert res["pipeline"]["documents"] == 2
        assert res["pipeline"]["clusters_total"] >= 1
    finally:
        store.close()
