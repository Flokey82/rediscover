"""Unit tests for correspondence_v1 / TEI-CMIF / Social Graph exporter and Austrian pilot Stage-0 & bifolium fixes."""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from rediscover.ocr.escalation import recommend_synth_mode_from_probe
from rediscover.ocr.layout import detect_bifolium_gutter, probe_contrast_uniformity
from rediscover.social.correspondence import (
    GRAPHML_NS,
    TEI_NS,
    CanvasRef,
    CorrespActor,
    CorrespondenceRecord,
    CorrespPlace,
    OcrProvenance,
    SignedInteraction,
    build_social_graph_from_correspondence,
    constrain_route_by_archive_prior,
    export_correspondence_bundle,
    export_social_store_to_correspondence,
    import_correspondence_to_social_store,
    is_commercial_safe_image_license,
    load_correspondence_jsonl,
)
from rediscover.social.store import SocialStore


def test_sparse_letter_and_blank_verso_contrast_probe() -> None:
    """Short crisp letters and half-blank folded cards must NOT trigger severe damage; blank versos flag blank."""
    # 1. Half-blank folded card (like Egon Schiele folded postcard: left half empty, right half crisp ink)
    card = np.full((360, 480, 3), (200, 210, 218), dtype=np.uint8)
    for y in range(40, 330, 24):
        cv2.line(card, (265, y), (455, y), (35, 30, 48), 4)
    p_card = probe_contrast_uniformity(card)
    assert p_card["is_likely_blank"] is False
    assert p_card["status"] == "uniform"
    assert p_card["needs_contrast_rescue"] is False
    rec_card = recommend_synth_mode_from_probe(p_card)
    assert rec_card["damage_level"] == "low"
    assert rec_card["recommended_variant"] == "clean"
    assert rec_card["recommended_commercial_seg_model"] == "stock_blla"

    # 2. Blank verso stationery (clean paper, zero ink)
    blank = np.full((360, 480, 3), (202, 212, 220), dtype=np.uint8)
    p_blank = probe_contrast_uniformity(blank)
    assert p_blank["status"] == "blank"
    assert p_blank["is_likely_blank"] is True
    assert p_blank["needs_contrast_rescue"] is False
    rec_blank = recommend_synth_mode_from_probe(p_blank)
    assert rec_blank["damage_level"] == "blank"
    assert rec_blank["damage_score"] == 0
    assert rec_blank["is_likely_blank"] is True


def test_detect_bifolium_gutter_handles_mismatched_mask_shape() -> None:
    """Passing a cropped mask with raw uncropped image must not raise shape-broadcast ValueError."""
    raw_landscape = np.full((600, 960, 3), (200, 212, 220), dtype=np.uint8)
    for y in range(60, 540, 32):
        cv2.line(raw_landscape, (520, y), (900, y), (35, 35, 45), 4)
    cropped_mask = np.full((540, 900), 255, dtype=np.uint8)

    res = detect_bifolium_gutter(raw_landscape, cropped_mask)
    assert isinstance(res, dict)
    assert res["is_bifolium"] is False


def test_dual_layer_license_guardrail() -> None:
    assert is_commercial_safe_image_license("PDM 1.0") is True
    assert is_commercial_safe_image_license("CC0-1.0") is True
    assert is_commercial_safe_image_license("CC-BY-4.0") is True
    assert is_commercial_safe_image_license("CC-BY-NC-4.0") is False
    assert is_commercial_safe_image_license("ONB-Rights-Inquiry-Required") is False
    assert is_commercial_safe_image_license("") is False

    # Attempting to set redistribute_images=True on an inquiry-required image license is forced False
    rec = CorrespondenceRecord(
        corresp_id="onb:cod8952:f18",
        archive="onb_fuggerzeitungen",
        corresp_kind="avviso_dispatch",
        image_license="ONB-Rights-Inquiry-Required",
        redistribute_images=True,
    )
    assert rec.redistribute_images is False


def _sample_austrian_records() -> list[CorrespondenceRecord]:
    fugger = CorrespondenceRecord(
        corresp_id="onb:cod8952:1579-01-03:antwerp",
        archive="onb_fuggerzeitungen",
        shelfmark="ÖNB Cod. 8952, ff. 18r-19v",
        title="Zeyttungen Auß Antorff, vnd Cölln vom 3. vnd 6. Jenner A.o 79",
        corresp_kind="avviso_dispatch",
        iiif_manifest_url="https://api.onb.ac.at/iiif/presentation/v3/manifest/10009FF6",
        source_url="https://viewer.onb.ac.at/10009FF6",
        canvases=[
            CanvasRef(
                canvas_uri="https://api.onb.ac.at/iiif/presentation/v3/manifest/10009FF6/canvas/42",
                folio_label="18r",
                role="body",
            ),
            CanvasRef(
                canvas_uri="https://api.onb.ac.at/iiif/presentation/v3/manifest/10009FF6/canvas/45",
                folio_label="19v",
                role="address_docket",
            ),
        ],
        image_license="ONB-Rights-Inquiry-Required",
        text_license="CC-BY-4.0",
        sender=CorrespActor(raw="Anonymous correspondent", anonymous=True),
        recipient=CorrespActor(
            raw="Philipp Eduard Fugger",
            canonical="Philipp Eduard Fugger",
            role="merchant_collector",
            authority_uri="https://d-nb.info/gnd/118694472",
        ),
        origin_place=CorrespPlace(
            raw="Antorff",
            modern="Antwerp",
            country="BE",
            authority_uri="https://www.geonames.org/2803138",
        ),
        dest_place=CorrespPlace(
            raw="Augsburg",
            modern="Augsburg",
            country="DE",
            authority_uri="https://www.geonames.org/2954172",
        ),
        date_sent_iso="1579-01-03",
        date_display="3 January 1579",
        languages=["deu", "fra", "ita"],
        scripts=["german_kanzlei", "latin_antiqua"],
        hand_style="16c German Kanzleischrift with Antiqua proper nouns",
        diplomatic_text="Auß Antorff den 3. Jenner! Die sachen mit Gent Inn Flandern...",
        normalized_text="Aus Antwerpen, den 3. Jänner: Die Sachen mit Gent in Flandern...",
        english_translation="From Antwerp, 3 January: Affairs with Ghent in Flanders...",
        english_summary="Dispatch from Antwerp reporting military movements of the Duke of Alençon and Walloon troops.",
        topics=["eighty_years_war", "diplomacy", "military"],
        ocr_provenance=OcrProvenance(
            engine="visual_pilot",
            model_id="pending_kraken_ab",
            seg_model_id="blla_wave7_commercial",
        ),
        human_verified=False,
        mentioned_actors=[
            CorrespActor(raw="Duca de Alanzon", canonical="François, Duke of Anjou and Alençon", role="noble"),
            CorrespActor(raw="Prinz von Parma", canonical="Alexander Farnese, Duke of Parma", role="commander"),
        ],
        interactions=[
            SignedInteraction(
                src="François, Duke of Anjou and Alençon",
                dst="Citizens of Mons",
                kind="conflict",
                polarity=-0.75,
                sign="negative",
                topic="military",
                summary="Armed standoff and arrest of Conte della Laing by townspeople.",
                quote="der Conte della Laing von den Burgern gefangen worden",
            )
        ],
    )
    strauss = CorrespondenceRecord(
        corresp_id="wbr:2043130:1855:strauss_haslinger",
        archive="wienbibliothek_korrespondenzen",
        shelfmark="Wienbibliothek I.N. 41252",
        title="Brief an Karl Haslinger",
        corresp_kind="letter",
        iiif_manifest_url="https://www.digital.wienbibliothek.at/i3f/v20/2043130/manifest",
        source_url="https://www.digital.wienbibliothek.at/wbrobv/content/titleinfo/2043130",
        canvases=[
            CanvasRef(
                canvas_uri="https://www.digital.wienbibliothek.at/i3f/v20/2043130/canvas/0",
                folio_label="1r",
                role="body",
            )
        ],
        image_license="PDM 1.0",
        text_license="CC-BY-4.0",
        redistribute_images=True,
        sender=CorrespActor(
            raw="Johann Strauss",
            canonical="Johann Strauss II",
            role="composer",
            authority_uri="https://d-nb.info/gnd/11861908X",
        ),
        recipient=CorrespActor(
            raw="Karl Haslinger",
            canonical="Carl Haslinger",
            role="publisher",
            authority_uri="https://d-nb.info/gnd/116514124",
        ),
        origin_place=CorrespPlace(raw="Wien", modern="Vienna", country="AT", authority_uri="https://www.geonames.org/2761369"),
        date_sent_iso="1855",
        date_display="1855",
        languages=["deu"],
        scripts=["german_kurrent", "latin_cursive"],
        diplomatic_text="Liebster Freund Haslinger! Ich sah zu meinem Erstaunen...",
        normalized_text="Liebster Freund Haslinger! Ich sah zu meinem Erstaunen...",
        english_translation="Dearest friend Haslinger! I saw to my astonishment the Abschiedsrufe sent to Mr. Büttner...",
        english_summary="Johann Strauss II asks publisher Karl Haslinger to replace the hurried introduction to Abschiedsrufe.",
        topics=["music_publishing", "composition"],
        human_verified=False,
    )
    return [fugger, strauss]


def test_full_correspondence_bundle_cmif_and_graphml(tmp_path: Path) -> None:
    records = _sample_austrian_records()
    out_dir = tmp_path / "austria_bundle"
    res = export_correspondence_bundle(
        records,
        out_dir,
        title="Austrian Correspondence Pilot Bundle",
        text_license="CC-BY-4.0",
    )
    assert res["record_count"] == 2
    assert res["human_verified_count"] == 0
    assert set(res["files"]) == {
        "correspondence.jsonl",
        "cmif.xml",
        "social_graph.json",
        "social_graph.graphml",
        "DATA_CARD.md",
        "datapackage.json",
    }

    # 1. JSONL lossless round-trip
    loaded = load_correspondence_jsonl(out_dir / "correspondence.jsonl")
    assert len(loaded) == 2
    assert loaded[0].corresp_kind == "avviso_dispatch"
    assert loaded[0].redistribute_images is False
    assert loaded[1].redistribute_images is True
    assert loaded[0].date_ce == 1579
    assert loaded[1].date_ce == 1855

    # 2. Valid TEI-XML CMIF
    cmif_root = ET.fromstring((out_dir / "cmif.xml").read_text(encoding="utf-8"))
    ns = {"tei": TEI_NS}
    descs = cmif_root.findall(".//tei:correspDesc", ns)
    assert len(descs) == 2
    assert descs[0].attrib["key"] == "onb:cod8952:1579-01-03:antwerp"
    assert descs[0].find(".//tei:correspAction[@type='sent']/tei:placeName", ns).text == "Antwerp"
    assert descs[0].find(".//tei:correspAction[@type='sent']/tei:date", ns).attrib["when"] == "1579-01-03"
    assert descs[1].find(".//tei:correspAction[@type='sent']/tei:persName", ns).attrib["ref"] == "https://d-nb.info/gnd/11861908X"

    # 3. Derived Social Graph JSON & GraphML
    graph = build_social_graph_from_correspondence(records)
    edge_kinds = {e["kind"] for e in graph["edges"]}
    assert {"reported_from", "dispatched_to", "sent_to", "mentions_actor", "conflict"}.issubset(edge_kinds)
    gml_root = ET.fromstring((out_dir / "social_graph.graphml").read_text(encoding="utf-8"))
    gns = {"g": GRAPHML_NS}
    assert len(gml_root.findall(".//g:node", gns)) == graph["stats"]["nodes"]
    assert len(gml_root.findall(".//g:edge", gns)) == graph["stats"]["edges"]

    # 4. Frictionless datapackage SHA-256 checksums match actual files
    dp = json.loads((out_dir / "datapackage.json").read_text(encoding="utf-8"))
    assert dp["raw_images_included"] is False
    for rsrc in dp["resources"]:
        fp = out_dir / rsrc["path"]
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == rsrc["sha256"]


def test_bidirectional_social_store_bridge(tmp_path: Path) -> None:
    records = _sample_austrian_records()
    store = SocialStore(tmp_path / "social.db")
    try:
        imp = import_correspondence_to_social_store(records, store)
        assert imp["imported"] == 2

        exported = export_social_store_to_correspondence(store, archive="onb_fuggerzeitungen")
        assert len(exported) == 1
        rec = exported[0]
        assert rec.corresp_id == "onb:cod8952:1579-01-03:antwerp"
        assert rec.corresp_kind == "avviso_dispatch"
        assert rec.iiif_manifest_url == "https://api.onb.ac.at/iiif/presentation/v3/manifest/10009FF6"
        assert len(rec.canvases) == 2
        assert rec.image_license == "ONB-Rights-Inquiry-Required"
        assert rec.redistribute_images is False
        assert rec.date_ce == 1579
        assert "Antwerp" in rec.english_translation
    finally:
        store.close()


def test_archive_metadata_routing_prior() -> None:
    # Schiele 1917 raw output where blind 24-way router picked greek_uncial over german_kurrent
    raw_schiele = {
        "primary_route": "greek_uncial",
        "route_confidence": 0.291,
        "top_routes": [
            {"route": "greek_uncial", "prob": 0.291},
            {"route": "latin_medieval", "prob": 0.221},
            {"route": "german_kurrent", "prob": 0.186},
        ],
    }
    fixed = constrain_route_by_archive_prior(raw_schiele, archive_prior="wienbibliothek_kurrent")
    assert fixed["primary_route"] == "german_kurrent"
    assert fixed["kraken_preset"] == "german_kurrent_ft"
    assert fixed["unconstrained_route"] == "greek_uncial"
    assert fixed["archive_prior_source"] == "constrained_router"

    # When none of top_routes intersect allowed_routes, falls back cleanly to archive default
    raw_miss = {
        "primary_route": "arabic_naskh",
        "top_routes": [{"route": "arabic_naskh", "prob": 0.6}],
    }
    fb = constrain_route_by_archive_prior(raw_miss, archive_prior="fuggerzeitungen")
    assert fb["primary_route"] == "german_kanzlei"
    assert fb["kraken_preset"] == "german_kanzlei_ft"
    assert fb["archive_prior_source"] == "archive_default_fallback"
