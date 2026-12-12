"""Offline unit tests for automated online dictionary indicator (`external_dict_signal`)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import httpx
import pytest

from rediscover.core.exporter import export_fair_release
from rediscover.core.lexicon_audit import (
    _norm_headword_for_match,
    _query_mediawiki_exact_titles,
    _query_wisdom_library,
    classify_external_hits,
    get_audit_map_for_clusters,
    iast_to_wisdomlib_slug,
    list_cluster_ids_by_external_signal,
    open_audit_db,
)
from rediscover.core.llm.dossier import build_dossier_prompt
from rediscover.core.store import RediscoverStore


def test_headword_normalization_handles_polytonic_greek_arabic_and_latin() -> None:
    # Greek polytonic accents & final sigma normalize identically
    assert _norm_headword_for_match("greek_ancient", "σέρεως") == _norm_headword_for_match("greek_ancient", "σερεωσ")
    assert _norm_headword_for_match("greek_ancient", "φύγεθλα") == _norm_headword_for_match("greek_ancient", "φυγεθλα")
    # Arabic alif/hamza/ta-marbuta & harakat normalize identically
    assert _norm_headword_for_match("arabic_premodern", "أَصْطَفْطِيقَة") == _norm_headword_for_match("arabic_premodern", "اصطفطيقه")
    # Latin u/v and ae/e normalization
    assert _norm_headword_for_match("latin_medieval", "vnguentum") == _norm_headword_for_match("latin_medieval", "unguentum")
    assert _norm_headword_for_match("latin_medieval", "cælum") == _norm_headword_for_match("latin_medieval", "caelum")


def test_classify_external_hits_four_states() -> None:
    # 1. Unchecked
    sig, top = classify_external_hits("arabic_premodern", "فنجنوش", [], checked_providers=[])
    assert sig == "unchecked"
    assert top == {}

    # 2. Zero external hits after probing -> strong unknown candidate
    sig, top = classify_external_hits(
        "arabic_premodern", "فنجنوش", [], checked_providers=["AR Wiktionary", "EN Wiktionary"]
    )
    assert sig == "zero_external_hits"
    assert top == {}

    # 3. Exact headword hit (accent-stripped Greek match on Wiktionary!) -> verify possible FP
    sig, top = classify_external_hits(
        "greek_ancient",
        "σερεωσ",
        [
            {"source": "Wikidata", "title": "Sereos (Q123)", "gloss": "something", "url": "https://wd/Q123", "match_strength": "encyclopedic"},
            {"source": "Greek Wiktionary", "title": "σέρεως", "gloss": "genitive of σέρις", "url": "https://el.wikt/1", "match_strength": "fuzzy_search"},
        ],
        checked_providers=["Greek Wiktionary", "Wikidata"],
    )
    assert sig == "exact_headword_hit"
    assert top["source"] == "Greek Wiktionary"
    assert top["match_strength"] == "exact_headword"

    # 4. Fuzzy / encyclopedic hit only -> possible variant or proper noun
    sig, top = classify_external_hits(
        "arabic_premodern",
        "اسفاقص",
        [{"source": "AR Wikipedia", "title": "صفاقس", "gloss": "City in Tunisia", "url": "https://ar.wiki/1", "match_strength": "encyclopedic"}],
        checked_providers=["AR Wiktionary", "AR Wikipedia"],
    )
    assert sig == "fuzzy_or_proper_hit"
    assert top["source"] == "AR Wikipedia"

    # 5. Human manual external verification always takes precedence
    sig, _ = classify_external_hits(
        "latin_medieval",
        "diasatirion",
        [],
        checked_providers=["EN Wiktionary"],
        external_found_source="Du Cange",
    )
    assert sig == "confirmed_external_manual"


def test_query_mediawiki_exact_titles_batches_and_maps_redirects() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["action"] == "query"
        assert "foo|bar|missing_term" in request.url.params["titles"]
        payload = {
            "query": {
                "redirects": [{"from": "bar", "to": "BarCanonical"}],
                "pages": {
                    "10": {"pageid": 10, "title": "foo", "extract": "A medicinal herb.", "fullurl": "https://en.wiktionary.org/wiki/foo"},
                    "11": {"pageid": 11, "title": "BarCanonical", "extract": "Redirected headword.", "fullurl": "https://en.wiktionary.org/wiki/BarCanonical"},
                    "-1": {"title": "missing_term", "missing": ""},
                },
            }
        }
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        res = _query_mediawiki_exact_titles(client, "en.wiktionary.org", "EN Wiktionary", ["foo", "bar", "missing_term"])

    assert len(res["foo"]) == 1
    assert res["foo"][0]["match_strength"] == "exact_headword"
    assert res["foo"][0]["gloss"] == "A medicinal herb."
    assert len(res["bar"]) == 1
    assert res["bar"][0]["title"] == "BarCanonical"
    assert res["missing_term"] == []


def test_query_mediawiki_exact_titles_filters_cross_language_collisions() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        payload = {
            "query": {
                "pages": {
                    "1": {
                        "pageid": 1,
                        "title": "aunt",
                        "categories": [
                            {"title": "Category:English lemmas"},
                            {"title": "Category:English terms derived from Latin"},
                            {"title": "Category:Terms with Latin translations"},
                        ],
                        "fullurl": "https://en.wiktionary.org/wiki/aunt",
                    },
                    "2": {
                        "pageid": 2,
                        "title": "sorvis",
                        "categories": [{"title": "Category:Latin non-lemma forms"}],
                        "fullurl": "https://en.wiktionary.org/wiki/sorvis",
                    },
                }
            }
        }
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        res = _query_mediawiki_exact_titles(
            client,
            "en.wiktionary.org",
            "EN Wiktionary",
            ["aunt", "sorvis"],
            target_lang_hints=("latin", "latine"),
        )

    assert res["aunt"] == []  # English-only entry rejected for Latin domain!
    assert len(res["sorvis"]) == 1
    assert res["sorvis"][0]["match_strength"] == "exact_headword"
    assert "Latin non-lemma forms" in res["sorvis"][0]["gloss"]


def test_wisdom_library_slug_and_parser() -> None:
    assert iast_to_wisdomlib_slug("vajramūṣā") == "vajramusha"
    assert iast_to_wisdomlib_slug("chāyāśuṣka") == "chayashushka"
    assert iast_to_wisdomlib_slug("cūrṇa", c_as_ch=True) == "churna"

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/vajramusha"):
            return httpx.Response(
                200,
                text='<html><head><title>Vajramusha, Vajramūṣā: 1 definition</title>'
                     '<meta name="description" content="Vajramūṣā refers to a diamond crucible used in Rasaśāstra."></head></html>',
            )
        return httpx.Response(404, text="Not found")

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        hits = _query_wisdom_library(client, "vajramūṣā")
        miss = _query_wisdom_library(client, "xyzzfake")

    assert len(hits) == 1
    assert hits[0]["source"] == "Wisdom Library"
    assert hits[0]["match_strength"] == "exact_headword"
    assert "diamond crucible" in hits[0]["gloss"]
    assert miss == []
    sig, _ = classify_external_hits("sanskrit_ayurveda", "vajramūṣā", hits, checked_providers=["Wisdom Library"])
    assert sig == "exact_headword_hit"


def test_dossier_prompt_includes_readonly_online_indicator() -> None:
    detail = {
        "domain": "greek_ancient",
        "canonical_form": "σερεωσ",
        "romanized": "sereos",
        "variant_key": "sereos",
        "variant_forms": {"σερεωσ": 6},
        "doc_count": 6,
        "total_occurrences": 10,
        "attestation_kind": "independent_clean",
        "dict_status": "unattested",
        "dict_meta": {},
        "docs": [],
        "guild": [],
        "occurrences": [],
        "external_dict_check": {
            "external_dict_signal": "exact_headword_hit",
            "external_top_source": "Greek Wiktionary",
            "external_top_title": "σέρεως",
            "external_top_gloss": "genitive singular of σέρις (endive/wild lettuce)",
        },
    }
    prompt = build_dossier_prompt(detail)
    assert "EXACT HEADWORD HIT in Greek Wiktionary (σέρεως)" in prompt
    assert "read-only external reference" in prompt

    detail["external_dict_check"] = {
        "external_dict_signal": "zero_external_hits",
        "external_checked_providers": ["Greek Wiktionary", "EN Wiktionary"],
    }
    prompt_zero = build_dossier_prompt(detail)
    assert "ZERO HITS across online dictionaries" in prompt_zero


def test_exporter_and_audit_helpers_propagate_external_dict_signal(tmp_path: Path) -> None:
    db_path = tmp_path / "rediscover.db"
    audit_db = tmp_path / "vocabs" / "lexicon_audit.sqlite"
    out_dir = tmp_path / "fair_out"

    store = RediscoverStore(db_path)
    with store.conn:
        store.conn.execute(
            """
            INSERT INTO documents (doc_id, domain, uri, title, author, date_ah, region, genre, source_type, token_count)
            VALUES ('doc_1', 'latin_medieval', 'urn:test:1', 'Herbarius', 'Anon', 1200, 'Italy', 'medicine', 'corpus', 50)
            """
        )
        store.conn.execute(
            """
            INSERT INTO clusters (
                cluster_id, domain, variant_key, canonical_form, variant_forms_json,
                total_occurrences, doc_count, idf_score, attestation_kind, dict_status
            )
            VALUES
                (1, 'latin_medieval', 'sorvis', 'sorvis', '{"sorvis": 6}', 6, 3, 4.0, 'independent_clean', 'unattested'),
                (2, 'latin_medieval', 'xyzzunknown', 'xyzzunknown', '{"xyzzunknown": 5}', 5, 3, 4.5, 'independent_clean', 'unattested')
            """
        )

    aud = open_audit_db(audit_db)
    with aud:
        aud.execute(
            """
            INSERT INTO lexicon_audits (
                cluster_id, domain, canonical_form, variant_key, doc_count, total_occurrences,
                old_dict_status, new_dict_status, external_hits_json, external_checked_providers_json,
                external_checked_at, external_dict_signal, semantic_verdict, audit_tier
            ) VALUES
                (1, 'latin_medieval', 'sorvis', 'sorvis', 3, 6, 'unattested', 'unattested',
                 '[{"source":"EN Wiktionary","title":"sorvis","gloss":"ablative plural of sorbus","url":"https://en.wiktionary.org/wiki/sorvis","match_strength":"exact_headword"}]',
                 '["EN Wiktionary"]', '2026-12-12 00:00:00', 'exact_headword_hit', 'pending', 'online_prescreen'),
                (2, 'latin_medieval', 'xyzzunknown', 'xyzzunknown', 3, 5, 'unattested', 'unattested',
                 '[]', '["EN Wiktionary"]', '2026-12-12 00:00:00', 'zero_external_hits', 'pending', 'online_prescreen')
            """
        )
    aud.close()

    # Audit map + filter list helpers
    amap = get_audit_map_for_clusters(audit_db, [1, 2])
    assert amap[1]["external_dict_signal"] == "exact_headword_hit"
    assert amap[1]["external_top_source"] == "EN Wiktionary"
    assert amap[2]["external_dict_signal"] == "zero_external_hits"
    assert list_cluster_ids_by_external_signal(audit_db, "exact_headword_hit", domain="latin_medieval") == [1]
    assert list_cluster_ids_by_external_signal(audit_db, "zero_external_hits", domain="latin_medieval") == [2]

    # FAIR export picks up external_dict_signal without mutating manuscript counts
    export_fair_release(store, out_dir, domain="latin_medieval", max_tei_entries=10, version="0.3.0")
    with (out_dir / "clusters.csv").open("r", encoding="utf-8", newline="") as fh:
        rows = {int(r["cluster_id"]): r for r in csv.DictReader(fh)}
    assert rows[1]["external_dict_signal"] == "exact_headword_hit"
    assert rows[1]["external_top_source"] == "EN Wiktionary"
    assert rows[1]["external_top_url"] == "https://en.wiktionary.org/wiki/sorvis"
    assert rows[2]["external_dict_signal"] == "zero_external_hits"

    lock = json.loads((out_dir / "corpus_lock.json").read_text(encoding="utf-8"))
    assert lock["external_dict_signal_breakdown"] == {"exact_headword_hit": 1, "zero_external_hits": 1}
