"""Tests for the safety, accuracy, evaluation and automation hardening pass."""

from __future__ import annotations

from pathlib import Path

from rediscover.core.cross_lingual import (
    _gloss_head_tokens,
    get_cross_lingual_bridges_cached,
    gloss_compatible,
)
from rediscover.core.pipeline import run_pipeline
from rediscover.core.store import RediscoverStore
from rediscover.core.synonyms import _extract_arabic, _extract_greek, _extract_latin, mine_explicit_synonyms
from rediscover.core.witnesses import compare_witnesses
from rediscover.domains.classical_dictionaries import (
    ClassicalDictionaryIndex,
    build_classical_dictionary_index,
    inflection_stem,
)
from rediscover.domains.latin_medieval.normalizer import is_known_latin
from rediscover.domains.registry import get_domain_pack


def _latin_corpus(tmp_path: Path) -> list[Path]:
    a = tmp_path / "0035Celsus.txt"
    a.write_text(
        "Absinthium et cimolia cum melle dantur stomacho. Quam Graeci glycyrrhizan vocant radix dulcis est.\n",
        encoding="utf-8",
    )
    b = tmp_path / "1070Macer.txt"
    b.write_text(
        "Apsinthium et cimolia cum melle prosunt stomacho. Graeci glycyrrhizan appellant hanc radicem.\n",
        encoding="utf-8",
    )
    return [a, b]


def _ingest_latin(store: RediscoverStore, files: list[Path]) -> None:
    run_pipeline(
        get_domain_pack("latin_medieval", min_key_len=4),
        store,
        files,
        {
            "0035Celsus.txt": {"date_ah": 35, "source_type": "latin_classical"},
            "1070Macer.txt": {"date_ah": 1070, "source_type": "medieval_herbal"},
        },
        set(),
        set(),
        min_docs=2,
        reset_domain=True,
    )


def test_curation_vault_survives_full_database_deletion(tmp_path: Path) -> None:
    files = _latin_corpus(tmp_path)
    db = tmp_path / "db" / "rediscover.db"
    store = RediscoverStore(db)
    _ingest_latin(store, files)
    row = store.conn.execute(
        "SELECT cluster_id, variant_key FROM clusters WHERE domain='latin_medieval' AND canonical_form LIKE 'cimolia%'"
    ).fetchone()
    assert row is not None
    store.verify_dossier(int(row[0]), english_gloss="Cimolian earth (fuller's clay)", category="mineral")
    store.add_bookmark("latin_medieval", "Earths", row[1], "cimolia", "cimolia", "test note")
    store.record_triage_review("latin_medieval", row[1], "real_discovery", "cimolia", "cimolia")
    assert (db.parent / "curation" / "curation_export.json").exists()
    store.close()

    # Simulate catastrophic loss of the big rebuildable database
    for suffix in ("", "-wal", "-shm"):
        p = Path(str(db) + suffix)
        if p.exists():
            p.unlink()

    store2 = RediscoverStore(db)
    try:
        _ingest_latin(store2, files)  # fresh cluster IDs
        new_cid = store2.conn.execute(
            "SELECT cluster_id FROM clusters WHERE domain='latin_medieval' AND variant_key = ?", (row[1],)
        ).fetchone()[0]
        dos = store2.get_dossier(int(new_cid))
        assert dos is not None and dos["english_gloss"].startswith("Cimolian earth")
        assert dos["human_verified"] == 1
        assert store2.list_collections("latin_medieval")[0]["name"] == "Earths"
        assert store2.get_triage_metrics("latin_medieval")["total_reviewed"] == 1
    finally:
        store2.close()


def test_date_ce_column_unifies_hijri_and_common_era(tmp_path: Path) -> None:
    a1 = tmp_path / "0428IbnSina.mARkdown"
    a1.write_text("#OpenITI#\n#META# DateAH :: 428\n#META#Header#End#\nالغاريقون نافع.\n", encoding="utf-8")
    store = RediscoverStore(tmp_path / "d.db", enable_vault=False)
    try:
        run_pipeline(get_domain_pack("arabic_premodern", min_rasm_len=4), store, [a1], None, set(), set(), min_docs=1)
        _ingest_latin(store, _latin_corpus(tmp_path))
        ce = dict(store.conn.execute("SELECT doc_id, date_ce FROM documents").fetchall())
        assert ce["0428IbnSina"] == 1037
        assert ce["0035Celsus"] == 35
    finally:
        store.close()


def test_inflection_stem_matching_and_latin_enclitics(tmp_path: Path) -> None:
    assert inflection_stem("θερμαινειν", "greek_ancient") == inflection_stem("θερμαινω", "greek_ancient")
    assert inflection_stem("λεπτοτερον", "greek_ancient") == inflection_stem("λεπτοσ", "greek_ancient")
    assert inflection_stem("absinthii", "latin_medieval") == inflection_stem("absinthium", "latin_medieval")
    assert is_known_latin("quodcum", set())
    assert is_known_latin("ique", set())
    assert not is_known_latin("cimolia", set())

    p = tmp_path / "gr.json"
    build_classical_dictionary_index("greek_ancient", {"θερμαινω"}, set(), {"θερμαινω": "to heat"}, output_path=p)
    idx = ClassicalDictionaryIndex(p, "greek_ancient")
    res = idx.check_cluster("θερμαινειν", "θερμενιν")
    assert res["dict_status"] == "in_classical_dict"
    assert res["match_type"] == "inflection_stem"
    assert res["lemma_match"] == "θερμαινω"
    assert res["wiktionary_gloss"] == "to heat"


def test_gloss_guard_blocks_phonetic_lookalikes() -> None:
    assert not gloss_compatible("Cardamom seed", "a contest, struggle")
    assert not gloss_compatible("Storax resin (Liquidambar / Styrax)", "dung, excrement")
    assert gloss_compatible("Wormwood (Artemisia absinthium)", "wormwood")
    assert gloss_compatible("", "anything")  # unknown meaning -> no veto
    assert _gloss_head_tokens("Sweet marjoram (Origanum majorana)") == ["marjoram"]
    assert "vein" not in _gloss_head_tokens("Basilic vein (phlebotomy site)")


def test_explicit_synonym_extractors(tmp_path: Path) -> None:
    ar = _extract_arabic("وهو الكزبرة ويسمى بالفارسية كشنيز وباليونانية قوريون")
    assert ("Persian", "كشنيز") in [(lang, w) for _, lang, w in ar]
    assert ("Greek", "قوريون") in [(lang, w) for _, lang, w in ar]
    la = _extract_latin("quam Graeci glycyrrhizan vocant radix est")
    assert [(lang, w) for _, lang, w in la] == [("Greek", "glycyrrhizan")]
    gr = _extract_greek("Ῥωμαῖοι ἀψίνθιουμ, Αἰγύπτιοι σαμψοῦχον")
    langs = {lang for _, lang, _ in gr}
    assert {"Latin (Romans)", "Egyptian"} <= langs

    store = RediscoverStore(tmp_path / "s.db", enable_vault=False)
    try:
        _ingest_latin(store, _latin_corpus(tmp_path))
        res = mine_explicit_synonyms(store, "latin_medieval")
        assert res["mined"] >= 2
        assert res["by_language"].get("Greek", 0) >= 2
    finally:
        store.close()


def test_witness_comparison_and_xlink_cache(tmp_path: Path) -> None:
    store = RediscoverStore(tmp_path / "w.db", enable_vault=False)
    try:
        _ingest_latin(store, _latin_corpus(tmp_path))
        cid = store.conn.execute(
            "SELECT cluster_id FROM clusters WHERE domain='latin_medieval' AND canonical_form LIKE 'cimolia%'"
        ).fetchone()[0]
        w = compare_witnesses(store, int(cid))
        assert w["witness_count"] == 2
        assert w["witnesses"][0]["doc_id"] == "0035Celsus"  # earliest dated witness is the base
        ops = {t["op"] for t in w["witnesses"][1]["tokens"]}
        assert "target" in ops and ({"replace", "insert", "delete", "variant"} & ops)

        first = get_cross_lingual_bridges_cached(store)
        second = get_cross_lingual_bridges_cached(store)
        assert first["from_cache"] is False and second["from_cache"] is True
    finally:
        store.close()
