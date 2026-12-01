"""Gold-Standard Evaluation for the Cross-Lingual Matcher.

Turns "it looks right" into measurable precision / recall:

  * Gold positives  — curated Greek ↔ Arabic ↔ Latin equivalences from `CLASSICAL_ETYMONS`
                      (Dioscorides / Galen / Circa Instans scholarship) PLUS explicit
                      "Graeci X vocant" / "بالفارسية X" statements mined from the sources.
  * Gold negatives  — known phonetic look-alikes with unrelated meanings that a naive
                      skeleton matcher produced in earlier versions (regression guard).
  * Semantic check  — for every Latin attachment, does the Latin cluster's official
                      dictionary gloss agree with the bridge's known English meaning?

Results are written to `data/eval/xling_eval_latest.json` (+ a dated copy) so precision
can be tracked over time in git.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from rediscover.core.cross_lingual import (
    LATIN_ENDING_RE,
    _load_domain_clusters_light,
    gloss_compatible,
)
from rediscover.core.store import RediscoverStore
from rediscover.domains.classical_etymons import CLASSICAL_ETYMONS
from rediscover.domains.greek_ancient.normalizer import normalize_greek
from rediscover.domains.latin_medieval.normalizer import normalize_latin, to_latin_phonetic_key

# Known false pairings produced by earlier phonetic or loose-gloss versions of the matcher.
GOLD_NEGATIVES: list[tuple[str, str, str]] = [
    ("kardamomon", "certaminibus", "cardamom vs. 'contests'"),
    ("styrax", "stercus", "storax resin vs. 'dung'"),
    ("melanthion", "malunt", "black cumin vs. 'they prefer'"),
    ("basilikon", "vena", "basilic vein lexicon hint resolved to generic 'vein'"),
    ("skammonia", "scamna", "scammony vs. 'benches'"),
    ("melanthiou", "cuminum", "Nigella sativa ('black cumin') conflated with true Cuminum cyminum"),
    ("glaykiou", "papaveris", "Glaucium ('horned poppy') conflated with Papaver"),
    ("pissan", "pineis", "pitch/pine tar conflated with pine nut/tree"),
]


def _latin_stem_key(word: str) -> str:
    n = normalize_latin(word)
    st = LATIN_ENDING_RE.sub("", n) if len(n) > 5 else n
    pk = to_latin_phonetic_key(st, min_len=3) or st
    return pk[:6]


def _expected_latin_keys(latin_field: str) -> set[str]:
    keys = set()
    for tok in re.split(r"[/,\s()]+", latin_field or ""):
        if len(normalize_latin(tok)) >= 4:
            keys.add(_latin_stem_key(tok))
    return keys


def evaluate_cross_lingual(store: RediscoverStore, bridges_result: dict[str, Any]) -> dict[str, Any]:
    """Score a `compute_cross_lingual_bridges` result against gold positives/negatives."""
    by_kind: dict[str, Counter[str]] = defaultdict(Counter)
    mismatches: list[dict[str, Any]] = []
    negatives_hit: list[dict[str, Any]] = []
    neg_set = {(g, l) for g, l, _ in GOLD_NEGATIVES}
    sem_checked = sem_agree = 0
    pivot_samples: list[str] = []

    greek_to_latin_keys: dict[str, set[str]] = {}
    for gr_sc, gr_tr, lat_m, _eng, _cat, _ar in CLASSICAL_ETYMONS:
        for gtok in re.split(r"[/,\s()]+", gr_sc):
            gn = normalize_greek(gtok)
            if len(gn) >= 4:
                greek_to_latin_keys.setdefault(gn[:6], set()).update(_expected_latin_keys(lat_m))

    for b in bridges_result.get("cognate_bridges", []):
        lat = b.get("latin")
        if not lat:
            continue
        kind = b.get("latin_match_kind") or "unknown"
        g_rom = b["greek"].get("romanized", "")
        l_form = normalize_latin(lat.get("canonical_form", ""))
        if (g_rom, l_form) in neg_set:
            negatives_hit.append({"greek": g_rom, "latin": l_form})
        expected = greek_to_latin_keys.get(normalize_greek(b["greek"]["canonical_form"])[:6], set())
        lkey = _latin_stem_key(l_form)
        lexicon_ok = bool(expected) and any(lkey[:5] == e[:5] for e in expected)
        lat_gloss = (lat.get("dict_gloss") or "")
        # Primary verdict is LEXICON-based only (independent of the matcher's own gloss guard,
        # which would make a gloss-based verdict circular). English-pivot links are by design
        # NON-cognate translations, which the cognate lexicon cannot judge -> human review.
        if kind == "english_pivot":
            verdict = "needs_review"
        elif expected:
            verdict = "correct" if lexicon_ok else "incorrect"
        else:
            verdict = "unverifiable"
        by_kind[kind][verdict] += 1
        by_kind["ALL"][verdict] += 1
        # Secondary, non-circular semantic signal (skip kinds whose matching already used glosses)
        if kind in {"exact_hint", "phonetic_hint"} and lat_gloss and b.get("known_meaning"):
            sem_checked += 1
            sem_agree += int(gloss_compatible(b.get("known_meaning", ""), lat_gloss))
        if kind == "english_pivot":
            sample_str = f"{b['greek'].get('romanized','')} ↔ {lat.get('canonical_form','')} ('{lat_gloss[:40]}' ~ '{b.get('known_meaning','')[:40]}')"
            if sample_str not in pivot_samples:
                pivot_samples.append(sample_str)
        if verdict == "incorrect":
            mismatches.append(
                {
                    "greek": g_rom,
                    "arabic": b["arabic"].get("romanized", ""),
                    "latin": lat.get("canonical_form", ""),
                    "latin_gloss": lat_gloss,
                    "known_meaning": b.get("known_meaning", ""),
                    "match_kind": kind,
                }
            )

    def _prec(c: Counter[str]) -> float | None:
        judged = c["correct"] + c["incorrect"]
        return round(c["correct"] / judged, 3) if judged else None

    precision = {k: {"precision": _prec(v), **dict(v)} for k, v in by_kind.items()}

    # Recall against curated lexicon: etymons whose Greek, Arabic AND Latin forms are all live in the DB
    gr = _load_domain_clusters_light(store, "greek_ancient", limit=20000)
    la = _load_domain_clusters_light(store, "latin_medieval", limit=20000)
    gr_norms = {normalize_greek(c["canonical_form"])[:6] for c in gr}
    la_keys = {_latin_stem_key(c["canonical_form"])[:5] for c in la}
    bridged_greek = {normalize_greek(b["greek"]["canonical_form"])[:6] for b in bridges_result.get("cognate_bridges", []) if b.get("latin")}
    expected_tri, found_tri = 0, 0
    for gr_sc, _tr, lat_m, _eng, _cat, _ar in CLASSICAL_ETYMONS:
        gkeys = {normalize_greek(t)[:6] for t in re.split(r"[/,\s()]+", gr_sc) if len(normalize_greek(t)) >= 4}
        lkeys = {k[:5] for k in _expected_latin_keys(lat_m)}
        if gkeys & gr_norms and lkeys & la_keys:
            expected_tri += 1
            if gkeys & bridged_greek:
                found_tri += 1

    # Explicit synonym statements as independent primary-witness evidence
    syn_rows = store.conn.execute(
        "SELECT domain, language, COUNT(*) FROM explicit_synonyms GROUP BY domain, language"
    ).fetchall()

    return {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "bridges_total": len(bridges_result.get("cognate_bridges", [])),
        "trilingual_total": bridges_result.get("trilingual_bridge_count", 0),
        "latin_attachment_precision": precision,
        "precision_method": "Lexicon-based: Latin cluster stem must match the curated Latin equivalent of the bridge's Greek term. Bridges whose Greek term has no curated Latin equivalent are 'unverifiable' (e.g. most english_pivot links) and need human review.",
        "dictionary_gloss_agreement": {
            "checked": sem_checked,
            "agree": sem_agree,
            "rate": round(sem_agree / sem_checked, 3) if sem_checked else None,
            "note": "Independent check on exact/phonetic lexicon hits: does Lewis & Short/Wiktionary's gloss agree with the known meaning?",
        },
        "english_pivot_samples_for_review": pivot_samples[:20],
        "gold_negatives_checked": len(GOLD_NEGATIVES),
        "gold_negatives_hit": negatives_hit,
        "lexicon_trilingual_recall": {
            "expected_in_db": expected_tri,
            "found_in_top_bridges": found_tri,
            "recall": round(found_tri / expected_tri, 3) if expected_tri else None,
            "note": "Recall is bounded by the top-N bridge cut (limit_cognates) shown in the UI.",
        },
        "explicit_synonym_evidence": [
            {"domain": r[0], "language": r[1], "statements": int(r[2])} for r in syn_rows
        ],
        "incorrect_examples": mismatches[:25],
    }


def write_eval_report(report: dict[str, Any], eval_dir: Path) -> Path:
    eval_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    dated = eval_dir / f"xling_eval_{stamp}.json"
    latest = eval_dir / "xling_eval_latest.json"
    txt = json.dumps(report, ensure_ascii=False, indent=2)
    dated.write_text(txt, encoding="utf-8")
    latest.write_text(txt, encoding="utf-8")
    return latest
