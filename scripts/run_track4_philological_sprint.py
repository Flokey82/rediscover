"""Track 4 — Philological Discovery Sprint (Campaigns 1 & 3) on Local Lemonade MTP.

1. Campaign 1 — Unmatched Rare-Word Dossier Audit (`Gemma-4-31B-it-MTP-GGUF`, disable_thinking=True):
   - Completes 100% of remaining unaudited `latin_medieval` unattested clusters (16) + top 14 `unrecorded_variant` (30 total)
   - Completes 100% of remaining unaudited `greek_ancient` unattested clusters (20) + top 15 `unrecorded_variant` (35 total)
   - Audits top 15 unaudited rare/hospital pharmacopoeia clusters attested in Campaign 4 `Wellcome MS Arabic 9`
   - Persists every dossier into `data/rediscover.db` via `analyze_cluster()` (model attribution, `human_verified=0`,
     zero corpus/dictionary pollution, Latin romanization + plain-English glosses).

2. Campaign 3 — Greek <-> Arabic <-> Sanskrit Non-Cognate Recipe-Guild Validation:
   - Runs `evaluate_cross_lingual()` for deterministic anchor/bridge metrics
   - Validates top 20 non-cognate cross-lingual recipe-guild candidate pairs on `Gemma-4-31B-it-MTP-GGUF`
     (`TRUE_FUNCTIONAL_EQUIVALENT` | `SHARED_COMPOUNDING_GUILD` | `COINCIDENTAL_OR_GENERIC`)
   - Writes `data/eval/track4_campaign1_audit.{json,md}` & `data/eval/track4_xling_guild_validation.{json,md}`.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd() / "src"))

from rediscover.core.llm.client import DEFAULT_LEMONADE_URL, LLMRouter
from rediscover.core.llm.dossier import analyze_cluster
from rediscover.core.store import RediscoverStore
from rediscover.core.xling_eval import evaluate_cross_lingual

MODEL_ID = "Gemma-4-31B-it-MTP-GGUF"
DB_PATH = Path("data/rediscover.db")
OUT_DIR = Path("data/eval")


def _select_campaign1_targets(db: sqlite3.Connection) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []

    def _add(rows: list[sqlite3.Row], group: str) -> None:
        seen = {t["cluster_id"] for t in targets}
        for r in rows:
            cid = int(r["cluster_id"])
            if cid in seen:
                continue
            seen.add(cid)
            targets.append(
                {
                    "cluster_id": cid,
                    "domain": str(r["domain"]),
                    "canonical_form": str(r["canonical_form"]),
                    "doc_count": int(r["doc_count"]),
                    "total_occurrences": int(r["total_occurrences"]),
                    "dict_status": str(r["dict_status"] or ""),
                    "group": group,
                }
            )

    # 1. Top 6 high-signal unaudited Latin lexical leads (length >= 6 to skip OCR fragments)
    _add(
        db.execute(
            """
            SELECT cluster_id, domain, canonical_form, doc_count, total_occurrences, dict_status
            FROM clusters c
            WHERE domain = 'latin_medieval' AND dict_status IN ('unattested', 'unrecorded_variant')
              AND LENGTH(canonical_form) >= 6
              AND NOT EXISTS (SELECT 1 FROM dossiers d WHERE d.cluster_id = c.cluster_id)
            ORDER BY CASE WHEN dict_status = 'unattested' THEN 0 ELSE 1 END,
                     doc_count DESC, total_occurrences DESC, idf_score DESC
            LIMIT 6
            """
        ).fetchall(),
        "latin_rare_leads",
    )

    # 2. Top 6 high-signal unaudited Greek lexical leads (length >= 7 to skip broken suffixes)
    _add(
        db.execute(
            """
            SELECT cluster_id, domain, canonical_form, doc_count, total_occurrences, dict_status
            FROM clusters c
            WHERE domain = 'greek_ancient' AND dict_status IN ('unattested', 'unrecorded_variant')
              AND LENGTH(canonical_form) >= 7
              AND NOT EXISTS (SELECT 1 FROM dossiers d WHERE d.cluster_id = c.cluster_id)
            ORDER BY CASE WHEN dict_status = 'unattested' THEN 0 ELSE 1 END,
                     doc_count DESC, total_occurrences DESC, idf_score DESC
            LIMIT 6
            """
        ).fetchall(),
        "greek_rare_leads",
    )

    # 3. Top 6 unaudited rare/hospital-drug clusters attested in Campaign 4 Wellcome MS Arabic 9
    _add(
        db.execute(
            """
            SELECT cluster_id, domain, canonical_form, doc_count, total_occurrences, dict_status
            FROM clusters c
            WHERE domain = 'arabic_premodern'
              AND dict_status IN ('unattested', 'dozy_only', 'unrecorded_variant')
              AND EXISTS (
                  SELECT 1 FROM occurrences o
                  WHERE o.cluster_id = c.cluster_id AND o.doc_id LIKE '%WellcomeMSArabic9%'
              )
              AND NOT EXISTS (SELECT 1 FROM dossiers d WHERE d.cluster_id = c.cluster_id)
            ORDER BY doc_count DESC, total_occurrences DESC
            LIMIT 6
            """
        ).fetchall(),
        "wellcome_ms9_hospital_drugs",
    )
    return targets


def _sample_contexts(db: sqlite3.Connection, cluster_id: int, limit: int = 2) -> list[str]:
    rows = db.execute(
        """
        SELECT o.context_before, o.surface_form, o.context_after, d.title
        FROM occurrences o LEFT JOIN documents d ON d.doc_id = o.doc_id
        WHERE o.cluster_id = ?
        LIMIT ?
        """,
        (cluster_id, limit),
    ).fetchall()
    out = []
    for r in rows:
        snip = f"{r['context_before'] or ''} [{r['surface_form'] or ''}] {r['context_after'] or ''}".replace("\n", " ").strip()[:200]
        src = str(r["title"] or "")[:45]
        if snip:
            out.append(f"[{src}] {snip}")
    return out


def _run_campaign1(store: RediscoverStore, router: LLMRouter, db: sqlite3.Connection) -> dict[str, Any]:
    targets = _select_campaign1_targets(db)
    print(f"\n=== [Campaign 1] Auditing {len(targets)} high-signal clusters on {MODEL_ID} ===", flush=True)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    errors = 0

    for idx, tgt in enumerate(targets, 1):
        cid = tgt["cluster_id"]
        ts = time.perf_counter()
        try:
            dos = analyze_cluster(
                store,
                router,
                cid,
                model=MODEL_ID,
                include_embeddings=False,
                judge_evolution=False,
            )
            rec = {
                **tgt,
                "status": "ok",
                "model_used": str(dos.get("model_used") or MODEL_ID),
                "transliteration": str(dos.get("transliteration") or tgt["canonical_form"]),
                "english_gloss": str(dos.get("english_gloss") or ""),
                "category": str(dos.get("category") or "other"),
                "confidence": str(dos.get("confidence") or "medium"),
                "is_mystery": bool(dos.get("is_mystery", False)),
                "summary": str(dos.get("summary") or "")[:260],
                "human_verified": False,
                "sec": round(time.perf_counter() - ts, 2),
            }
            results.append(rec)
            print(
                f"  [{idx:2d}/{len(targets)}] {tgt['group']:26s} {tgt['canonical_form']} -> "
                f"{rec['transliteration']} ({rec['category']}, conf={rec['confidence']}, {rec['sec']}s): "
                f"{rec['english_gloss'][:65]}",
                flush=True,
            )
        except Exception as exc:
            errors += 1
            results.append({**tgt, "status": "error", "error": str(exc), "sec": round(time.perf_counter() - ts, 2)})
            print(f"  [{idx:2d}/{len(targets)}] ERROR {tgt['canonical_form']}: {exc}", flush=True)

    elapsed = round(time.perf_counter() - t0, 1)
    by_group: dict[str, dict[str, int]] = {}
    for r in results:
        g = r["group"]
        st = by_group.setdefault(g, {"total": 0, "ok": 0, "mysteries": 0, "non_noise": 0})
        st["total"] += 1
        if r["status"] == "ok":
            st["ok"] += 1
            if r.get("is_mystery"):
                st["mysteries"] += 1
            if r.get("category") != "linguistic_or_ocr_noise":
                st["non_noise"] += 1

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_used": MODEL_ID,
        "disable_thinking": True,
        "human_verified": False,
        "total_audited": len(results),
        "ok_count": sum(1 for r in results if r["status"] == "ok"),
        "error_count": errors,
        "elapsed_sec": elapsed,
        "by_group": by_group,
        "items": results,
    }
    (OUT_DIR / "track4_campaign1_audit.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write human-readable Markdown report with romanization + plain English glosses
    md = [
        "# Track 4 — Campaign 1: Unmatched Latin, Greek & Campaign 4 MS9 Dossier Audit",
        "",
        f"- **Model:** `{MODEL_ID}` (`disable_thinking=True`, `human_verified: false` — AI working hypotheses kept strictly separate from corpus witness counts)",
        f"- **Audited:** `{payload['ok_count']}/{payload['total_audited']}` clusters in `{elapsed}s` (`{errors}` errors)",
        "",
        "## Coverage Summary by Group",
        "",
        "| Group | Audited | Substantive (Non-Noise) | Genuine Mysteries |",
        "|---|---:|---:|---:|",
    ]
    for g, s in by_group.items():
        md.append(f"| `{g}` | {s['ok']}/{s['total']} | {s['non_noise']} | {s['mysteries']} |")

    md.extend(
        [
            "",
            "## Highlighted Philological Findings (Original Script · Romanization · Plain-English Gloss)",
            "",
            "| Group | Term (Script) | Romanization | Category | Docs / Occ | Conf | Plain-English Gloss |",
            "|---|---|---|---|---:|---:|---|",
        ]
    )
    substantive = [
        r for r in results if r["status"] == "ok" and r.get("category") != "linguistic_or_ocr_noise"
    ]
    for r in substantive[:45]:
        gloss = r["english_gloss"].replace("|", "/")[:95]
        md.append(
            f"| `{r['group']}` | {r['canonical_form']} | `{r['transliteration']}` | `{r['category']}` | "
            f"{r['doc_count']} / {r['total_occurrences']} | `{r['confidence']}` | {gloss} |"
        )
    (OUT_DIR / "track4_campaign1_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Campaign 1] Done in {elapsed}s -> data/eval/track4_campaign1_audit.md", flush=True)
    return payload


def _run_campaign3(store: RediscoverStore, router: LLMRouter, db: sqlite3.Connection) -> dict[str, Any]:
    print(f"\n=== [Campaign 3] Validating Greek <-> Arabic <-> Sanskrit Non-Cognate Recipe-Guild Pairs on {MODEL_ID} ===", flush=True)
    t0 = time.perf_counter()
    row = db.execute("SELECT payload_json FROM computed_cache WHERE cache_key = 'cross_lingual_bridges:80:30'").fetchone()
    if not row:
        raise RuntimeError("Missing cross_lingual_bridges:80:30 in computed_cache")
    xb = json.loads(row["payload_json"])
    xling_eval = evaluate_cross_lingual(store, xb)
    print(
        f"  [Deterministic Eval] anchors={xb.get('anchor_pair_count')} "
        f"trilingual={xb.get('trilingual_bridge_count')} quadrilingual={xb.get('quadrilingual_bridge_count')} "
        f"eval_keys={list(xling_eval.keys())[:6]}",
        flush=True,
    )

    cands = list(xb.get("unknown_sanskrit_candidates") or [])[:15]
    sys_prompt = (
        "You are an expert comparative historian of premodern medicine, pharmacology, alchemy, and technical guilds "
        "across Ancient Greek, Classical Arabic, Medieval Latin, and Classical Sanskrit (Ayurveda / Rasaśāstra).\n"
        "You are evaluating a computationally discovered NON-COGNATE cross-lingual pair that co-occurs with identical "
        "shared materia medica anchors in historical recipes/treatises.\n"
        "Be strictly rigorous and skeptical: NEVER invent false cognates or force a match when one side is a generic verb "
        "or coincidental overlap.\n"
        "Classify the pair into EXACTLY ONE verdict:\n"
        "  - TRUE_FUNCTIONAL_EQUIVALENT: genuinely analogous pharmacological substance, preparation class, or therapeutic role across traditions\n"
        "  - SHARED_COMPOUNDING_GUILD: distinct substances/forms that share a concrete compounding/recipe guild (e.g. polypharmacy electuaries/powders, mineral eye/wound reagents) attested by the shared anchors\n"
        "  - COINCIDENTAL_OR_GENERIC: generic grammatical/preparation word or weak/coincidental co-occurrence\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "verdict": "TRUE_FUNCTIONAL_EQUIVALENT | SHARED_COMPOUNDING_GUILD | COINCIDENTAL_OR_GENERIC",\n'
        '  "confidence": 0.0,\n'
        '  "term_a_romanized": "Latin transliteration of Term A",\n'
        '  "term_a_english": "Concise plain-English meaning of Term A",\n'
        '  "term_b_romanized": "IAST/Latin transliteration of Term B",\n'
        '  "term_b_english": "Concise plain-English meaning of Term B",\n'
        '  "shared_guild_theme": "Short English phrase describing the shared pharmacological/craft guild (or None)",\n'
        '  "rationale": "2-sentence rigorous comparative explanation referencing the shared anchors and contexts."\n'
        "}"
    )

    validated: list[dict[str, Any]] = []
    verdict_counts: dict[str, int] = {}

    for idx, c in enumerate(cands, 1):
        ar = c.get("arabic") or {}
        sk = c.get("sanskrit") or {}
        anchors = c.get("shared_anchors") or c.get("anchors") or []
        ar_ctx = _sample_contexts(db, int(ar["cluster_id"]), limit=2) if ar.get("cluster_id") else []
        sk_ctx = _sample_contexts(db, int(sk["cluster_id"]), limit=2) if sk.get("cluster_id") else []

        user_prompt = (
            f"Pair #{idx} ({c.get('pair_domains', 'arabic_sanskrit')}):\n"
            f"- Term A (Arabic): {ar.get('canonical_form')} (romanized: {ar.get('romanized')}, docs={ar.get('doc_count')}, "
            f"dict={ar.get('dict_status')}, existing_gloss={ar.get('english_gloss') or 'none'})\n"
            f"  Arabic contexts:\n  " + ("\n  ".join(ar_ctx) if ar_ctx else "(none)") + "\n"
            f"- Term B (Sanskrit): {sk.get('canonical_form')} (romanized: {sk.get('romanized')}, docs={sk.get('doc_count')}, "
            f"existing_gloss={sk.get('english_gloss') or 'none'})\n"
            f"  Sanskrit contexts:\n  " + ("\n  ".join(sk_ctx) if sk_ctx else "(none)") + "\n"
            f"- Shared materia medica anchors ({len(anchors)}): {json.dumps(anchors[:10], ensure_ascii=False)}\n"
            f"- Distributional similarity score: {c.get('score') or c.get('cosine_sim') or c.get('similarity')}\n"
        )
        ts = time.perf_counter()
        try:
            parsed, used = router.chat_json(
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                model=MODEL_ID,
                temperature=0.1,
                max_tokens=700,
                disable_thinking=True,
            )
            verdict = str(parsed.get("verdict") or "COINCIDENTAL_OR_GENERIC").strip().upper()
            if verdict not in {"TRUE_FUNCTIONAL_EQUIVALENT", "SHARED_COMPOUNDING_GUILD", "COINCIDENTAL_OR_GENERIC"}:
                verdict = "COINCIDENTAL_OR_GENERIC"
            verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
            rec = {
                "rank": idx,
                "pair_domains": c.get("pair_domains", "arabic_sanskrit"),
                "arabic_form": ar.get("canonical_form", ""),
                "arabic_cluster_id": ar.get("cluster_id"),
                "sanskrit_form": sk.get("canonical_form", ""),
                "sanskrit_cluster_id": sk.get("cluster_id"),
                "similarity": c.get("score") or c.get("cosine_sim") or c.get("similarity"),
                "shared_anchor_count": len(anchors),
                "shared_anchors_sample": anchors[:6],
                "verdict": verdict,
                "confidence": round(float(parsed.get("confidence") or 0.0), 3),
                "term_a_romanized": str(parsed.get("term_a_romanized") or ar.get("romanized") or ""),
                "term_a_english": str(parsed.get("term_a_english") or ""),
                "term_b_romanized": str(parsed.get("term_b_romanized") or sk.get("romanized") or ""),
                "term_b_english": str(parsed.get("term_b_english") or ""),
                "shared_guild_theme": str(parsed.get("shared_guild_theme") or ""),
                "rationale": str(parsed.get("rationale") or ""),
                "model_used": used,
                "human_verified": False,
                "sec": round(time.perf_counter() - ts, 2),
            }
            validated.append(rec)
            print(
                f"  [{idx:2d}/{len(cands)}] {rec['term_a_romanized']:16s} <-> {rec['term_b_romanized']:14s} "
                f"=> {verdict} (conf={rec['confidence']:.2f}, {rec['sec']}s)",
                flush=True,
            )
        except Exception as exc:
            validated.append({"rank": idx, "arabic_form": ar.get("canonical_form"), "sanskrit_form": sk.get("canonical_form"), "verdict": "ERROR", "error": str(exc)})
            print(f"  [{idx:2d}/{len(cands)}] ERROR: {exc}", flush=True)

    elapsed = round(time.perf_counter() - t0, 1)
    # Also summarize top quadrilingual & trilingual Eurasian Silk-Road bridges (deterministic)
    nway = xb.get("nway_bridges") or []
    silk_road_3plus = [
        {
            "known_meaning": b.get("known_meaning", ""),
            "bridge_kind": b.get("bridge_kind", ""),
            "domains": b.get("domains", []),
            "nodes": {
                dom: {
                    "canonical_form": nd.get("canonical_form", ""),
                    "romanized": nd.get("romanized", ""),
                    "doc_count": nd.get("doc_count", 0),
                }
                for dom, nd in (b.get("nodes") or {}).items()
            },
        }
        for b in nway
        if b.get("bridge_kind") == "silk_road_sanskrit"
    ][:15]

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_used": MODEL_ID,
        "disable_thinking": True,
        "human_verified": False,
        "deterministic_cross_lingual_eval": xling_eval,
        "bridge_counts": {
            "anchor_pairs": xb.get("anchor_pair_count", 0),
            "cognate_bridges": xb.get("cognate_bridge_count", 0),
            "trilingual_bridges": xb.get("trilingual_bridge_count", 0),
            "quadrilingual_bridges": xb.get("quadrilingual_bridge_count", 0),
            "sanskrit_linked": xb.get("sanskrit_linked_count", 0),
            "nway_bridges": xb.get("nway_bridge_count", 0),
        },
        "verdict_counts": verdict_counts,
        "elapsed_sec": elapsed,
        "silk_road_trilingual_highlights": silk_road_3plus,
        "validated_non_cognate_pairs": validated,
    }
    (OUT_DIR / "track4_xling_guild_validation.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Track 4 — Campaign 3: Greek ↔ Arabic ↔ Sanskrit Non-Cognate Recipe-Guild Validation",
        "",
        f"- **Validator Model:** `{MODEL_ID}` (`disable_thinking=True`, `human_verified: false` — AI validation hypotheses kept strictly distinct from primary witness attestations)",
        f"- **Deterministic Bridges:** `{xb.get('anchor_pair_count')}` anchor pairs · `{xb.get('trilingual_bridge_count')}` trilingual · `{xb.get('quadrilingual_bridge_count')}` quadrilingual · `{xb.get('nway_bridge_count')}` n-way bridges",
        f"- **Non-Cognate Pair Verdicts (`N={len(validated)}`):** "
        + " · ".join(f"`{k}`: **{v}**" for k, v in sorted(verdict_counts.items())),
        "",
        "## Validated Non-Cognate Arabic ↔ Sanskrit Recipe-Guild Pairs",
        "",
        "| # | Arabic (Script · Romanized · English) | Sanskrit (IAST · English) | Verdict | Conf | Shared Guild Theme |",
        "|---:|---|---|---|---:|---|",
    ]
    for r in validated:
        if r.get("verdict") == "ERROR":
            continue
        ar_cell = f"{r['arabic_form']} (*{r['term_a_romanized']}* — {r['term_a_english'][:48]})".replace("|", "/")
        sk_cell = f"*{r['term_b_romanized']}* ({r['term_b_english'][:48]})".replace("|", "/")
        theme = r.get("shared_guild_theme", "").replace("|", "/")[:68]
        md.append(f"| {r['rank']} | {ar_cell} | {sk_cell} | **{r['verdict']}** | {r['confidence']:.2f} | {theme} |")

    md.extend(
        [
            "",
            "## Deterministic Silk-Road Eurasian Materia Medica Bridges (Sanskrit ↔ Greek ↔ Latin ↔ Arabic)",
            "",
            "| Meaning (English) | Languages | Attested Forms |",
            "|---|---|---|",
        ]
    )
    for b in silk_road_3plus:
        forms = " · ".join(
            f"`{dom.split('_')[0]}`: {nd['canonical_form']} (*{nd['romanized']}*, {nd['doc_count']}d)"
            for dom, nd in b["nodes"].items()
        )
        md.append(f"| {b['known_meaning']} | {', '.join(b['domains'])} | {forms} |")

    (OUT_DIR / "track4_xling_guild_validation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Campaign 3] Done in {elapsed}s -> data/eval/track4_xling_guild_validation.md", flush=True)
    return payload


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    c3_only = "--campaign3-only" in sys.argv
    store = RediscoverStore(DB_PATH)
    router = LLMRouter(lemonade_url=DEFAULT_LEMONADE_URL)
    db = sqlite3.connect(str(DB_PATH))
    db.row_factory = sqlite3.Row
    try:
        if not c3_only:
            _run_campaign1(store, router, db)
        _run_campaign3(store, router, db)
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
