"""Bridges Experimental Layer 2 Post-OCR to Translators, Explorer Search & Human Feedback.

Provides three zero-contamination integration primitives:
  1. `build_translator_glossary_hint(res)` — compact diplomatic-safe glossary block
     for Layer 2 EN/DE archival translators (improves reading clarity without altering Layer 1).
  2. `build_search_alias_map(res)` — dual-index mapping from normalized Layer 2 corrected
     words back to diplomatic Layer 1 surface tokens, pages, and pixel bboxes.
  3. `group_recurring_spans(res)` + `record_human_review(...)` — bulk triage grouping
     and rebuild-proof `data/curation/postcorr_reviews.jsonl` human verification vault
     that updates `ConfusionModel` STRICTLY on `human_verified: true` scholar reviews
     (zero OCR feedback loop!).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rediscover.ocr.postcorr import (
    ConfusionModel,
    PostCorrResult,
    PostCorrSpan,
    normalize_surface,
)

POSTCORR_L2_SCHEMA_VERSION = "postcorr_l2_v1"
POSTCORR_ENGINE_VERSION = "v1.0"
CANONICAL_BUNDLE_FILES = (
    "manifest.json",
    "postcorr_spans.jsonl",
    "layer2_reading.txt",
    "layer2_pages_patched.jsonl",
    "layer2_choice.tei.xml",
    "translator_hints.txt",
    "search_aliases.json",
    "confusion_radar.json",
    "POSTCORR_REPORT.md",
)


def build_translator_glossary_hint(
    result: PostCorrResult,
    max_items: int = 40,
    include_proposed_min_prob: float = 0.80,
) -> str:
    """Emit a concise, diplomatic-safe glossary block for Layer 2 EN/DE translator prompts."""
    seen: set[tuple[str, str]] = set()
    rows: list[str] = []
    # Sort highest-confidence & auto_high items first
    ranked = sorted(
        result.spans,
        key=lambda sp: (
            0 if sp.tier in {"auto_high", "auto_high_ai_verified"} else 1,
            -sp.probability,
        ),
    )
    for sp in ranked:
        if sp.tier == "abstain":
            continue
        if sp.tier == "proposed" and sp.probability < include_proposed_min_prob:
            continue
        key = (sp.original.strip(), sp.best_text.strip())
        if not key[0] or not key[1] or key in seen:
            continue
        seen.add(key)
        tag = "abbrev" if sp.action == "abbrev" else f"likely OCR fix, p={sp.probability:.2f}"
        rows.append(f"- `{sp.original}` -> `{sp.best_text}` ({tag})")
        if len(rows) >= max_items:
            break

    if not rows:
        return ""
    return (
        "Layer 2 Experimental Post-OCR Reading Hints (unverified statistical suggestions; "
        "prefer context if ambiguous, never drop authentic proper names):\n"
        + "\n".join(rows)
    )


def build_search_alias_map(
    result: PostCorrResult,
    include_proposed: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Build dual-index search aliases mapping Layer 2 corrected terms -> Layer 1 witnesses."""
    aliases: dict[str, list[dict[str, Any]]] = defaultdict(list)
    allowed = {"auto_high", "auto_high_ai_verified"}
    if include_proposed:
        allowed.add("proposed")

    for sp in result.spans:
        if sp.tier not in allowed:
            continue
        prof = sp.routed_profile or result.profile
        for tok in sp.best_text.split():
            norm_k = normalize_surface(tok, prof)
            if len(norm_k) < 2:
                continue
            aliases[norm_k].append(
                {
                    "diplomatic": sp.original,
                    "corrected": sp.best_text,
                    "action": sp.action,
                    "tier": sp.tier,
                    "probability": sp.probability,
                    "page_num": sp.page_num,
                    "line_idx": sp.line_idx,
                    "bbox": sp.bbox,
                    "human_verified": sp.human_verified,
                }
            )
    return dict(aliases)


def group_recurring_spans(
    spans: list[dict[str, Any]] | list[PostCorrSpan],
    limit: int = 80,
) -> list[dict[str, Any]]:
    """Group identical `(original, best_text, action)` proposals for 1-click bulk triage."""
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for sp in spans:
        row = sp if isinstance(sp, dict) else {
            "line_idx": sp.line_idx,
            "token_start": sp.token_start,
            "token_end": sp.token_end,
            "original": sp.original,
            "best_text": sp.best_text,
            "action": sp.action,
            "tier": sp.tier,
            "probability": sp.probability,
            "margin": sp.margin,
            "page_num": sp.page_num,
            "page_image_path": sp.page_image_path,
            "routed_profile": sp.routed_profile,
            "mean_char_conf": sp.mean_char_conf,
            "bbox": sp.bbox,
            "ops": sp.candidates[0].ops if sp.candidates else [],
            "tiebreaker_verdict": sp.tiebreaker_verdict,
            "human_verified": sp.human_verified,
        }
        if row.get("tier") == "abstain":
            continue
        k = (str(row.get("original", "")), str(row.get("best_text", "")), str(row.get("action", "sub")))
        buckets[k].append(row)

    groups: list[dict[str, Any]] = []
    for (orig, best, action), items in buckets.items():
        tiers = {str(it.get("tier", "")) for it in items}
        max_p = max(float(it.get("probability", 0.0)) for it in items)
        ops = items[0].get("ops") or (items[0].get("candidates", [{}])[0].get("ops", []) if items[0].get("candidates") else [])
        groups.append(
            {
                "group_id": f"{action}|{orig}|{best}",
                "original": orig,
                "best_text": best,
                "action": action,
                "count": len(items),
                "max_probability": round(max_p, 4),
                "tiers": sorted(tiers),
                "ops": ops,
                "profile": items[0].get("routed_profile") or items[0].get("profile", ""),
                "samples": [
                    {
                        "page_num": it.get("page_num"),
                        "line_idx": it.get("line_idx"),
                        "bbox": it.get("bbox"),
                        "page_image_path": it.get("page_image_path", ""),
                        "mean_char_conf": it.get("mean_char_conf"),
                        "probability": it.get("probability"),
                        "tier": it.get("tier"),
                        "tiebreaker_verdict": it.get("tiebreaker_verdict", ""),
                    }
                    for it in items[:8]
                ],
            }
        )
    groups.sort(key=lambda g: (0 if "auto_high" in g["tiers"] or "auto_high_ai_verified" in g["tiers"] else 1, -g["count"], -g["max_probability"]))
    return groups[:limit]


def record_human_review(
    *,
    pilot_id: str,
    original: str,
    proposed: str,
    verdict: str,  # accept | reject | edit
    profile: str,
    human_text: str = "",
    action: str = "sub",
    count: int = 1,
    notes: str = "",
    data_root: Path | None = None,
    confusion_path: Path | None = None,
) -> dict[str, Any]:
    """Persist a human-verified Layer 2 review & update ConfusionModel strictly on verified pairs.

    Zero OCR feedback loop: ONLY explicit human-verified (`human_verified=True`)
    `accept` or `edit` verdicts ever update `ConfusionModel`.
    """
    root = data_root or Path("data")
    vault_fp = root / "curation" / "postcorr_reviews.jsonl"
    vault_fp.parent.mkdir(parents=True, exist_ok=True)

    verdict_norm = verdict.strip().lower()
    if verdict_norm not in {"accept", "reject", "edit"}:
        raise ValueError(f"Unsupported verdict: {verdict}")

    final_gt = (
        proposed if verdict_norm == "accept" else (human_text.strip() if verdict_norm == "edit" else original)
    )
    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pilot_id": pilot_id,
        "profile": profile,
        "action": action,
        "original": original,
        "proposed": proposed,
        "verdict": verdict_norm,
        "human_gt": final_gt,
        "count": max(1, int(count)),
        "notes": notes,
        "human_verified": True,
    }
    with vault_fp.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    cm_updated = False
    cm_target = confusion_path or (root / "eval" / "postcorr_confusions" / f"human_verified_{profile}.json")
    if verdict_norm in {"accept", "edit"} and final_gt and original:
        if cm_target.exists():
            cm = ConfusionModel.load(cm_target)
        else:
            cm = ConfusionModel.with_priors(profile, model_id="human_verified_feedback")
        cm.update_from_page_pairs([(original, final_gt)], weight=float(max(1, min(10, count))))
        cm.save(cm_target)
        cm_updated = True

    return {
        "ok": True,
        "record": record,
        "vault_path": str(vault_fp),
        "confusion_updated": cm_updated,
        "confusion_path": str(cm_target) if cm_updated else "",
    }


def load_human_reviews(data_root: Path | None = None, pilot_id: str | None = None) -> list[dict[str, Any]]:
    root = data_root or Path("data")
    vault_fp = root / "curation" / "postcorr_reviews.jsonl"
    if not vault_fp.exists():
        return []
    out: list[dict[str, Any]] = []
    for ln in vault_fp.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            row = json.loads(ln)
            if pilot_id is None or row.get("pilot_id") == pilot_id:
                out.append(row)
        except Exception:
            continue
    return out


def _sha256_file(path: Path | None) -> str:
    if path is None or not path.exists() or not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def build_patched_pages_rows(
    result: PostCorrResult,
    *,
    record_id: str = "",
    input_path: Path | None = None,
    max_pages: int | None = None,
) -> list[dict[str, Any]]:
    """Build canonical per-page Layer 1 diplomatic <-> Layer 2 Tier-A patched rows (`postcorr_l2_v1`).

    Maps each non-blank page in `pages_ocr.jsonl` (or `.ocr.json` / `.txt`) 1:1 against
    `result.layer2_reading_text` lines without ever mutating Layer 1.
    """
    dip_lines = result.diplomatic_text.splitlines()
    pat_lines = result.layer2_reading_text.splitlines()
    if len(pat_lines) < len(dip_lines):
        pat_lines.extend(dip_lines[len(pat_lines) :])

    # Index span counts by line_idx for exact per-page audit totals
    tier_a_by_line: Counter[int] = Counter()
    tier_b_by_line: Counter[int] = Counter()
    abbrev_by_line: Counter[int] = Counter()
    prof_by_line: dict[int, str] = {}
    for sp in result.spans:
        if sp.routed_profile and sp.line_idx not in prof_by_line:
            prof_by_line[sp.line_idx] = sp.routed_profile
        if sp.action == "abbrev":
            abbrev_by_line[sp.line_idx] += 1
        elif sp.tier in {"auto_high", "auto_high_ai_verified"}:
            tier_a_by_line[sp.line_idx] += 1
        elif sp.tier == "proposed":
            tier_b_by_line[sp.line_idx] += 1

    rows: list[dict[str, Any]] = []
    if input_path is not None and input_path.exists() and input_path.name.lower().endswith(".jsonl"):
        line_cursor = 0
        pages_seen = 0
        with input_path.open(encoding="utf-8") as fh:
            for raw_row in fh:
                if not raw_row.strip():
                    continue
                pg = json.loads(raw_row)
                if pg.get("is_blank"):
                    continue
                pages_seen += 1
                if max_pages is not None and pages_seen > max_pages:
                    break

                pg_lines = pg.get("lines") or []
                if pg_lines and isinstance(pg_lines[0], dict):
                    n_nonempty = sum(1 for ld in pg_lines if str(ld.get("text", "") or "").strip())
                else:
                    n_nonempty = sum(1 for ln in str(pg.get("text", "") or "").splitlines() if ln.strip())

                start = line_cursor
                end = min(len(dip_lines), line_cursor + n_nonempty)
                line_cursor = end

                p_dip = "\n".join(dip_lines[start:end]) if n_nonempty else str(pg.get("text", "") or "")
                p_pat = "\n".join(pat_lines[start:end]) if n_nonempty else p_dip
                n_a = sum(tier_a_by_line[li] for li in range(start, end))
                n_b = sum(tier_b_by_line[li] for li in range(start, end))
                n_ab = sum(abbrev_by_line[li] for li in range(start, end))
                rprof = next((prof_by_line[li] for li in range(start, end) if li in prof_by_line), result.profile)

                pnum = int(pg.get("page_1based", pg.get("canvas_index", pg.get("canvas_idx", pg.get("page_num", pages_seen)))))
                rows.append(
                    {
                        "schema_version": POSTCORR_L2_SCHEMA_VERSION,
                        "postcorr_engine": POSTCORR_ENGINE_VERSION,
                        "record_id": str(pg.get("record_id") or record_id),
                        "page_1based": pnum,
                        "canvas_id": str(pg.get("canvas_id") or ""),
                        "viewer_url": str(pg.get("viewer_url") or ""),
                        "routed_profile": rprof,
                        "text_diplomatic": p_dip,
                        "text_patched": p_pat,
                        "n_patches_applied": n_a,
                        "n_proposed_tier_b": n_b,
                        "n_abbrev_detected": n_ab,
                        "human_verified": False,
                    }
                )
        return rows

    # Fallback for `.ocr.json` or `.txt`: single-document or span-grouped record
    n_a = sum(tier_a_by_line.values())
    n_b = sum(tier_b_by_line.values())
    n_ab = sum(abbrev_by_line.values())
    rows.append(
        {
            "schema_version": POSTCORR_L2_SCHEMA_VERSION,
            "postcorr_engine": POSTCORR_ENGINE_VERSION,
            "record_id": record_id or (input_path.stem if input_path else "document"),
            "page_1based": 1,
            "canvas_id": "",
            "viewer_url": "",
            "routed_profile": result.profile,
            "text_diplomatic": result.diplomatic_text,
            "text_patched": result.layer2_reading_text,
            "n_patches_applied": n_a,
            "n_proposed_tier_b": n_b,
            "n_abbrev_detected": n_ab,
            "human_verified": False,
        }
    )
    return rows


def write_postcorr_bundle(
    result: PostCorrResult,
    out_dir: Path,
    *,
    record_id: str = "",
    title: str = "",
    input_path: Path | None = None,
    vocab_size: int = 0,
    elapsed_sec: float = 0.0,
    max_pages: int | None = None,
    tiebreaker_summary: dict[str, Any] | None = None,
    include_proposed_tei: bool = False,
    hints_max_items: int = 40,
    hints_min_prob: float = 0.80,
    public_safe: bool = True,
) -> dict[str, Any]:
    """Write the canonical Rediscover `postcorr_l2_v1` Layer 2 standoff & patched-reading bundle.

    Every agent and pipeline MUST use this exporter so published Layer 2 Post-OCR bundles share
    an identical directory layout, JSONL/TEI schema, provenance headers, and zero-path-leak guarantee.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_id = record_id or (input_path.parent.name if input_path and input_path.name == "pages_ocr.jsonl" else (input_path.stem if input_path else "document"))
    src_sha256 = _sha256_file(input_path)
    src_label = input_path.name if (public_safe and input_path is not None) else (str(input_path) if input_path else "")

    # 1. Canonical postcorr_spans.jsonl (strip local page_image_path when public_safe=True)
    span_lines: list[str] = []
    for sp in result.spans:
        if sp.tier == "abstain":
            continue
        row = asdict(sp)
        row["schema_version"] = POSTCORR_L2_SCHEMA_VERSION
        row["postcorr_engine"] = POSTCORR_ENGINE_VERSION
        row["record_id"] = rec_id
        row["profile"] = sp.routed_profile or result.profile
        row["language"] = result.language
        row["model_id"] = result.model_id
        row["human_verified"] = bool(sp.human_verified)
        if public_safe:
            row["page_image_path"] = ""
        span_lines.append(json.dumps(row, ensure_ascii=False))
    (out_dir / "postcorr_spans.jsonl").write_text("\n".join(span_lines) + ("\n" if span_lines else ""), encoding="utf-8")

    # 2. Full-volume Tier-A (+ AI-verified) patched reading view (Layer 1 remains untouched)
    result.rebuild_reading_text()
    (out_dir / "layer2_reading.txt").write_text(result.layer2_reading_text, encoding="utf-8")

    # 3. Canonical per-page Layer 1 <-> Layer 2 patched witness JSONL
    page_rows = build_patched_pages_rows(result, record_id=rec_id, input_path=input_path, max_pages=max_pages)
    (out_dir / "layer2_pages_patched.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in page_rows) + ("\n" if page_rows else ""),
        encoding="utf-8",
    )

    # 4. Standards-compliant TEI P5 <choice> (<sic>/<corr> + <abbr>/<expan>)
    (out_dir / "layer2_choice.tei.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body><p>\n'
        + result.to_tei_choice_lines(include_proposed=include_proposed_tei)
        + "\n</p></body></text></TEI>\n",
        encoding="utf-8",
    )

    # 5. Diplomatic-safe reading hints for Layer 2 EN/DE LLM prompts (Hints Mode)
    hints_txt = build_translator_glossary_hint(
        result, max_items=hints_max_items, include_proposed_min_prob=hints_min_prob
    )
    (out_dir / "translator_hints.txt").write_text(hints_txt + ("\n" if hints_txt else ""), encoding="utf-8")
    hint_lines = [ln for ln in hints_txt.splitlines() if ln.startswith("- ")]

    # 6. Dual-index Explorer search aliases
    aliases = build_search_alias_map(result, include_proposed=False)
    (out_dir / "search_aliases.json").write_text(json.dumps(aliases, ensure_ascii=False, indent=2), encoding="utf-8")

    # 7. Confusion radar & manifest
    radar = result.confusion_radar(limit=25)
    tier_a = [sp for sp in result.spans if sp.tier in {"auto_high", "auto_high_ai_verified"}]
    tier_b = [sp for sp in result.spans if sp.tier == "proposed"]
    abbrevs = [sp for sp in result.spans if sp.action == "abbrev"]
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    summary: dict[str, Any] = {
        "schema_version": POSTCORR_L2_SCHEMA_VERSION,
        "postcorr_engine": POSTCORR_ENGINE_VERSION,
        "record_id": rec_id,
        "title": title,
        "input": src_label,
        "layer1_source_sha256": src_sha256,
        "public_safe": public_safe,
        "profile": result.profile,
        "language": result.language,
        "model_id": result.model_id,
        "human_verified": False,
        "elapsed_sec": round(float(elapsed_sec), 2),
        "lexicon_vocab": int(vocab_size),
        "tier_a_count": len(tier_a),
        "tier_b_count": len(tier_b),
        "abbrev_count": len(abbrevs),
        "translator_hint_count": len(hint_lines),
        "search_alias_terms": len(aliases),
        "pages_patched_rows": len(page_rows),
        "stats": result.stats,
        "tiebreaker": tiebreaker_summary,
        "confusion_radar": radar,
        "files": list(CANONICAL_BUNDLE_FILES),
        "created_at_utc": created_at,
    }
    (out_dir / "confusion_radar.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 8. Human-readable POSTCORR_REPORT.md
    md = [
        f"# Experimental Layer 2 Post-OCR Report (`{POSTCORR_ENGINE_VERSION}` · `{POSTCORR_L2_SCHEMA_VERSION}`) — `{rec_id}`",
        "",
        f"> **{title or rec_id}** · Canonical Layer 2 standoff & Tier-A patched overlay (`human_verified: false`). Layer 1 diplomatic transcription untouched.",
        "",
        f"- **Profile / Language:** `{result.profile}` / `{result.language}`",
        f"- **Lexicon Vocab (non-OCR):** `{vocab_size:,}` forms · **Search Alias Terms:** `{len(aliases)}`",
        f"- **Pages / Lines / Tokens:** `{result.stats.get('pages_scanned', len(page_rows))}` pp · `{result.stats.get('lines_scanned', '-')}` lines (`{result.stats.get('lines_with_char_conf', 0)}` with live char conf) · `{result.stats.get('total_tokens', 0):,}` tokens",
        f"- **Tier A (Applied to Patched Reading):** `{len(tier_a)}` · **Tier B (Proposed):** `{len(tier_b)}` · **Abbrevs:** `{len(abbrevs)}` · **Translator Hints:** `{len(hint_lines)}` · **Runtime:** `{elapsed_sec:.2f}s`",
    ]
    if tiebreaker_summary:
        md.append(
            f"- **Closed-Set Tie-Breaker (`{tiebreaker_summary.get('model_used', '')}`):** "
            f"evaluated=`{tiebreaker_summary['evaluated']}` · promoted=`{tiebreaker_summary['promoted_ai_verified']}` · "
            f"kept_orig=`{tiebreaker_summary['kept_original']}` · abstained=`{tiebreaker_summary['abstained']}` · "
            f"vision_crops=`{tiebreaker_summary['vision_crops_used']}`"
        )
    md.extend(["", "## HTR Failure Radar (Top Recurring Edit Ops)", "", "| Edit Op | Count |", "|---|---:|"])
    for row in radar[:15]:
        md.append(f"| `{row['op']}` | {row['count']} |")

    md.append("\n## Sample Tier-A (`auto_high` & `auto_high_ai_verified`) Patches\n")
    md.append("| Page | Route | Tier | Action | Diplomatic (L1) | Patched (L2) | Prob | Mean Conf | Ops / Tie-Breaker |")
    md.append("|---:|---|---|---|---|---|---:|---:|---|")
    for sp in tier_a[:30]:
        ops = ", ".join(sp.candidates[0].ops) if sp.candidates else ""
        if sp.tiebreaker_verdict:
            ops = f"{ops} [AI: {sp.tiebreaker_verdict}]".strip()
        mc = f"{sp.mean_char_conf:.2f}" if sp.mean_char_conf is not None else "—"
        md.append(
            f"| {sp.page_num if sp.page_num is not None else '—'} | `{sp.routed_profile or result.profile}` | `{sp.tier}` | "
            f"`{sp.action}` | `{sp.original}` | `{sp.best_text}` | {sp.probability:.2f} | {mc} | `{ops}` |"
        )

    md.append("\n## Sample Tier-B (`proposed` & `abbrev`) Candidates\n")
    md.append("| Page | Route | Action | Diplomatic (L1) | Top Candidates (Prob) | Mean Conf |")
    md.append("|---:|---|---|---|---|---:|")
    for sp in tier_b[:25]:
        cstr = " / ".join(f"`{c.text}` ({c.probability:.2f})" for c in sp.candidates[:3])
        mc = f"{sp.mean_char_conf:.2f}" if sp.mean_char_conf is not None else "—"
        md.append(
            f"| {sp.page_num if sp.page_num is not None else '—'} | `{sp.routed_profile or result.profile}` | "
            f"`{sp.action}` | `{sp.original}` | {cstr} | {mc} |"
        )
    (out_dir / "POSTCORR_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # 9. Atomic manifest.json written strictly last
    manifest = {k: v for k, v in summary.items() if k != "confusion_radar"}
    tmp_mf = out_dir / "manifest.json.tmp"
    tmp_mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_mf.replace(out_dir / "manifest.json")
    return summary


def assert_postcorr_public_safe(root: Path) -> None:
    """Hard release-gate assertion: reject leaked local filesystem paths or raw private emails."""
    import re

    bad_markers = ("C:\\Users", "c:\\users", "C:/Users", "c:/users", "/home/", "/mnt/c/", "sk-or-v1-")
    email_rx = re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|yahoo|outlook|hotmail|proton|gmx|web)\.[a-z]+", re.I)
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() in (".parquet", ".gz", ".zip"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for m in bad_markers:
            if m in txt:
                raise RuntimeError(f"PUBLIC_SAFE PATH/SECRET LEAK ({m}) detected in {p}")
        if email_rx.search(txt):
            raise RuntimeError(f"PUBLIC_SAFE EMAIL LEAK detected in {p}")


def write_corpus_postcorr_rollup(
    out_root: Path,
    *,
    slug: str,
    volumes_dir: Path | None = None,
    record_ids: list[str] | None = None,
    public_safe: bool = True,
) -> dict[str, Any]:
    """Build the canonical multi-volume `postcorr_l2_v1` corpus rollup & HF-Viewer-ready Parquets.

    Reads every per-volume 9-file bundle under `volumes_dir` (default `<out_root>/volumes/`) and emits:
      - `data/<slug>_pages_patched.parquet`   (for HF config `layer2_postcorr_pages`)
      - `data/<slug>_postcorr_spans.parquet`  (for HF config `layer2_postcorr_spans`)
      - `CORPUS_CONFUSION_RADAR.json`
      - `manifest.json` (written atomically last, with exact `hf_configs_yaml`)

    Raises AssertionError / RuntimeError if any volume fails §6 provenance or zero-path-leak checks.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    vdir = volumes_dir or (out_root / "volumes")
    if not vdir.exists():
        raise FileNotFoundError(f"Missing per-volume postcorr directory: {vdir}")

    if record_ids is not None:
        vol_dirs = [vdir / rid for rid in record_ids if (vdir / rid / "manifest.json").exists()]
    else:
        vol_dirs = sorted(p for p in vdir.iterdir() if p.is_dir() and (p / "manifest.json").exists())

    if not vol_dirs:
        raise RuntimeError(f"No completed postcorr_l2_v1 volume manifests found in {vdir}")

    (out_root / "data").mkdir(parents=True, exist_ok=True)

    vol_entries: list[dict[str, Any]] = []
    global_ops: Counter[str] = Counter()
    global_pairs: Counter[str] = Counter()
    global_actions: Counter[str] = Counter()
    global_routes: Counter[str] = Counter()
    page_rows: list[dict[str, Any]] = []
    span_rows: list[dict[str, Any]] = []

    for vd in vol_dirs:
        mf = json.loads((vd / "manifest.json").read_text(encoding="utf-8"))
        assert mf.get("schema_version") == POSTCORR_L2_SCHEMA_VERSION, f"Bad schema_version in {vd}"
        assert mf.get("human_verified") is False, f"Expected human_verified=False in {vd}"
        if public_safe:
            assert mf.get("public_safe") is True, f"Volume bundle not public_safe: {vd}"
        for req_f in CANONICAL_BUNDLE_FILES:
            assert (vd / req_f).exists(), f"Missing canonical file {req_f} in {vd}"

        rid = str(mf["record_id"])
        vol_entries.append(
            {
                "record_id": rid,
                "title": str(mf.get("title") or ""),
                "layer1_source_sha256": str(mf.get("layer1_source_sha256") or ""),
                "pages_patched_rows": int(mf.get("pages_patched_rows") or 0),
                "total_tokens": int((mf.get("stats") or {}).get("total_tokens") or 0),
                "tier_a_count": int(mf.get("tier_a_count") or 0),
                "tier_b_count": int(mf.get("tier_b_count") or 0),
                "abbrev_count": int(mf.get("abbrev_count") or 0),
                "search_alias_terms": int(mf.get("search_alias_terms") or 0),
                "elapsed_sec": float(mf.get("elapsed_sec") or 0.0),
            }
        )

        rad = json.loads((vd / "confusion_radar.json").read_text(encoding="utf-8"))
        for r in rad.get("confusion_radar") or []:
            global_ops[str(r["op"])] += int(r["count"])

        for ln in (vd / "layer2_pages_patched.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            pg = json.loads(ln)
            assert pg.get("human_verified") is False
            page_rows.append(
                {
                    "schema_version": POSTCORR_L2_SCHEMA_VERSION,
                    "postcorr_engine": POSTCORR_ENGINE_VERSION,
                    "record_id": rid,
                    "page_1based": int(pg.get("page_1based") or 0),
                    "canvas_id": str(pg.get("canvas_id") or ""),
                    "viewer_url": str(pg.get("viewer_url") or ""),
                    "routed_profile": str(pg.get("routed_profile") or ""),
                    "n_patches_applied": int(pg.get("n_patches_applied") or 0),
                    "n_proposed_tier_b": int(pg.get("n_proposed_tier_b") or 0),
                    "n_abbrev_detected": int(pg.get("n_abbrev_detected") or 0),
                    "human_verified": False,
                    "text_diplomatic": str(pg.get("text_diplomatic") or ""),
                    "text_patched": str(pg.get("text_patched") or ""),
                }
            )

        for ln in (vd / "postcorr_spans.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            sp = json.loads(ln)
            assert sp.get("human_verified") is False
            if public_safe:
                assert not sp.get("page_image_path"), f"Non-empty page_image_path in {vd}"
            if sp.get("tier") in {"auto_high", "auto_high_ai_verified"}:
                global_pairs[f"{sp['original']} -> {sp['best_text']}"] += 1
                global_actions[str(sp.get("action") or "")] += 1
                global_routes[str(sp.get("routed_profile") or sp.get("profile") or "")] += 1
            cands = sp.get("candidates") or []
            top_ops = ",".join((cands[0].get("ops") or []) if cands and isinstance(cands[0], dict) else [])
            span_rows.append(
                {
                    "schema_version": POSTCORR_L2_SCHEMA_VERSION,
                    "postcorr_engine": POSTCORR_ENGINE_VERSION,
                    "record_id": rid,
                    "page_num": int(sp["page_num"]) if sp.get("page_num") is not None else -1,
                    "line_idx": int(sp.get("line_idx") or 0),
                    "token_start": int(sp.get("token_start") or 0),
                    "token_end": int(sp.get("token_end") or 0),
                    "original": str(sp.get("original") or ""),
                    "best_text": str(sp.get("best_text") or ""),
                    "action": str(sp.get("action") or ""),
                    "tier": str(sp.get("tier") or ""),
                    "probability": float(sp.get("probability") or 0.0),
                    "margin": float(sp.get("margin") or 0.0),
                    "profile": str(sp.get("profile") or ""),
                    "routed_profile": str(sp.get("routed_profile") or sp.get("profile") or ""),
                    "language": str(sp.get("language") or ""),
                    "model_id": str(sp.get("model_id") or ""),
                    "top_ops": top_ops,
                    "human_verified": False,
                }
            )

    pages_pq_rel = f"data/{slug}_pages_patched.parquet"
    spans_pq_rel = f"data/{slug}_postcorr_spans.parquet"
    if page_rows:
        pq.write_table(pa.Table.from_pylist(page_rows), out_root / pages_pq_rel, compression="zstd", compression_level=6)
    if span_rows:
        pq.write_table(pa.Table.from_pylist(span_rows), out_root / spans_pq_rel, compression="zstd", compression_level=6)

    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tot_tokens = sum(v["total_tokens"] for v in vol_entries)
    tot_a = sum(v["tier_a_count"] for v in vol_entries)
    tot_b = sum(v["tier_b_count"] for v in vol_entries)
    tot_abbr = sum(v["abbrev_count"] for v in vol_entries)

    radar_obj = {
        "schema_version": POSTCORR_L2_SCHEMA_VERSION,
        "postcorr_engine": POSTCORR_ENGINE_VERSION,
        "corpus": slug,
        "public_safe": public_safe,
        "human_verified": False,
        "created_at_utc": created_at,
        "volumes": len(vol_entries),
        "pages_patched_rows": len(page_rows),
        "spans_rows": len(span_rows),
        "total_tokens": tot_tokens,
        "tier_a_total": tot_a,
        "tier_b_total": tot_b,
        "abbrev_total": tot_abbr,
        "tier_a_rate_pct": round(100.0 * tot_a / max(1, tot_tokens), 4),
        "tier_b_rate_pct": round(100.0 * tot_b / max(1, tot_tokens), 4),
        "tier_a_actions": dict(global_actions),
        "tier_a_routes": dict(global_routes),
        "top_30_edit_ops": global_ops.most_common(30),
        "top_40_tier_a_pairs": global_pairs.most_common(40),
    }
    (out_root / "CORPUS_CONFUSION_RADAR.json").write_text(
        json.dumps(radar_obj, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    hf_configs_yaml = (
        f"  - config_name: layer2_postcorr_pages\n"
        f"    data_files:\n"
        f"      - split: train\n"
        f"        path: layer2_postcorr/{pages_pq_rel}\n"
        f"  - config_name: layer2_postcorr_spans\n"
        f"    data_files:\n"
        f"      - split: train\n"
        f"        path: layer2_postcorr/{spans_pq_rel}\n"
    )
    corpus_manifest = {
        "schema_version": POSTCORR_L2_SCHEMA_VERSION,
        "postcorr_engine": POSTCORR_ENGINE_VERSION,
        "corpus": slug,
        "public_safe": public_safe,
        "human_verified": False,
        "created_at_utc": created_at,
        "volumes_count": len(vol_entries),
        "pages_patched_rows": len(page_rows),
        "spans_rows": len(span_rows),
        "total_tokens": tot_tokens,
        "tier_a_total": tot_a,
        "tier_b_total": tot_b,
        "abbrev_total": tot_abbr,
        "parquet_files": [pages_pq_rel, spans_pq_rel],
        "hf_configs": {
            "layer2_postcorr_pages": f"layer2_postcorr/{pages_pq_rel}",
            "layer2_postcorr_spans": f"layer2_postcorr/{spans_pq_rel}",
        },
        "hf_configs_yaml": hf_configs_yaml,
        "volumes": vol_entries,
    }
    tmp_cm = out_root / "manifest.json.tmp"
    tmp_cm.write_text(json.dumps(corpus_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_cm.replace(out_root / "manifest.json")

    if public_safe:
        assert_postcorr_public_safe(out_root)
    return corpus_manifest
