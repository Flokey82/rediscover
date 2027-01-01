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

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from rediscover.ocr.postcorr import (
    ConfusionModel,
    PostCorrResult,
    PostCorrSpan,
    normalize_surface,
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
