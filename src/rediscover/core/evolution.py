"""Meaningful Dossier Evolution Judge — keeps old interpretations ONLY when facts or nuance change.

When a cluster is re-analyzed after new manuscripts, explicit synonyms, or cross-lingual bridges
arrive, we want to preserve the intellectual history of how the interpretation evolved (v1 -> v2)
WITHOUT cluttering history with stylistic rephrasings that say the exact same thing.
"""

from __future__ import annotations

import re
from typing import Any

_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "from", "by", "with", "as", "or",
    "and", "is", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that",
    "these", "those", "used", "term", "word", "name", "type", "kind", "form", "variant",
    "spelling", "refers", "referring", "likely", "probably", "possibly", "unknown", "rare",
    "historical", "premodern", "ancient", "medieval", "classical", "medical", "medicinal",
    "culinary", "arabic", "greek", "latin", "text", "texts", "manuscript", "manuscripts",
    "substance", "ingredient", "preparation", "remedy", "drug", "plant", "herb", "also",
    "often", "commonly", "usually", "such", "may", "can", "very", "more", "most", "into",
}

_ORIGIN_LANGS = (
    "greek", "syriac", "persian", "sanskrit", "prakrit", "indian", "berber", "amazigh",
    "coptic", "hebrew", "latin", "romance", "andalusi", "aramaic", "nabataean", "turkish",
    "ottoman", "egyptian", "akkadian", "babylonian", "punic", "gaulish", "armenian",
    "etruscan", "cappadocian", "hispanic", "frankish", "arabic",
)

_BINOMIAL_RE = re.compile(r"\b([A-Z][a-z]{3,}\s+[a-z]{4,})\b")
_LATIN_EPITHET_ENDINGS = (
    "a", "is", "us", "um", "ae", "ii", "es", "ens", "ata", "osa", "ina", "ica", "alis", "ensis", "oides", "orum",
)
_NON_GENUS_WORDS = {
    "bitter", "sweet", "wild", "black", "white", "red", "green", "yellow", "dark", "light",
    "derived", "borrowed", "from", "origin", "unidentified", "unknown", "common", "medicinal",
    "aromatic", "ancient", "medieval", "classical", "premodern", "arabic", "greek", "latin",
    "syriac", "persian", "berber", "indian", "egyptian", "hebrew", "turkish", "compound",
    "dried", "fresh", "crushed", "powdered", "liquid", "mineral", "herbal", "plant", "herb",
    "drug", "resin", "seed", "root", "leaf", "bark", "gum", "oil", "water", "wine", "honey",
    "possibly", "likely", "probably", "possibly", "remedy", "substance", "ingredient",
}
_WORD_RE = re.compile(r"[a-zA-Z]{3,}")


def _content_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for w in _WORD_RE.findall((text or "").lower()):
        if w in _STOPWORDS:
            continue
        # Light stem so plurals/gerunds don't look like new facts
        if len(w) > 5 and w.endswith("ing"):
            w = w[:-3]
        elif len(w) > 4 and w.endswith("ed"):
            w = w[:-2]
        elif len(w) > 4 and w.endswith("es"):
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s"):
            w = w[:-1]
        if w not in _STOPWORDS and len(w) >= 3:
            out.add(w)
    return out


def _extract_origins(text: str) -> set[str]:
    low = (text or "").lower()
    return {lang for lang in _ORIGIN_LANGS if re.search(rf"\b{re.escape(lang)}\b", low)}


def _extract_binomials(text: str) -> set[str]:
    out: set[str] = set()
    for m in _BINOMIAL_RE.findall(text or ""):
        first, second = m.split()
        fl, sl = first.lower(), second.lower()
        if fl in _STOPWORDS or sl in _STOPWORDS or fl in _ORIGIN_LANGS or fl in _NON_GENUS_WORDS:
            continue
        if not sl.endswith(_LATIN_EPITHET_ENDINGS):
            continue
        out.add(f"{first} {second}")
    return out


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _deterministic_diff(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Fast structural + lexical comparison between an old and new dossier."""
    old_gloss = str(old.get("english_gloss") or "").strip()
    new_gloss = str(new.get("english_gloss") or "").strip()
    old_cat = str(old.get("category") or "other").strip().lower()
    new_cat = str(new.get("category") or "other").strip().lower()
    old_mys = bool(old.get("is_mystery", False))
    new_mys = bool(new.get("is_mystery", False))
    old_conf = str(old.get("confidence") or "medium").strip().lower()
    new_conf = str(new.get("confidence") or "medium").strip().lower()

    old_body = f"{old_gloss} {old.get('summary') or ''} {old.get('etymology_and_variants') or ''}"
    new_body = f"{new_gloss} {new.get('summary') or ''} {new.get('etymology_and_variants') or ''}"

    gloss_sim = _jaccard(_content_tokens(old_gloss), _content_tokens(new_gloss))
    body_old_toks = _content_tokens(old_body)
    body_new_toks = _content_tokens(new_body)
    body_sim = _jaccard(body_old_toks, body_new_toks)
    added_toks = body_new_toks - body_old_toks
    novel_ratio = len(added_toks) / max(1, len(body_new_toks))

    old_langs = _extract_origins(f"{old.get('etymology_and_variants') or ''} {old.get('summary') or ''}")
    new_langs = _extract_origins(f"{new.get('etymology_and_variants') or ''} {new.get('summary') or ''}")
    added_langs = sorted(new_langs - old_langs)

    old_sci = _extract_binomials(old_body)
    new_sci = _extract_binomials(new_body)
    added_sci = sorted(new_sci - old_sci)

    diffs: dict[str, Any] = {
        "gloss_changed": old_gloss.lower() != new_gloss.lower(),
        "gloss_similarity": round(gloss_sim, 3),
        "body_similarity": round(body_sim, 3),
        "novel_token_ratio": round(novel_ratio, 3),
        "category_changed": old_cat != new_cat,
        "mystery_changed": old_mys != new_mys,
        "confidence_changed": old_conf != new_conf,
        "added_origins": added_langs,
        "added_species": added_sci,
    }

    reasons: list[str] = []
    change_kind = "rephrasing_only"
    substantive = False

    if old_mys != new_mys:
        substantive = True
        change_kind = "major_shift"
        reasons.append("mystery resolved into identification" if old_mys else "newly flagged as uncertain/mystery")
    if old_cat != new_cat:
        substantive = True
        change_kind = "major_shift"
        reasons.append(f"category shifted ({old_cat} -> {new_cat})")
    if gloss_sim < 0.45 and old_gloss and new_gloss:
        substantive = True
        change_kind = "major_shift"
        reasons.append(f"gloss changed ('{old_gloss}' -> '{new_gloss}')")
    if added_sci:
        substantive = True
        if change_kind == "rephrasing_only":
            change_kind = "nuance_added"
        reasons.append(f"added botanical/scientific ID ({', '.join(added_sci[:2])})")
    if added_langs:
        substantive = True
        if change_kind == "rephrasing_only":
            change_kind = "nuance_added"
        reasons.append(f"new etymological origin ({', '.join(added_langs[:3])})")
    if old_conf != new_conf and (old_conf == "low" or new_conf == "low"):
        substantive = True
        if change_kind == "rephrasing_only":
            change_kind = "nuance_added"
        reasons.append(f"confidence shifted ({old_conf} -> {new_conf})")
    if not substantive and (body_sim < 0.35 or novel_ratio >= 0.48):
        substantive = True
        change_kind = "nuance_added"
        reasons.append("substantial new contextual/medical detail added")

    summary = "; ".join(reasons) if reasons else "Only stylistic rephrasing — core identification, etymology, and nuance unchanged."
    return {
        "substantive_change": substantive,
        "change_kind": change_kind,
        "change_summary": summary,
        "field_diffs": diffs,
        "judged_by": "deterministic",
    }


EVOLUTION_JUDGE_SYSTEM = """You compare two historical philology interpretations (OLD vs NEW) for the same term.
Decide whether NEW adds or changes any MEANINGFUL FACT OR NUANCE compared to OLD — such as:
- A different or more specific identification / species / substance
- A new or revised etymology, cognate, or source language (Greek, Syriac, Persian, Berber, Latin, etc.)
- A new medical property, culinary use, regional distribution, or resolved mystery
- A change in certainty/caveat or homograph warning

If NEW says essentially the same thing as OLD using slightly different wording or polish, mark substantive_change as false!

Return ONLY a valid JSON object:
{
  "substantive_change": true or false,
  "change_kind": "major_shift" | "nuance_added" | "rephrasing_only",
  "change_summary": "One crisp sentence describing the exact factual/nuance change, or why it is only a rephrasing."
}"""


def evaluate_dossier_evolution(
    old_dossier: dict[str, Any] | None,
    new_dossier: dict[str, Any],
    router: Any | None = None,
    model: str | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Judge whether re-analyzing produced a substantive factual/nuance evolution or mere rephrasing."""
    if not old_dossier or not (old_dossier.get("english_gloss") or old_dossier.get("summary")):
        return {
            "substantive_change": False,
            "change_kind": "initial",
            "change_summary": "Initial interpretation created.",
            "field_diffs": {},
            "judged_by": "deterministic",
        }

    det = _deterministic_diff(old_dossier, new_dossier)

    # Clear major shift or near-identical text -> no need to spend an LLM call
    if det["change_kind"] == "major_shift":
        return det
    if (
        det["field_diffs"].get("body_similarity", 0) >= 0.82
        and not det["field_diffs"].get("gloss_changed")
        and not det["field_diffs"].get("added_origins")
        and not det["field_diffs"].get("added_species")
    ):
        return det

    # Borderline case: ask Lemonade if available to distinguish subtle factual nuance vs mere rephrasing
    if use_llm and router is not None:
        try:
            prompt = (
                "OLD INTERPRETATION:\n"
                f"  Gloss: {old_dossier.get('english_gloss', '')}\n"
                f"  Category: {old_dossier.get('category', '')} | Mystery: {bool(old_dossier.get('is_mystery'))} | Confidence: {old_dossier.get('confidence', '')}\n"
                f"  Summary: {old_dossier.get('summary', '')}\n"
                f"  Etymology: {old_dossier.get('etymology_and_variants', '')}\n\n"
                "NEW INTERPRETATION:\n"
                f"  Gloss: {new_dossier.get('english_gloss', '')}\n"
                f"  Category: {new_dossier.get('category', '')} | Mystery: {bool(new_dossier.get('is_mystery'))} | Confidence: {new_dossier.get('confidence', '')}\n"
                f"  Summary: {new_dossier.get('summary', '')}\n"
                f"  Etymology: {new_dossier.get('etymology_and_variants', '')}\n"
            )
            parsed, _ = router.chat_json(
                system_prompt=EVOLUTION_JUDGE_SYSTEM,
                user_prompt=prompt,
                model=model,
                role="triage",
                provider="lemonade",
            )
            sub = bool(parsed.get("substantive_change", det["substantive_change"]))
            kind = str(parsed.get("change_kind") or ("nuance_added" if sub else "rephrasing_only")).strip()
            if kind not in {"major_shift", "nuance_added", "rephrasing_only"}:
                kind = "nuance_added" if sub else "rephrasing_only"
            if not sub:
                kind = "rephrasing_only"
            return {
                "substantive_change": sub,
                "change_kind": kind,
                "change_summary": str(parsed.get("change_summary") or det["change_summary"]).strip(),
                "field_diffs": det["field_diffs"],
                "judged_by": "llm",
            }
        except Exception:
            pass

    return det
