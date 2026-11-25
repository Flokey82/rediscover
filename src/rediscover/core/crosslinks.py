"""Cross-linking engine connecting rare/analyzed terms inside English translations and Arabic snippets."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

LATIN_TOKEN_RE = re.compile(r"[A-Za-z\u00c0-\u024fʿʾ'][A-Za-z\u00c0-\u024fʿʾ'\-]{2,}")
VOWELS_RE = re.compile(r"[aeiouy]+")
DOUBLE_RE = re.compile(r"([a-z])\1+")


def latin_fold(text: str) -> str:
    """Fold accented scholarly transliteration into lowercase ASCII (ghārīqūn -> ghariqun)."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    ascii_only = ascii_only.lower().replace("ʿ", "").replace("ʾ", "").replace("'", "").replace("-", "")
    return re.sub(r"[^a-z]", "", ascii_only)


def phonetic_skeleton(text: str) -> str:
    """Consonant-heavy phonetic key bridging Arabic romanization & LLM transliterations.

    Examples:
      ghārīqūn / ghariqun / garikon     -> krkn
      frāsīūn  / frasiyon / farasiyun   -> frsn
      āīrsā    / irsa     / iris        -> rs
      aqrābādhīn / aqrabadhin           -> krbdn
      ʿnzrūt   / anzarut  / anzar       -> nsr / nsrt
    """
    s = latin_fold(text)
    if not s:
        return ""
    # Strip Arabic definite article prefix al-/el- if attached
    if s.startswith(("al", "el")) and len(s) >= 5:
        s = s[2:]
    s = (
        s.replace("gh", "k")
        .replace("kh", "h")
        .replace("sh", "s")
        .replace("th", "t")
        .replace("dh", "d")
        .replace("ph", "f")
        .replace("ch", "k")
        .replace("q", "k")
        .replace("c", "k")
        .replace("g", "k")
        .replace("z", "s")
        .replace("v", "f")
        .replace("j", "k")
    )
    # Remove vowels (keeping a consonant skeleton)
    cons = VOWELS_RE.sub("", s)
    cons = DOUBLE_RE.sub(r"\1", cons)
    return cons


def _match_candidate_term(
    folded_word: str,
    skel_word: str,
    candidates: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Match an English/transliterated word against passage co-occurring & analyzed clusters."""
    if len(folded_word) < 3:
        return None

    # 1. Exact folded match against romanized form, transliteration, or first word of English gloss
    for c in candidates:
        if folded_word in c["_folded_keys"]:
            return c

    # 2. Exact consonant phonetic skeleton match (requires >= 3 consonants or >= 2 for short 4-char words like irsa)
    if len(skel_word) >= 3:
        for c in candidates:
            if skel_word in c["_skeletons"]:
                return c
    elif len(skel_word) == 2 and len(folded_word) >= 4:
        # Handle short vowel-rich Greek/Persian loanwords like irsa / aīrsā (skeleton 'rs')
        for c in candidates:
            if skel_word in c["_short_exact_skels"]:
                return c

    # 3. Prefix/stem match for truncated transliterations (e.g. 'anzar' -> 'anzarut' / 'ʿnzrūt')
    if len(folded_word) >= 4 and len(skel_word) >= 3:
        for c in candidates:
            for cs in c["_skeletons"]:
                if len(cs) >= 4 and (cs.startswith(skel_word) or skel_word.startswith(cs)):
                    if abs(len(cs) - len(skel_word)) <= 2:
                        return c
    return None


def prepare_crosslink_candidates(raw_candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Precompute folded and phonetic match keys for a list of cluster tooltip records."""
    prepared: list[dict[str, Any]] = []
    for c in raw_candidates:
        folded_keys: set[str] = set()
        skels: set[str] = set()
        short_skels: set[str] = set()

        for field in (c.get("romanized"), c.get("transliteration")):
            if field:
                f = latin_fold(str(field))
                if len(f) >= 3:
                    folded_keys.add(f)
                    if f.startswith("al") and len(f) >= 5:
                        folded_keys.add(f[2:])
                sk = phonetic_skeleton(str(field))
                if len(sk) >= 3:
                    skels.add(sk)
                elif len(sk) == 2 and len(f) >= 4:
                    short_skels.add(sk)

        # Also index single-word head term from English gloss if present (e.g., "Costus", "Agarikon")
        gloss = str(c.get("english_gloss") or "")
        if gloss:
            head = re.split(r"[—\-:(,]", gloss)[0].strip()
            head_words = [w for w in head.split() if len(w) >= 4]
            if len(head_words) == 1:
                fh = latin_fold(head_words[0])
                if len(fh) >= 4:
                    folded_keys.add(fh)
                    sh = phonetic_skeleton(head_words[0])
                    if len(sh) >= 3:
                        skels.add(sh)

        prepared.append(
            {
                **c,
                "_folded_keys": folded_keys,
                "_skeletons": skels,
                "_short_exact_skels": short_skels,
            }
        )
    return prepared


def find_english_crosslinks(
    english_text: str,
    candidates: list[dict[str, Any]],
    exclude_cluster_id: int | None = None,
) -> list[dict[str, Any]]:
    """Find clickable cross-link spans inside an English translated snippet.

    Returns ordered non-overlapping span dicts:
      {"start": int, "end": int, "matched_text": str, "cluster_id": int}
    """
    if not english_text or not candidates:
        return []
    prepared = (
        candidates
        if "_folded_keys" in candidates[0]
        else prepare_crosslink_candidates(candidates)
    )
    filtered = [
        c for c in prepared if exclude_cluster_id is None or c["cluster_id"] != exclude_cluster_id
    ]
    if not filtered:
        return []

    # Common English words never to cross-link by accident
    skip_en = {
        "the", "and", "for", "with", "from", "that", "this", "which", "they", "them",
        "good", "very", "three", "four", "five", "days", "times", "once", "units", "unit",
        "part", "parts", "water", "honey", "oil", "fat", "grain", "solid", "liquid",
        "proven", "remedy", "contains", "purifies", "specifically", "should", "about",
        "said", "also", "then", "when", "into", "over", "under", "cold", "warm", "hot",
        "dry", "wet", "soft", "hard", "white", "black", "red", "green", "blue", "yellow",
        "take", "taken", "drink", "drunk", "eat", "eaten", "boil", "boiled", "pound",
        "pounded", "mix", "mixed", "used", "useful", "beneficial", "against", "body",
        "stomach", "liver", "head", "heart", "blood", "brain", "skin", "eyes", "pain",
        "book", "chapter", "medicine", "drug", "plant", "herb", "root", "seed", "leaf",
        "leaves", "flower", "fruit", "tree", "stone", "salt", "vinegar", "sugar", "milk",
        "wine", "fire", "smoke", "fumigate", "apparatus", "respiratory", "longing",
        "unspecified", "colocynth", "frankincense", "arsenic", "aloes", "socotrine",
    }

    links: list[dict[str, Any]] = []
    for m in LATIN_TOKEN_RE.finditer(english_text):
        raw_tok = m.group(0)
        folded = latin_fold(raw_tok)
        if not folded or folded in skip_en or len(folded) < 3:
            continue
        skel = phonetic_skeleton(raw_tok)
        hit = _match_candidate_term(folded, skel, filtered)
        if hit:
            links.append(
                {
                    "start": m.start(),
                    "end": m.end(),
                    "matched_text": raw_tok,
                    "cluster_id": int(hit["cluster_id"]),
                }
            )
    return links
