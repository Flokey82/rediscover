"""Character-preserving historical word-boundary repair (Viterbi DP over non-OCR corpus lexicons).

Strictly preserves 100% of non-whitespace characters emitted by HTR/OCR — zero letters are ever
added, deleted, or substituted. Only repairs spacing errors:
  1. **Join disconnected fragments** (`A B -> AB`, or 3-part `A B C -> ABC`) when at least one
     piece is NOT a valid standalone word (or is a bound prefix like Arabic `ال` / Hebrew single-letter
     clitics) AND the joined token is strongly attested in human-transcribed historical corpora,
     using line-level Viterbi DP so a dangling fragment attaches to whichever neighbor (before or
     after) makes stronger lexical sense.
  2. **Conservatively split glued OOV tokens** (`AB -> A B`) ONLY when `AB` itself is strictly OOV
     (`freq == 0`), never slicing off definite-article stubs (`ال`/`الل`/`الم`) or inflectional
     suffixes (`ים`/`ין`/`ות`), requiring both halves to be high-frequency real words (2-letter
     halves restricted to closed-class function words only).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from rediscover.ocr.lexicon import load_script_lexicon, normalize_ocr_tokens

_SCRIPT_RE: dict[str, re.Pattern[str]] = {
    "hebrew": re.compile(r"[\u0590-\u05FF]+"),
    "arabic": re.compile(r"[\u0600-\u06FF]+"),
    "persian": re.compile(r"[\u0600-\u06FF]+"),
    "ottoman": re.compile(r"[\u0600-\u06FF]+"),
    "greek": re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]+"),
    "latin": re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ\u0300-\u036fꝑꝐꝓꝒꝯꝰꝵ᷑⁊ł]+"),
    "european": re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+"),
}

# Bound prefixes that NEVER stand alone as independent words
_ARABIC_BOUND_PREFIXES = {"ال", "وال", "بال", "كال", "فال", "لل", "ولل", "ول", "فل", "بل", "كل"}
_ARABIC_NON_CONNECTORS = set("ادذرزوآأإةىؤ")
_HEBREW_BOUND_SINGLE = set("והבלכמש")

# Closed-class genuine 2-letter words allowed as one half of an OOV split
# (Prevents slicing garbage 2-letter stems/suffixes like `يل`, `خل`, `وا`, `ין`, `רא`, `טה`, `נש`, `יו`)
_VALID_SHORT_SPLIT_WORDS: dict[str, set[str]] = {
    "arabic": {
        "من", "في", "عن", "ان", "لا", "ما", "او", "بل", "قد", "لم", "لن", "لو",
        "اذ", "ام", "اي", "هو", "هي", "هم", "هن", "بن", "اب", "اخ", "ذو", "ذي",
        "كل", "كم", "مع", "يد", "دم", "فم", "له", "لها", "به", "بها", "فيها",
    },
    "hebrew": {
        "מן", "על", "אל", "לא", "את", "כל", "עם", "עד", "או", "כי", "גם", "רק",
        "אז", "זה", "זו", "בו", "לו", "לה", "בה", "הם", "הן", "בן", "בת", "אב",
        "אח", "יד", "פי", "מא", "אן", "לם", "לן", "קד", "הו", "הי", "עמ", "רב",
        "שם", "פה", "כך", "כן", "אם", "אך", "די", "חי", "רע", "טב",
    },
    "greek": {"εν", "εκ", "εξ", "δε", "τε", "μη", "ου", "ον", "ην", "αν", "ει", "ως", "συ", "με", "σε", "γε"},
    "latin": {"in", "et", "ad", "ex", "de", "ab", "ut", "si", "ne", "ac", "at", "id", "is", "ea", "eo", "se", "me", "te", "tu", "no"},
    "european": {"in", "of", "to", "is", "it", "be", "as", "at", "by", "we", "he", "or", "on", "do", "if", "my", "no", "so", "up", "an", "de", "la", "le", "et", "en", "du", "un", "au", "te", "op", "in", "en", "zu", "im", "am", "es", "er", "so"},
}

# Hebrew/Judaeo-Arabic morphological endings that should NEVER be sliced off a single OOV word
_HEBREW_BLOCKED_SUFFIX_SPLITS = {"ים", "ין", "ות", "הא", "הם", "הן", "נא", "נה", "ני", "תו", "תי", "כם", "כן", "יה", "יו"}
# Arabic article-like prefixes that must NEVER become the left half of a split (e.g. `الم علية`, `الل اجل`)
_ARABIC_BLOCKED_LEFT_SPLITS = {"ال", "الل", "الم", "الو", "الا", "وال", "بال", "فال", "كال", "لل", "ول", "فل", "بل"}
# Medieval Latin MUFI combining/abbreviation markers — never split inside an abbreviated Latin word!
_LATIN_MUFI_RE = re.compile(r"[\u0300-\u036fꝑꝐꝓꝒꝯꝰꝵ᷑⁊ł̾ͦͥͣͤ]")
# Ultra-high-frequency words often split into two tiny valid-looking fragments in cursive HTR
_HIGH_FREQ_SPLIT_PARTICLES: dict[str, set[str]] = {
    "hebrew": {"אלדי", "אלתי", "אלי", "עלי", "עליה", "מנה", "פיה", "להם", "מנהם", "עליהם", "אללה", "באללה"},
    "arabic": {"الذي", "التي", "الذين", "الله", "بالله", "عليه", "عليها", "فيها", "منها", "اليها", "انما", "ولكن"},
}

_VALID_SINGLE_CHAR: dict[str, set[str]] = {
    "arabic": {"و"},
    "hebrew": set(),
    "greek": {"η", "ο", "ω"},
    "latin": {"a", "e", "o", "i"},
    "european": {"a", "i", "o", "y", "u"},
}


def _norm_single(tok: str, script: str) -> str:
    toks = normalize_ocr_tokens(tok, script)
    return toks[0] if len(toks) == 1 else "".join(toks)


def _is_script_token(tok: str, script: str) -> bool:
    pat = _SCRIPT_RE.get(script, _SCRIPT_RE["latin"])
    return bool(pat.fullmatch(tok))


def _is_valid_standalone(norm_tok: str, freq: int, script: str, standalone_min_freq: int) -> bool:
    if not norm_tok:
        return False
    if script == "arabic" and norm_tok in _ARABIC_BOUND_PREFIXES:
        return False
    if len(norm_tok) == 1:
        return norm_tok in _VALID_SINGLE_CHAR.get(script, set()) and freq >= standalone_min_freq
    return freq >= standalone_min_freq


def _split_oov_token(
    tok: str,
    script: str,
    lexicon: Counter,
    *,
    min_split_freq: int = 50,
    non_connector_min_freq: int = 25,
) -> tuple[list[str], list[int]] | None:
    """Conservatively split a glued OOV token into 2 strongly attested words (never 3-way chop)."""
    if not _is_script_token(tok, script):
        return None
    # Never split inside a Latin word carrying medieval MUFI abbreviation glyphs/diacritics (e.g. `p̾me`)
    if script == "latin" and _LATIN_MUFI_RE.search(tok):
        return None
    norm_full = _norm_single(tok, script)
    if len(norm_full) < 5 or lexicon.get(norm_full, 0) > 0:
        return None

    short_ok = _VALID_SHORT_SPLIT_WORDS.get(script, set())
    best_score = -1e18
    best_split: tuple[list[str], list[int]] | None = None
    n = len(tok)

    for k in range(2, n - 1):
        left_raw, right_raw = tok[:k], tok[k:]
        ln = _norm_single(left_raw, script)
        rn = _norm_single(right_raw, script)
        if not ln or not rn:
            continue

        # Block slicing short halves unless they are closed-class real function words
        if len(ln) < 2 or len(rn) < 2:
            continue
        if len(ln) == 2 and ln not in short_ok:
            continue
        if len(rn) == 2 and rn not in short_ok:
            continue

        # Script-specific morphological guards
        if script == "arabic":
            if ln in _ARABIC_BLOCKED_LEFT_SPLITS:
                continue
            # Never chop a short `ال-` / `وال-` prefix off a single definite noun (e.g. `الرابي -> الر ابي`, `والاسماه -> والا سماه`)
            if (ln.startswith("ال") and len(ln) <= 3) or (ln.startswith("وال") and len(ln) <= 4):
                continue
            if len(ln) <= 2 and rn.startswith("ال") and ln not in short_ok:
                continue
        elif script == "hebrew":
            if rn in _HEBREW_BLOCKED_SUFFIX_SPLITS:
                continue
            # Never chop a 3-letter Judaeo-Arabic `אל-` definite-article stub (e.g. `אלאגיד -> אלא גיד`)
            if ln.startswith("אל") and len(ln) <= 3:
                continue
            if len(ln) == 2 and ln not in short_ok:
                continue

        lf = lexicon.get(ln, 0)
        rf = lexicon.get(rn, 0)

        # In Arabic cursive script, physically glued inter-word boundaries happen overwhelmingly
        # after one of the 6 non-connecting letters (`ا د ذ ر ز و ة ى`) or closed-class words
        after_nc = script == "arabic" and ln[-1] in _ARABIC_NON_CONNECTORS
        l_closed = ln in short_ok
        r_closed = rn in short_ok
        is_closed = l_closed or r_closed
        if script == "arabic" and not (after_nc or is_closed):
            # Splitting two connected Arabic letters requires VERY high confidence on BOTH halves
            l_thresh = r_thresh = min_split_freq * 3
        elif after_nc:
            l_thresh = r_thresh = non_connector_min_freq
        else:
            # Never lower the content-word threshold just because the OTHER half is a closed-class word
            # (prevents false Latin splits like `pessi -> pes (freq=33) + si`!).
            l_thresh = non_connector_min_freq if l_closed else min_split_freq
            r_thresh = non_connector_min_freq if r_closed else min_split_freq

        if lf < l_thresh or rf < r_thresh:
            continue
        if max(lf, rf) < max(200, min_split_freq * 4):
            continue

        score = math.log(lf + 1.0) + math.log(rf + 1.0) + (0.8 if after_nc else 0.0) + (0.4 if is_closed else 0.0)
        if score > best_score:
            best_score = score
            best_split = ([left_raw, right_raw], [lf, rf])

    return best_split


def _repair_line_joins_viterbi(
    line: str,
    script: str,
    lexicon: Counter,
    total_tokens: int,
    *,
    min_join_freq: int = 8,
    long_word_min_join_freq: int = 4,
    standalone_min_freq: int = 10,
    join_margin: float = 2.0,
    allow_three_join: bool = True,
) -> tuple[str, list[dict[str, Any]]]:
    """Run exact Viterbi DP over whitespace-separated tokens on a single line to repair broken words."""
    parts = re.split(r"(\s+)", line)
    if len(parts) < 3:
        return line, []

    tokens: list[str] = []
    seps: list[str] = []
    leading_ws = ""
    i = 0
    if parts and parts[0] == "" and len(parts) > 1:
        leading_ws = parts[1]
        i = 2
    while i < len(parts):
        tok = parts[i]
        sep = parts[i + 1] if (i + 1) < len(parts) else ""
        if tok:
            tokens.append(tok)
            seps.append(sep)
        elif sep:
            if seps:
                seps[-1] += sep
            else:
                leading_ws += sep
        i += 2

    m = len(tokens)
    if m < 2:
        return line, []

    norms = [_norm_single(t, script) if _is_script_token(t, script) else "" for t in tokens]
    freqs = [lexicon.get(nm, 0) if nm else 0 for nm in norms]
    valids = [_is_valid_standalone(norms[j], freqs[j], script, standalone_min_freq) for j in range(m)]
    is_sc = [_is_script_token(t, script) for t in tokens]

    vocab = max(1, len(lexicon))
    denom = float(total_tokens) + 0.05 * vocab

    def _tok_logp(norm_w: str, f: int) -> float:
        if f > 0:
            return math.log((f + 0.05) / denom)
        base = math.log(0.01 / denom)
        if len(norm_w) <= 2:
            return base - 2.0
        return base

    dp = [-1e18] * (m + 1)
    back: list[tuple[int, int, int] | None] = [None] * (m + 1)
    dp[0] = 0.0

    for idx in range(m):
        if dp[idx] <= -1e17:
            continue
        s1 = dp[idx] + _tok_logp(norms[idx], freqs[idx])
        if s1 > dp[idx + 1]:
            dp[idx + 1] = s1
            back[idx + 1] = (idx, 1, freqs[idx])

        max_span = 3 if allow_three_join else 2
        for span in range(2, max_span + 1):
            end = idx + span
            if end > m:
                break
            if not all(is_sc[j] for j in range(idx, end)):
                break
            if not all(seps[j] == " " for j in range(idx, end - 1)):
                break

            joined_raw = "".join(tokens[idx:end])
            joined_norm = _norm_single(joined_raw, script)
            if len(joined_norm) < 3:
                continue

            # SAFETY GATE 1: Never merge when ALL component tokens are already valid standalone words,
            # EXCEPT when joining two short fragments (`<= 2` chars each) into a known ultra-high-frequency
            # particle/word (e.g. Judaeo-Arabic `אל די -> אלדי`, `על י -> עלי`, Arabic `ال ذي -> الذي`)!
            allow_short_particle_merge = (
                span == 2
                and len(norms[idx]) <= 2
                and len(norms[idx + 1]) <= 2
                and joined_norm in _HIGH_FREQ_SPLIT_PARTICLES.get(script, set())
                and lexicon.get(joined_norm, 0) >= 400
            )
            if all(valids[j] for j in range(idx, end)) and not allow_short_particle_merge:
                continue

            # Never glue Arabic standalone `و` onto an already-valid word (matches PGP/RASAM convention)
            if script == "arabic" and span == 2 and norms[idx] == "و" and valids[idx + 1]:
                continue

            jf = lexicon.get(joined_norm, 0)
            # Short 3-char joined results (like `اعي`, `لىل`) must be VERY common (>= 150) to avoid false merges!
            if len(joined_norm) == 3:
                req_freq = 150
            elif len(joined_norm) >= 5:
                req_freq = long_word_min_join_freq
            else:
                req_freq = min_join_freq

            is_bound_prefix = (
                (script == "arabic" and norms[idx] in {"ال", "وال", "بال", "كال", "فال", "لل", "ولل"} and len(norms[idx + 1]) >= 3)
                or (script == "hebrew" and len(norms[idx]) == 1 and norms[idx] in _HEBREW_BOUND_SINGLE and len(norms[idx + 1]) >= 2)
            )
            if is_bound_prefix and len(joined_norm) >= 4:
                req_freq = min(req_freq, 3)

            if jf < req_freq:
                continue

            sep_sum = sum(_tok_logp(norms[j], freqs[j]) for j in range(idx, end))
            joined_lp = _tok_logp(joined_norm, jf)
            margin = (join_margin * 0.5) if is_bound_prefix else join_margin
            if joined_lp <= sep_sum + margin:
                continue

            cand_score = dp[idx] + joined_lp
            if cand_score > dp[end]:
                dp[end] = cand_score
                back[end] = (idx, span, jf)

    chosen: list[tuple[int, int, int]] = []
    cur = m
    while cur > 0:
        step = back[cur]
        if step is None:
            chosen.append((cur - 1, 1, freqs[cur - 1]))
            cur -= 1
        else:
            prev, span, jf = step
            chosen.append((prev, span, jf))
            cur = prev
    chosen.reverse()

    out_chunks: list[str] = [leading_ws]
    joins_log: list[dict[str, Any]] = []
    for start, span, jf in chosen:
        end = start + span
        if span == 1:
            out_chunks.append(tokens[start])
        else:
            before_str = " ".join(tokens[start:end])
            after_str = "".join(tokens[start:end])
            out_chunks.append(after_str)
            joins_log.append({
                "before": before_str,
                "after": after_str,
                "freq": jf,
                "span": span,
            })
        out_chunks.append(seps[end - 1])

    return "".join(out_chunks), joins_log


def repair_word_boundaries(
    text: str,
    script: str = "arabic",
    *,
    lexicon: Counter | None = None,
    data_root: Path | None = None,
    exclude_pgpids: set[str] | None = None,
    enable_joins: bool = True,
    enable_splits: bool = True,
    min_join_freq: int = 8,
    standalone_min_freq: int = 10,
    join_margin: float = 2.0,
    min_split_freq: int = 50,
) -> dict[str, Any]:
    """Repair spurious word splits and glued OOV words without altering a single letter."""
    if not text or not text.strip():
        return {
            "text": text or "",
            "raw_text": text or "",
            "joins": [],
            "splits": [],
            "join_count": 0,
            "split_count": 0,
            "chars_preserved": True,
        }

    sc = (script or "arabic").strip().lower()
    if sc in {"persian", "ottoman"}:
        sc = "arabic"
    lex = lexicon if lexicon is not None else load_script_lexicon(sc, data_root=data_root, exclude_pgpids=exclude_pgpids)
    total_tokens = max(1, sum(lex.values()))

    all_joins: list[dict[str, Any]] = []
    all_splits: list[dict[str, Any]] = []
    out_lines: list[str] = []

    for line in text.splitlines():
        cur_line = line
        if enable_joins and cur_line.strip():
            cur_line, line_joins = _repair_line_joins_viterbi(
                cur_line, sc, lex, total_tokens,
                min_join_freq=min_join_freq,
                standalone_min_freq=standalone_min_freq,
                join_margin=join_margin,
            )
            all_joins.extend(line_joins)

        if enable_splits and cur_line.strip():
            parts = re.split(r"(\s+)", cur_line)
            new_parts: list[str] = []
            for p in parts:
                if not p or p.isspace():
                    new_parts.append(p)
                    continue
                sp = _split_oov_token(p, sc, lex, min_split_freq=min_split_freq)
                if sp is not None:
                    sub_toks, sub_freqs = sp
                    after_s = " ".join(sub_toks)
                    new_parts.append(after_s)
                    all_splits.append({"before": p, "after": after_s, "freqs": sub_freqs})
                else:
                    new_parts.append(p)
            cur_line = "".join(new_parts)

        out_lines.append(cur_line)

    repaired = "\n".join(out_lines)
    if text.endswith("\n"):
        repaired += "\n"

    preserved = re.sub(r"\s+", "", repaired) == re.sub(r"\s+", "", text)
    if not preserved:
        repaired = text
        all_joins = []
        all_splits = []

    return {
        "text": repaired,
        "raw_text": text,
        "joins": all_joins,
        "splits": all_splits,
        "join_count": len(all_joins),
        "split_count": len(all_splits),
        "chars_preserved": preserved,
    }
