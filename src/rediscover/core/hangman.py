"""Phase 5.2: Physical-Width-Constrained "Hangman" Gap & Lacuna Phrase Solver.

Measures exact scribe-specific letter advance widths, inter-word whitespace, and horizontal spacing
variance directly from the legible ALTO-XML word bboxes on a scroll, then searches strictly
HUMAN-TRANSCRIBED primary corpora (NEVER OCR predictions) for attested phrases matching:
  1. Visible anchored characters & optional partial-glyph candidate sets (e.g. `Th___s_a__est` ->
     `This is a test`, or `[מכב]לכה` from Phase 5.3 partial-glyph matching), AND
  2. The measured physical pixel-width budget of the damaged/faded gap (`target_width_px ± tol_px`),
     accounting for narrow (`i/l/י/ו/ا`) vs. wide (`m/w/ש/מ/ش`) glyph advance widths!

Strictly abstains when no attested human-transcribed phrase fits both the visible letters and
the physical horizontal geometry.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rediscover.core.lacuna import (
    GroundTruthLacunaIndex,
    _canonical_hebrew_finals,
    _detect_script_from_text,
    get_ground_truth_lacuna_index,
    normalize_token_for_lacuna,
)
from rediscover.ocr.schema import OcrPage

# Relative horizontal glyph advance multipliers (blended with empirical per-scroll calibration)
_NARROW_CHARS = set("ilIjtf1.,;:'|יוןזץךاإأآلرذدز")
_WIDE_CHARS = set("mwMW@שמטצםسشصضغظق")


def char_relative_width(ch: str) -> float:
    if ch == " ":
        return 0.85
    if ch in _NARROW_CHARS:
        return 0.62
    if ch in _WIDE_CHARS:
        return 1.32
    return 1.0


@dataclass
class ScribeHorizontalMetrics:
    """Empirical horizontal typography profile measured from legible words on a single scroll."""

    script: str = "hebrew"
    rtl: bool = True
    char_width_px: float = 18.0
    char_width_std: float = 4.5
    space_width_px: float = 16.0
    space_width_std: float = 5.0
    line_height_px: float = 36.0
    samples_words: int = 0
    samples_spaces: int = 0
    char_widths: dict[str, float] = field(default_factory=dict)

    def estimate_width(self, text: str) -> tuple[float, float]:
        """Return `(expected_px, std_px)` for `text` written in this scribe's hand."""
        s = re.sub(r"\s+", " ", (text or "").strip())
        if not s:
            return 0.0, 0.0
        total = 0.0
        var = 0.0
        for ch in s:
            if ch == " ":
                total += self.space_width_px
                var += self.space_width_std ** 2
            else:
                cw = self.char_widths.get(ch, self.char_width_px * char_relative_width(ch))
                total += cw
                var += (self.char_width_std * char_relative_width(ch)) ** 2
        return round(total, 2), round(math.sqrt(max(1.0, var)), 2)

    def char_budget_for_gap(self, gap_px: float, include_spaces: bool = True) -> tuple[int, int, float]:
        """Convert a physical horizontal gap width (px) into `(min_chars, max_chars, est_chars)`."""
        # Subtract two normal inter-word spaces flanking the missing chunk if inside a line
        usable = max(0.0, gap_px - (1.6 * self.space_width_px if include_spaces else 0.0))
        cw = max(4.0, self.char_width_px)
        est = usable / cw
        # Account for narrow/wide glyph variance + spacing irregularity
        rel_sigma = min(0.45, max(0.18, self.char_width_std / cw))
        min_c = max(1, int(math.floor(est * (1.0 - rel_sigma) - 1.0)))
        max_c = max(min_c + 1, int(math.ceil(est * (1.0 + rel_sigma) + 1.5)))
        return min_c, max_c, round(est, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "script": self.script,
            "rtl": self.rtl,
            "char_width_px": round(self.char_width_px, 2),
            "char_width_std": round(self.char_width_std, 2),
            "space_width_px": round(self.space_width_px, 2),
            "space_width_std": round(self.space_width_std, 2),
            "line_height_px": round(self.line_height_px, 2),
            "samples_words": self.samples_words,
            "samples_spaces": self.samples_spaces,
        }


def _median(vals: list[float], default: float) -> float:
    if not vals:
        return default
    s = sorted(vals)
    n = len(s)
    return float(s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2]))


def _mad_std(vals: list[float], med: float, default: float) -> float:
    if len(vals) < 3:
        return default
    devs = [abs(v - med) for v in vals]
    mad = _median(devs, default / 1.4826)
    return max(1.5, 1.4826 * mad)


def calibrate_scribe_geometry(
    page: OcrPage,
    *,
    script: str = "auto",
    rtl: bool | None = None,
    min_word_conf: float = 0.65,
) -> ScribeHorizontalMetrics:
    """Calibrate per-character width, space width, and spacing variance from legible ALTO-XML word bboxes."""
    sc = _detect_script_from_text(page.text) if script == "auto" else script.strip().lower()
    is_rtl = (sc in {"hebrew", "arabic", "persian", "ottoman"}) if rtl is None else bool(rtl)

    norm_cws: list[float] = []
    raw_spaces: list[float] = []
    line_hs: list[float] = []
    single_char_obs: dict[str, list[float]] = {}

    for ln in page.lines:
        if ln.bbox and len(ln.bbox) == 4:
            lh = ln.bbox[3] - ln.bbox[1]
            if 10 <= lh <= 220:
                line_hs.append(float(lh))
        good_words = [
            w for w in ln.words
            if w.bbox and len(w.bbox) == 4 and (w.bbox[2] - w.bbox[0]) > 4 and w.confidence >= min_word_conf
        ]
        for w in good_words:
            clean = re.sub(r"[\s\u0591-\u05C7\u064B-\u065F\u0670\u0640]", "", w.text or "")
            if not clean:
                continue
            ww = float(w.bbox[2] - w.bbox[0])
            rel_sum = sum(char_relative_width(ch) for ch in clean)
            if len(clean) >= 2 and rel_sum > 0:
                unit_cw = ww / rel_sum
                if 4.0 <= unit_cw <= 110.0:
                    norm_cws.append(unit_cw)
            elif len(clean) == 1 and 4.0 <= ww <= 110.0:
                single_char_obs.setdefault(clean, []).append(ww)

        # Measure horizontal inter-word distances along reading direction
        if len(good_words) >= 2:
            ordered = sorted(good_words, key=lambda w: (-w.bbox[0] if is_rtl else w.bbox[0]))
            for a, b in zip(ordered, ordered[1:]):
                gap = float(a.bbox[0] - b.bbox[2]) if is_rtl else float(b.bbox[0] - a.bbox[2])
                if 2.0 <= gap <= 180.0:
                    raw_spaces.append(gap)

    cw_med = _median(norm_cws, 18.0)
    cw_std = _mad_std(norm_cws, cw_med, cw_med * 0.22)
    # Trim huge physical lacuna gaps (> 2.8x median) when estimating normal inter-word space width
    if raw_spaces:
        sp_rough = _median(raw_spaces, cw_med * 0.85)
        normal_spaces = [g for g in raw_spaces if g <= max(sp_rough * 2.6, cw_med * 2.5)]
        sp_med = _median(normal_spaces or raw_spaces, cw_med * 0.85)
        sp_std = _mad_std(normal_spaces or raw_spaces, sp_med, sp_med * 0.30)
    else:
        sp_med = cw_med * 0.85
        sp_std = sp_med * 0.30
    lh_med = _median(line_hs, cw_med * 2.1)

    char_widths: dict[str, float] = {}
    for ch, obs in single_char_obs.items():
        if len(obs) >= 2:
            char_widths[ch] = round(_median(obs, cw_med * char_relative_width(ch)), 2)

    # Empirical per-character advance width calibration via ridge regression across ALL legible words
    # (shrunk smoothly toward the prior `cw_med * char_relative_width(ch)` so rare letters stay stable!)
    word_obs: list[tuple[str, float]] = []
    char_counts: Counter[str] = Counter()
    for ln in page.lines:
        for w in ln.words:
            if not (w.bbox and len(w.bbox) == 4 and (w.bbox[2] - w.bbox[0]) > 4 and w.confidence >= min_word_conf):
                continue
            clean = re.sub(r"[\s\u0591-\u05C7\u064B-\u065F\u0670\u0640]", "", w.text or "")
            ww = float(w.bbox[2] - w.bbox[0])
            if 2 <= len(clean) <= 16 and 4.0 * len(clean) <= ww <= 110.0 * len(clean):
                word_obs.append((clean, ww))
                char_counts.update(clean)
    if len(word_obs) >= 8:
        fit_chars = [ch for ch, cnt in char_counts.items() if cnt >= 3 and ch not in char_widths]
        if fit_chars:
            try:
                import numpy as np

                ch_idx = {ch: i for i, ch in enumerate(fit_chars)}
                p_dim = len(fit_chars)
                prior = np.array([cw_med * char_relative_width(ch) for ch in fit_chars], dtype=np.float64)
                A = np.zeros((len(word_obs), p_dim), dtype=np.float64)
                y = np.zeros(len(word_obs), dtype=np.float64)
                for r_i, (clean, ww) in enumerate(word_obs):
                    rem = ww
                    for ch in clean:
                        j = ch_idx.get(ch)
                        if j is not None:
                            A[r_i, j] += 1.0
                        else:
                            rem -= char_widths.get(ch, cw_med * char_relative_width(ch))
                    y[r_i] = rem
                lam = 4.0
                lhs = A.T @ A + lam * np.eye(p_dim)
                rhs = A.T @ y + lam * prior
                sol = np.linalg.solve(lhs, rhs)
                for ch, val in zip(fit_chars, sol):
                    lo = cw_med * 0.35
                    hi = cw_med * 1.95
                    char_widths[ch] = round(float(max(lo, min(hi, val))), 2)
            except Exception:
                pass

    return ScribeHorizontalMetrics(
        script=sc,
        rtl=is_rtl,
        char_width_px=cw_med,
        char_width_std=cw_std,
        space_width_px=sp_med,
        space_width_std=sp_std,
        line_height_px=lh_med,
        samples_words=len(norm_cws),
        samples_spaces=len(raw_spaces),
        char_widths=char_widths,
    )


def detect_physical_gaps(
    page: OcrPage,
    metrics: ScribeHorizontalMetrics | None = None,
    *,
    min_gap_mult: float = 2.6,
) -> list[dict[str, Any]]:
    """Detect anomalously wide horizontal gaps between legible words on each line of an OcrPage."""
    m = metrics or calibrate_scribe_geometry(page)
    gap_thr = max(m.space_width_px * min_gap_mult, m.char_width_px * 2.4)
    gaps: list[dict[str, Any]] = []

    for l_idx, ln in enumerate(page.lines, 1):
        valid = [w for w in ln.words if w.bbox and len(w.bbox) == 4 and (w.text or "").strip()]
        if len(valid) < 2:
            continue
        ordered = sorted(valid, key=lambda w: (-w.bbox[0] if m.rtl else w.bbox[0]))
        for i in range(len(ordered) - 1):
            a, b = ordered[i], ordered[i + 1]
            if m.rtl:
                gap_px = float(a.bbox[0] - b.bbox[2])
                gx0, gx1 = int(b.bbox[2]), int(a.bbox[0])
            else:
                gap_px = float(b.bbox[0] - a.bbox[2])
                gx0, gx1 = int(a.bbox[2]), int(b.bbox[0])
            if gap_px < gap_thr:
                continue
            min_c, max_c, est_c = m.char_budget_for_gap(gap_px, include_spaces=True)
            gy0 = min(a.bbox[1], b.bbox[1])
            gy1 = max(a.bbox[3], b.bbox[3])
            left_ctx = " ".join(w.text for w in ordered[max(0, i - 2) : i + 1])
            right_ctx = " ".join(w.text for w in ordered[i + 1 : min(len(ordered), i + 4)])
            gaps.append(
                {
                    "line_idx": l_idx,
                    "left_context": left_ctx,
                    "right_context": right_ctx,
                    "gap_px": round(gap_px, 1),
                    "est_chars": est_c,
                    "min_chars": min_c,
                    "max_chars": max_c,
                    "gap_bbox": [gx0, gy0, gx1, gy1],
                }
            )
    return gaps


def _normalize_for_match(s: str, script: str) -> str:
    s = re.sub(r"[\u0591-\u05C7\u064B-\u065F\u0670\u0640]", "", s or "")
    s = re.sub(r"\s+", " ", s).strip()
    if script == "hebrew":
        s = _canonical_hebrew_finals(s)
    elif script in {"arabic", "persian", "ottoman"}:
        s = s.translate(str.maketrans("أإآٱىةؤئکى", "اااايهويكي"))
    else:
        s = s.lower()
    return s


def compile_hangman_pattern(
    pattern: str,
    script: str = "auto",
    *,
    gap_flex: int = 1,
) -> tuple[re.Pattern[str], list[str], int, int]:
    """Compile a Hangman pattern (e.g. `Th___s_a__est` or `[מכב]לכ__ אל___`) into a regex + anchors.

    Syntax:
      - `_` runs of length `k`: matches `max(1, k - gap_flex)` .. `k + gap_flex` characters/spaces
        (for single `_`, matches `1 .. 1 + gap_flex` chars/spaces).
      - `[abc]` (from partial-glyph matching!): matches any single character inside the brackets.
      - `?` or `[*]` or `[?]`: matches `1 .. 6` wildcard chars.
      - Literal characters match normalized text directly.
    Returns `(compiled_regex, literal_anchors_longest_first, min_len, max_len)`.
    """
    raw = (pattern or "").strip()
    sc = _detect_script_from_text(raw) if script == "auto" else script.strip().lower()
    parts: list[str] = []
    anchors: list[str] = []
    min_len = 0
    max_len = 0

    i = 0
    n = len(raw)
    cur_lit: list[str] = []

    def _flush_lit() -> None:
        if not cur_lit:
            return
        raw_seg = "".join(cur_lit)
        cur_lit.clear()
        lead_sp = raw_seg[:1].isspace()
        trail_sp = raw_seg[-1:].isspace() and len(raw_seg) > 1
        lit = _normalize_for_match(raw_seg, sc)
        if not lit:
            if lead_sp:
                parts.append(r"\s+")
            return
        seg = (" " if lead_sp else "") + lit + (" " if trail_sp else "")
        parts.append(re.escape(seg))
        # Extract word-like anchor chunks (len >= 2) for fast inverted corpus lookup
        for chunk in re.findall(r"[^\s]+", lit):
            if len(chunk) >= 2:
                anchors.append(chunk)

    while i < n:
        ch = raw[i]
        if ch == "_":
            _flush_lit()
            j = i
            while j < n and raw[j] == "_":
                j += 1
            run = j - i
            lo = max(1, run - gap_flex) if run > 1 else 1
            hi = run + gap_flex
            parts.append(f".{{{lo},{hi}}}")
            min_len += lo
            max_len += hi
            i = j
        elif ch == "[":
            end = raw.find("]", i + 1)
            if end > i + 1:
                _flush_lit()
                inside = raw[i + 1 : end].strip()
                if inside in {"?", "*", "..."} or set(inside) <= {".", "?"}:
                    parts.append(".{1,8}")
                    min_len += 1
                    max_len += 8
                else:
                    norm_cls = _normalize_for_match(inside, sc)
                    if norm_cls:
                        parts.append(f"[{re.escape(norm_cls)}]")
                        min_len += 1
                        max_len += 1
                i = end + 1
            else:
                cur_lit.append(ch)
                min_len += 1
                max_len += 1
                i += 1
        elif ch == "?":
            _flush_lit()
            parts.append(".{1,3}")
            min_len += 1
            max_len += 3
            i += 1
        else:
            cur_lit.append(ch)
            min_len += 1
            max_len += 1
            i += 1
    _flush_lit()

    anchors.sort(key=lambda a: -len(a))
    # Require word boundaries at start/end so partial substring noise inside unrelated words is avoided
    rx = re.compile(r"(?:^|(?<=\s))(" + "".join(parts) + r")(?=\s|$)")
    return rx, anchors, min_len, max_len


_NORM_POSTINGS_CACHE: dict[tuple[int, str], dict[str, list[tuple[str, int]]]] = {}


def _get_normalized_postings(index: GroundTruthLacunaIndex, script: str) -> dict[str, list[tuple[str, int]]]:
    """Return postings keyed by `_normalize_for_match(word, script)` so Arabic `ة/ه`, `أ/ا`, `ى/ي` always match."""
    sc = "arabic" if script in {"persian", "ottoman"} else script
    cache_key = (id(index), sc)
    cached = _NORM_POSTINGS_CACHE.get(cache_key)
    if cached is not None:
        return cached
    raw_map = index.word_postings.get(sc, {})
    norm_map: dict[str, list[tuple[str, int]]] = {}
    for wk, plist in raw_map.items():
        nk = _normalize_for_match(wk, sc)
        if not nk:
            continue
        if nk in norm_map:
            norm_map[nk].extend(plist)
        else:
            norm_map[nk] = list(plist)
    if len(_NORM_POSTINGS_CACHE) > 16:
        _NORM_POSTINGS_CACHE.clear()
    _NORM_POSTINGS_CACHE[cache_key] = norm_map
    return norm_map


def _extract_candidate_windows_from_index(
    index: GroundTruthLacunaIndex,
    script: str,
    anchors: list[str],
    max_words_span: int = 6,
    exclude_doc_id: str | None = None,
    max_postings: int = 4000,
) -> list[tuple[str, str]]:
    """Retrieve `(window_text, doc_id)` spans strictly from human-transcribed primary docs matching anchors.

    Uses script-normalized postings + multi-anchor document-set & token-proximity intersection so partial
    prefix/suffix anchors (`quoru...ropter`, `وظلم...الزرقة`) never miss matches due to postings truncation!
    """
    sc = "arabic" if script in {"persian", "ottoman"} else script
    postings_map = _get_normalized_postings(index, sc)
    if not postings_map:
        return []

    def _anchor_postings_by_doc(anchor: str, role: str = "any", max_vocab_hits: int = 1200) -> dict[str, list[int]]:
        by_doc: dict[str, list[int]] = {}
        exact = postings_map.get(anchor)
        if exact:
            for did, tidx in exact:
                if exclude_doc_id and did == exclude_doc_id:
                    continue
                by_doc.setdefault(did, []).append(tidx)
        if role == "exact":
            return by_doc
        if role == "prefix":
            sub_matches = [wk for wk in postings_map.keys() if wk != anchor and wk.startswith(anchor)]
        elif role == "suffix":
            sub_matches = [wk for wk in postings_map.keys() if wk != anchor and wk.endswith(anchor)]
        else:
            sub_matches = [wk for wk in postings_map.keys() if wk != anchor and anchor in wk]
        # Most frequent attested words first so common corpus words are never truncated!
        sub_matches.sort(key=lambda w: (-len(postings_map[w]), len(w)))
        for wk in sub_matches[:max_vocab_hits]:
            for did, tidx in postings_map[wk]:
                if exclude_doc_id and did == exclude_doc_id:
                    continue
                by_doc.setdefault(did, []).append(tidx)
        return by_doc

    hit_positions: list[tuple[str, int]] = []
    if anchors:
        # Pick the most selective anchor (longest / fewest postings) and gather its exact + substring
        # postings directly. Never intersect with a second common anchor because `lacuna.py` caps
        # per-word postings at 400, which would falsely drop docs containing common words (`est`, `nec`, `לא`)!
        sel_anchors = anchors[:2]
        per_anchor_docs = [_anchor_postings_by_doc(a, role="any") for a in sel_anchors]
        # Prefer the anchor with fewer total posting occurrences (most discriminative!)
        primary_docs = min(
            per_anchor_docs,
            key=lambda dm: sum(len(v) for v in dm.values()) if dm else 10**9,
        )
        all_docs = sorted(primary_docs.keys())
        per_doc_cap = max(25, max_postings // max(1, min(len(all_docs), 160)))
        for did in all_docs:
            for i1 in sorted(set(primary_docs[did]))[:per_doc_cap]:
                hit_positions.append((did, i1))
                if len(hit_positions) >= max_postings:
                    break
            if len(hit_positions) >= max_postings:
                break
    else:
        # No multi-char anchor -> sample from documents in this script
        for did, doc in list(index.docs.items())[:250]:
            if doc.script == sc and did != exclude_doc_id:
                for idx_t in range(0, len(doc.tokens), max(1, max_words_span // 2)):
                    hit_positions.append((did, idx_t))
                    if len(hit_positions) >= max_postings:
                        break

    windows: list[tuple[str, str]] = []
    seen_win: set[tuple[str, int]] = set()
    for did, tidx in hit_positions:
        if exclude_doc_id and did == exclude_doc_id:
            continue
        doc = index.docs.get(did)
        if not doc or not doc.tokens:
            continue
        w0 = max(0, tidx - max_words_span + 1)
        key = (did, w0)
        if key in seen_win:
            continue
        seen_win.add(key)
        w1 = min(len(doc.tokens), tidx + max_words_span + 1)
        windows.append((" ".join(doc.tokens[w0:w1]), did))
    return windows


def solve_hangman_pattern(
    pattern: str,
    *,
    script: str = "auto",
    metrics: ScribeHorizontalMetrics | None = None,
    target_width_px: float | None = None,
    width_tol_frac: float = 0.28,
    gap_flex: int = 1,
    top_k: int = 8,
    index: GroundTruthLacunaIndex | None = None,
    corpus_lines: list[str] | None = None,
    exclude_doc_id: str | None = None,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Solve a Hangman / gapped manuscript phrase strictly against human-transcribed corpora + physical width!

    Examples:
      - `solve_hangman_pattern("Th___s_a__est", corpus_lines=["This is a test of the system"])`
        -> returns `"This is a test"` at Rank 1!
      - `solve_hangman_pattern("יוכד _זן דרה_", script="hebrew", metrics=m, target_width_px=235.0)`
        -> returns attested Genizah medical dosage phrases matching both visible letters AND `235px` width!
    """
    raw = (pattern or "").strip()
    if not raw:
        return {"status": "abstained", "reason": "Empty Hangman pattern.", "candidates": []}

    sc = _detect_script_from_text(raw) if script == "auto" else script.strip().lower()
    rx, anchors, min_len, max_len = compile_hangman_pattern(raw, script=sc, gap_flex=gap_flex)
    est_words = max(2, min(8, (max_len // 3) + 2))

    if corpus_lines is not None:
        windows = [(ln, f"custom:{i}") for i, ln in enumerate(corpus_lines) if ln and ln.strip()]
    else:
        idx = index if index is not None else get_ground_truth_lacuna_index(data_root=data_root or Path("data"))
        windows = _extract_candidate_windows_from_index(
            idx, sc, anchors, max_words_span=est_words, exclude_doc_id=exclude_doc_id
        )

    matched_counts: Counter[str] = Counter()
    matched_docs: dict[str, set[str]] = {}
    display_form: dict[str, str] = {}

    for win_txt, did in windows:
        norm_win = _normalize_for_match(win_txt, sc)
        for m in rx.finditer(norm_win):
            cand_norm = m.group(1).strip()
            if not cand_norm:
                continue
            matched_counts[cand_norm] += 1
            matched_docs.setdefault(cand_norm, set()).add(did)
            if cand_norm not in display_form:
                # Recover display casing/finals from original window slice when length matches
                s0, s1 = m.start(1), m.end(1)
                orig_clean = re.sub(r"\s+", " ", win_txt).strip()
                display_form[cand_norm] = orig_clean[s0:s1] if len(orig_clean) == len(norm_win) else cand_norm

    if not matched_counts:
        return {
            "status": "abstained",
            "reason": f"No human-transcribed {sc} corpus phrase matches pattern `{raw}`.",
            "script": sc,
            "pattern": raw,
            "anchors": anchors,
            "candidates": [],
        }

    # Score every attested candidate by (a) physical pixel-width fit + (b) corpus frequency across docs
    scored_cands: list[dict[str, Any]] = []
    target_chars = len(raw.replace("[", "").replace("]", ""))
    for cand_norm, freq in matched_counts.items():
        disp = display_form.get(cand_norm, cand_norm)
        doc_n = len(matched_docs.get(cand_norm, set()))
        width_fit = 1.0
        est_px = None
        width_z = None

        if metrics is not None and target_width_px is not None and target_width_px > 0:
            est_px, est_std = metrics.estimate_width(cand_norm)
            tol_px = max(target_width_px * width_tol_frac, est_std * 2.2, metrics.char_width_px * 1.4)
            err = abs(est_px - target_width_px)
            if err > tol_px:
                continue  # Physically impossible: does not fit the measured horizontal gap on this scroll!
            width_z = round(err / max(1.0, est_std), 2)
            width_fit = math.exp(-0.5 * ((err / max(1.0, tol_px * 0.65)) ** 2))
        else:
            # Character-length fit relative to the `_` count
            len_err = abs(len(cand_norm) - target_chars)
            width_fit = math.exp(-0.35 * len_err)

        freq_score = math.log1p(freq) + 0.6 * math.log1p(doc_n)
        combined = round(freq_score * (0.35 + 0.65 * width_fit), 4)
        scored_cands.append(
            {
                "phrase": disp,
                "normalized": cand_norm,
                "score": combined,
                "corpus_freq": int(freq),
                "corpus_docs": int(doc_n),
                "width_fit": round(width_fit, 3),
                "est_width_px": est_px,
                "target_width_px": target_width_px,
                "width_z": width_z,
                "char_len": len(cand_norm),
            }
        )

    if not scored_cands:
        return {
            "status": "abstained",
            "reason": (
                f"Pattern `{raw}` matched {len(matched_counts)} phrase(s), but NONE fit the measured "
                f"physical gap width ({target_width_px}px ± {int(width_tol_frac * 100)}%)."
            ),
            "script": sc,
            "pattern": raw,
            "anchors": anchors,
            "candidates": [],
        }

    scored_cands.sort(key=lambda c: (-c["score"], -c["width_fit"], -c["corpus_freq"]))
    top = scored_cands[:top_k]
    conf = "HIGH" if (top[0]["width_fit"] >= 0.72 and (len(top) == 1 or top[0]["score"] >= top[1]["score"] * 1.25)) else "MEDIUM"
    return {
        "status": "matched",
        "confidence_tier": conf,
        "script": sc,
        "pattern": raw,
        "anchors": anchors,
        "target_width_px": target_width_px,
        "metrics": metrics.to_dict() if metrics is not None else None,
        "total_matched_unique": len(scored_cands),
        "candidates": top,
    }


def solve_physical_gap_between_anchors(
    left_anchor: str,
    right_anchor: str,
    gap_px: float,
    metrics: ScribeHorizontalMetrics,
    *,
    top_k: int = 8,
    index: GroundTruthLacunaIndex | None = None,
    corpus_lines: list[str] | None = None,
    exclude_doc_id: str | None = None,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Fill a physical horizontal gap of `gap_px` pixels between `left_anchor` and `right_anchor`."""
    min_c, max_c, est_c = metrics.char_budget_for_gap(gap_px, include_spaces=True)
    # Construct Hangman pattern spanning left_anchor + estimated missing chars + right_anchor
    left_w = (left_anchor or "").strip().split()
    right_w = (right_anchor or "").strip().split()
    l_tok = left_w[-1] if left_w else ""
    r_tok = right_w[0] if right_w else ""
    underscores = "_" * max(1, int(round(est_c)))
    pat = f"{l_tok} {underscores} {r_tok}".strip()
    # Full span width = left token + gap_px + right token (uncertainty lives in gap_px, not legible anchors!)
    lw_px, _ = metrics.estimate_width(l_tok)
    rw_px, _ = metrics.estimate_width(r_tok)
    total_target_px = round(lw_px + gap_px + rw_px, 1)
    gap_tol_frac = min(0.28, max(0.14, (gap_px * 0.28) / max(1.0, total_target_px)))
    flex = max(2, int(round((max_c - min_c) / 2.0)) + 1)
    res = solve_hangman_pattern(
        pat,
        script=metrics.script,
        metrics=metrics,
        target_width_px=total_target_px,
        width_tol_frac=gap_tol_frac,
        gap_flex=flex,
        top_k=top_k,
        index=index,
        corpus_lines=corpus_lines,
        exclude_doc_id=exclude_doc_id,
        data_root=data_root,
    )
    res["gap_px"] = round(gap_px, 1)
    res["char_budget"] = {"min": min_c, "max": max_c, "est": est_c}
    return res
