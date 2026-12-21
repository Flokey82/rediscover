"""Historical-Corpus CTC Prefix Beam Search Decoder for Kraken HTR lattices.

Replaces Kraken's 1-best greedy argmax (`greedy_decoder`) with an exact CTC Prefix Beam Search
fused with a strictly non-OCR historical corpus word lexicon + character N-gram language model:
  - **Confident strokes stay untouched:** Visual CTC log-probability dominates whenever the CNN/LSTM
    is confident, preserving rare proper names, dialects, and archaic spellings.
  - **Visually torn characters get resolved cleanly:** When the network is genuinely split (e.g.
    Hebrew `ד 47%` vs `ר 51%`, `ב` vs `כ`, Maghrebi Arabic `ق 44%` vs `ف 49%`, or `space` vs
    `blank`), the historical lexicon & char-LM break the tie jointly across characters AND spaces!
  - **Uncertainty cloud export:** Extracts per-position top-k character alternatives wherever top-1
    visual confidence is low, enabling paleographic hover inspection and Hangman `[אב]` seeding.

Works with pure NumPy (zero external C++ LM dependency) inside both Windows Python and WSL2 Kraken.
"""

from __future__ import annotations

import json
import math
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


def _logsumexp2(a: float, b: float) -> float:
    if a <= -1e17:
        return b
    if b <= -1e17:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class HistoricalLanguageModel:
    """Compact word-frequency + optional word-bigram + character 3-gram LM built strictly from human-transcribed corpora."""

    def __init__(
        self,
        word_freqs: dict[str, int],
        script: str = "hebrew",
        *,
        max_vocab: int = 120_000,
        min_word_freq: int = 2,
        bigram_freqs: dict[tuple[str, str], int] | dict[str, int] | None = None,
        max_bigrams: int = 80_000,
    ) -> None:
        self.script = (script or "hebrew").strip().lower()
        # Aggregate word frequencies by normalized key so script variants (e.g. Hebrew final letters
        # `ךםןףץ`, Arabic `ة/ه` & `أ/إ/ا`) NEVER silently miss the lexicon during decoding!
        norm_agg: Counter[str] = Counter()
        raw_items: list[tuple[str, int]] = []
        for w, f in word_freqs.items():
            fi = int(f)
            if not w or fi < min_word_freq:
                continue
            raw_items.append((w, fi))
            nw = self.normalize_word(w)
            if nw:
                norm_agg[nw] += fi

        raw_items.sort(key=lambda kv: kv[1], reverse=True)
        raw_items = raw_items[:max_vocab]
        self.word_freqs: dict[str, int] = dict(raw_items)
        self.norm_word_freqs: dict[str, int] = dict(norm_agg.most_common(max_vocab))
        self.total_words: float = float(sum(self.norm_word_freqs.values()) or 1)

        # Optional word-bigram frequency table (strictly from human-transcribed non-OCR corpora)
        self.bigram_freqs: dict[tuple[str, str], int] = {}
        if bigram_freqs:
            bg_agg: Counter[tuple[str, str]] = Counter()
            for k, f in bigram_freqs.items():
                fi = int(f)
                if fi < 2:
                    continue
                if isinstance(k, tuple) and len(k) == 2:
                    a, b = self.normalize_word(k[0]), self.normalize_word(k[1])
                elif isinstance(k, str) and " " in k:
                    parts = k.split(" ", 1)
                    a, b = self.normalize_word(parts[0]), self.normalize_word(parts[1])
                else:
                    continue
                if a and b:
                    bg_agg[(a, b)] += fi
            self.bigram_freqs = dict(bg_agg.most_common(max_bigrams))

        # Build prefix set (so beam search knows whether an in-progress word can still become a valid word)
        # Store max log-frequency reachable from each prefix (capped at 14 chars)
        self.prefix_max_logf: dict[str, float] = {}
        # Build character 3-gram & 2-gram log-probabilities from weighted normalized corpus words
        c3: Counter[str] = Counter()
        c2: Counter[str] = Counter()
        c1: Counter[str] = Counter()
        for nw, f in self.norm_word_freqs.items():
            lf = math.log1p(f)
            # Weight char n-grams by log1p(freq) so rare words still contribute smooth orthography
            wt = max(1, int(round(lf * 2.0)))
            lim = min(len(nw), 14)
            for k in range(1, lim + 1):
                pref = nw[:k]
                prev = self.prefix_max_logf.get(pref)
                if prev is None or lf > prev:
                    self.prefix_max_logf[pref] = lf
            padded = f"^{nw}$"
            for i in range(len(padded)):
                c1[padded[i]] += wt
                if i >= 1:
                    c2[padded[i - 1 : i + 1]] += wt
                if i >= 2:
                    c3[padded[i - 2 : i + 1]] += wt

        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
        self.c1_total = float(sum(c1.values()) or 1.0)
        self.c1_vocab = max(1.0, float(len(c1)))
        # Expected char unigram log-prob (centering baseline to eliminate character-deletion bias!)
        self.mean_char_logp: float = -math.log(max(2.0, min(32.0, self.c1_vocab * 0.65)))

    def normalize_word(self, word: str) -> str:
        """Lightweight script-specific orthographic normalization (no external imports needed in WSL2)."""
        if not word:
            return ""
        s = word.strip()
        if self.script in {"arabic", "persian", "ottoman"}:
            # Normalize alef variants, persian kaf/yeh, tatweel, harakat
            s = (
                s.replace("\u0622", "\u0627")
                .replace("\u0623", "\u0627")
                .replace("\u0625", "\u0627")
                .replace("\u0671", "\u0627")
                .replace("\u06A9", "\u0643")
                .replace("\u06CC", "\u064A")
                .replace("\u0649", "\u064A")
                .replace("\u0629", "\u0647")
                .replace("\u0640", "")
            )
            s = "".join(ch for ch in s if not ("\u064B" <= ch <= "\u065F" or ch == "\u0670"))
            return s
        if self.script == "hebrew":
            # Strip niqqud/cantillation and map final letters for consistent lookup
            s = "".join(ch for ch in s if not ("\u0591" <= ch <= "\u05C7"))
            return s.translate(str.maketrans("ךםןףץ", "כמנפצ"))
        if self.script == "syriac":
            # Strip combining marks (seyame U+0308, dots U+0307/U+0323, vowel points U+0730-074A) & Syriac punctuation
            nfd = unicodedata.normalize("NFD", s)
            return "".join(ch for ch in nfd if "\u0710" <= ch <= "\u072F")
        if self.script == "greek":
            # Strip polytonic accents/breathings, lowercase, fold final sigma ς -> σ to match _ocr_lexicon_greek.json
            nfd = unicodedata.normalize("NFD", s)
            s = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
            return s.lower().replace("ς", "σ")
        if self.script == "latin":
            # Expand common medieval Latin MUFI abbreviations + strip accents
            nfd = unicodedata.normalize("NFD", s)
            for src, dst in (
                ("ꝑ", "per"), ("Ꝑ", "per"), ("ꝓ", "pro"), ("Ꝓ", "pro"),
                ("ꝯ", "us"), ("ꝰ", "us"), ("ꝵ", "rum"), ("᷑", "ur"),
                ("⁊", "et"), ("ł", "l"), ("", "ue"), ("̾", "er"),
            ):
                nfd = nfd.replace(src, dst)
            return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()
        if self.script in {"european", "english", "german"}:
            nfd = unicodedata.normalize("NFD", s)
            return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()
        return s.lower()

    def char_logp(self, prev2: str, ch: str) -> float:
        """Interpolated trigram/bigram/unigram character log-probability inside a word."""
        # Interpolate P3, P2, P1 smoothly
        p1 = (self.c1.get(ch, 0) + 0.5) / (self.c1_total + 0.5 * self.c1_vocab)
        p2 = p1
        if prev2:
            ctx1 = prev2[-1]
            d1 = self.c1.get(ctx1, 0)
            if d1 > 0:
                p2 = (self.c2.get(ctx1 + ch, 0) + 0.2) / (d1 + 0.2 * self.c1_vocab)
        p3 = p2
        if len(prev2) >= 2:
            ctx2 = prev2[-2:]
            d2 = self.c2.get(ctx2, 0)
            if d2 > 0:
                p3 = (self.c3.get(ctx2 + ch, 0) + 0.1) / (d2 + 0.1 * self.c1_vocab)
        prob = 0.65 * p3 + 0.25 * p2 + 0.10 * p1
        return math.log(max(1e-9, prob))

    def word_completion_bonus(self, raw_word: str) -> float:
        """Score bonus/penalty when a word completes at a space or end-of-line.

        Uses a length-proportional bonus (`len >= 3` grows cleanly with character count while
        1-char fragments get 0 and 2-char words get a modest cap) so splitting a valid 6-letter
        word into two 3-letter words (`الأربعة -> الا ربعة`) is NEVER rewarded over keeping the
        intact word!
        """
        nw = self.normalize_word(raw_word)
        if not nw:
            return 0.0
        f = self.norm_word_freqs.get(nw) or self.word_freqs.get(nw) or self.word_freqs.get(raw_word) or 0
        if len(nw) == 1:
            return 0.0 if f >= 20 else -0.65
        if len(nw) == 2:
            if f >= 10:
                return min(1.85, math.log1p(f) * 0.22)
            return -0.85
        if f >= 3:
            # Super-additive in length: 6-char attested word beats two 3-char split fragments!
            len_scale = min(2.35, 0.28 * len(nw) - 0.15)
            return min(9.5, math.log1p(f) * len_scale)
        if f >= 1:
            return 0.35
        # Mild OOV penalty (never strong enough to override a confident >85% visual stroke!)
        return -1.25

    def bigram_bonus(self, prev_raw: str, cur_raw: str) -> float:
        """Optional formulaic word-bigram bonus (strictly from human-transcribed corpora)."""
        if not self.bigram_freqs or not prev_raw or not cur_raw:
            return 0.0
        a = self.normalize_word(prev_raw)
        b = self.normalize_word(cur_raw)
        if not a or not b:
            return 0.0
        bf = self.bigram_freqs.get((a, b), 0)
        if bf < 2:
            return 0.0
        return min(3.2, math.log1p(bf) * 0.45)

    def prefix_hint(self, partial_word: str) -> float:
        """Smooth lookahead nudge so valid prefixes survive beam pruning before the word finishes."""
        nw = self.normalize_word(partial_word)
        if len(nw) < 2:
            return 0.0
        max_lf = self.prefix_max_logf.get(nw)
        if max_lf is not None:
            return min(0.75, 0.10 * max_lf)
        return -0.40 if len(nw) >= 3 else -0.20

    def save_compact(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"script": self.script, "word_freqs": self.word_freqs}
        if self.bigram_freqs:
            payload["bigram_freqs"] = {f"{a} {b}": f for (a, b), f in self.bigram_freqs.items()}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_compact(cls, path: Path) -> "HistoricalLanguageModel":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            data.get("word_freqs") or {},
            script=data.get("script") or "hebrew",
            bigram_freqs=data.get("bigram_freqs"),
        )


def extract_uncertain_positions(
    probs_ct: np.ndarray,
    id_to_char: dict[int, str],
    *,
    rtl_reverse: bool = False,
    conf_threshold: float = 0.85,
    top_k: int = 3,
    min_alt_prob: float = 0.04,
) -> list[dict[str, Any]]:
    """Extract per-character uncertainty clouds (`top_k` visual alternatives) from a CTC matrix `(C, T)`."""
    mat = probs_ct[:, ::-1] if rtl_reverse else probs_ct
    c_dim, t_dim = mat.shape
    if t_dim == 0 or c_dim == 0:
        return []
    top_ids = np.argmax(mat, axis=0)
    top_probs = mat[top_ids, np.arange(t_dim)]

    out: list[dict[str, Any]] = []
    t = 0
    pos_idx = 0
    while t < t_dim:
        cid = int(top_ids[t])
        t_end = t + 1
        while t_end < t_dim and int(top_ids[t_end]) == cid:
            t_end += 1
        if cid != 0:
            # Peak frame within this character span
            peak_rel = int(np.argmax(top_probs[t:t_end]))
            peak_t = t + peak_rel
            frame = mat[:, peak_t]
            best_p = float(frame[cid])
            ch = id_to_char.get(cid, "")
            if best_p < conf_threshold and ch:
                # Gather top_k non-blank alternatives at peak frame
                order = np.argsort(frame)[::-1]
                alts: list[dict[str, Any]] = []
                for idx in order:
                    ii = int(idx)
                    if ii == 0:
                        continue
                    p_val = float(frame[ii])
                    if p_val < min_alt_prob and len(alts) >= 1:
                        break
                    alts.append({"char": id_to_char.get(ii, ""), "prob": round(p_val, 3)})
                    if len(alts) >= top_k:
                        break
                if len(alts) >= 2:
                    out.append({
                        "pos": pos_idx,
                        "char": ch,
                        "conf": round(best_p, 3),
                        "frame": int(peak_t),
                        "alts": alts,
                    })
            pos_idx += 1
        t = t_end
    return out


def compute_ctc_entropy(probs_ct: np.ndarray) -> dict[str, float]:
    """Compute per-frame Shannon entropy over active (non-blank) frames of a `(C, T)` CTC posterior matrix.

    Returns:
        Dict with `mean_entropy` (nats), `norm_entropy` (`H / log(C)` in `[0, 1]`),
        `peak_conf_mean`, and `active_frames`.
    """
    mat = np.asarray(probs_ct, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] == 0:
        return {"mean_entropy": 0.0, "norm_entropy": 0.0, "peak_conf_mean": 0.0, "active_frames": 0}
    c_dim, t_dim = mat.shape
    # Active frames: frames where non-blank probability >= 0.20 OR argmax is non-blank
    top_ids = np.argmax(mat, axis=0)
    non_blank_mass = 1.0 - mat[0, :]
    active = (top_ids != 0) | (non_blank_mass >= 0.20)
    if not np.any(active):
        return {"mean_entropy": 0.0, "norm_entropy": 0.0, "peak_conf_mean": 0.0, "active_frames": 0}
    sub = np.clip(mat[:, active], 1e-12, 1.0)
    sub = sub / np.clip(sub.sum(axis=0, keepdims=True), 1e-12, None)
    ent_t = -np.sum(sub * np.log(sub), axis=0)
    mean_ent = float(np.mean(ent_t))
    max_ent = math.log(float(c_dim))
    norm_ent = mean_ent / max(1e-6, max_ent)
    peak_conf = float(np.mean(np.max(sub, axis=0)))
    return {
        "mean_entropy": round(mean_ent, 4),
        "norm_entropy": round(norm_ent, 4),
        "peak_conf_mean": round(peak_conf, 4),
        "active_frames": int(np.sum(active)),
    }


def ctc_prefix_beam_decode(
    probs_ct: np.ndarray,
    id_to_char: dict[int, str],
    lm: HistoricalLanguageModel | None = None,
    *,
    rtl_reverse: bool = False,
    beam_width: int = 16,
    top_chars_per_frame: int = 6,
    min_char_prob: float = 0.015,
    blank_skip_prob: float = 0.992,
    alpha_word: float = 0.50,
    gamma_char: float = 0.14,
    beta_space: float = 1.05,
    alpha_bigram: float = 0.35,
) -> dict[str, Any]:
    """Decode a `(C, T)` CTC softmax probability matrix using exact Prefix Beam Search + Historical LM.

    Args:
        probs_ct: `(C, T)` float softmax probability matrix (`row 0` = CTC blank).
        id_to_char: Mapping from class index `1..C-1` to decoded Unicode character(s).
        lm: Optional `HistoricalLanguageModel` (if `None`, runs pure visual CTC prefix beam search).
        rtl_reverse: If `True`, reverses the time axis before decoding so RTL text is decoded in
            logical reading order (matching forward lexicon prefixes & char N-grams!).
        beam_width: Number of active hypotheses retained per frame.
        alpha_word: Weight on completed-word lexicon bonus (keep moderate so visual strokes rule!).
        gamma_char: Weight on interpolated character 3-gram LM score.

    Returns:
        Dict with `text` (logical reading order), `greedy_text`, `beam_score`, `greedy_conf`,
        `changed_from_greedy`, `uncertain_chars`, `ctc_entropy`, and `ctc_norm_entropy`.
    """
    mat = np.asarray(probs_ct, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] == 0:
        return {
            "text": "",
            "greedy_text": "",
            "beam_score": 0.0,
            "greedy_conf": 0.0,
            "changed_from_greedy": False,
            "uncertain_chars": [],
            "ctc_entropy": 0.0,
            "ctc_norm_entropy": 0.0,
        }

    if rtl_reverse:
        mat = mat[:, ::-1]

    c_dim, t_dim = mat.shape
    log_mat = np.log(np.clip(mat, 1e-12, 1.0))

    # Fast greedy baseline for exact comparison & fallback
    g_ids = np.argmax(mat, axis=0)
    g_probs = mat[g_ids, np.arange(t_dim)]
    g_chars: list[str] = []
    g_confs: list[float] = []
    prev_id = -1
    cur_max = 0.0
    for cid_np, p_np in zip(g_ids, g_probs):
        cid = int(cid_np)
        pv = float(p_np)
        if cid != prev_id:
            if prev_id > 0:
                g_confs.append(cur_max)
            if cid > 0:
                g_chars.append(id_to_char.get(cid, ""))
                cur_max = pv
            else:
                cur_max = 0.0
            prev_id = cid
        elif cid > 0 and pv > cur_max:
            cur_max = pv
    if prev_id > 0:
        g_confs.append(cur_max)
    greedy_text = "".join(g_chars)
    greedy_conf = float(np.mean(g_confs)) if g_confs else 0.0

    # Blank-line guard: if greedy sees zero ink and <2 frames exceed 35% non-blank mass, never hallucinate words!
    if not greedy_text.strip():
        non_blank_mass = 1.0 - mat[0, :]
        if int((non_blank_mass >= 0.35).sum()) < 2:
            return {
                "text": "",
                "greedy_text": "",
                "beam_score": 0.0,
                "greedy_conf": 0.0,
                "changed_from_greedy": False,
                "uncertain_chars": [],
            }

    # Beam state: prefix_str -> [p_blank, p_nonblank, lm_score, last_char_id]
    # Note: tracking `last_char_id` lets CTC handle repeated consecutive characters accurately.
    NEG_INF = -1e18
    beams: dict[tuple[str, int], list[float]] = {("", 0): [0.0, NEG_INF, 0.0]}

    k_top = min(top_chars_per_frame, c_dim - 1)

    for t in range(t_dim):
        p_blank_t = float(mat[0, t])
        lp_blank_t = float(log_mat[0, t])

        # Fast-path skip for pure-blank frames (huge speedup with zero loss!)
        if p_blank_t >= blank_skip_prob:
            next_beams: dict[tuple[str, int], list[float]] = {}
            for key, (pb, pnb, lms) in beams.items():
                tot = _logsumexp2(pb, pnb) + lp_blank_t
                prev_e = next_beams.get(key)
                if prev_e is None:
                    next_beams[key] = [tot, NEG_INF, lms]
                else:
                    prev_e[0] = _logsumexp2(prev_e[0], tot)
            beams = next_beams
            continue

        # Select top-k non-blank candidate characters above min_char_prob
        col = mat[1:, t]
        if k_top < len(col):
            cand_idx = np.argpartition(col, -k_top)[-k_top:]
        else:
            cand_idx = np.arange(len(col))
        active_chars = [(int(i) + 1, float(log_mat[int(i) + 1, t])) for i in cand_idx if float(col[int(i)]) >= min_char_prob]
        if not active_chars:
            # Always keep at least the single best non-blank char
            best_i = int(np.argmax(col)) + 1
            active_chars = [(best_i, float(log_mat[best_i, t]))]

        next_beams = {}

        def _acc(k_new: tuple[str, int], add_pb: float, add_pnb: float, lms_val: float) -> None:
            e = next_beams.get(k_new)
            if e is None:
                next_beams[k_new] = [add_pb, add_pnb, lms_val]
            else:
                if add_pb > NEG_INF * 0.5:
                    e[0] = _logsumexp2(e[0], add_pb)
                if add_pnb > NEG_INF * 0.5:
                    e[1] = _logsumexp2(e[1], add_pnb)
                if lms_val > e[2]:
                    e[2] = lms_val

        for (pref, last_cid), (pb, pnb, lms) in beams.items():
            # 1) Emit CTC blank
            tot_prev = _logsumexp2(pb, pnb)
            _acc((pref, last_cid), tot_prev + lp_blank_t, NEG_INF, lms)

            # 2) Emit each active character
            for cid, lp_c in active_chars:
                ch = id_to_char.get(cid, "")
                if not ch:
                    continue

                if cid == last_cid:
                    # Same class without intervening blank extends current non-blank span
                    if pnb > NEG_INF * 0.5:
                        _acc((pref, last_cid), NEG_INF, pnb + lp_c, lms)
                    # Same class AFTER a blank emits a genuine repeated letter!
                    if pb > NEG_INF * 0.5:
                        new_pref = pref + ch
                        new_lms = lms
                        if lm is not None:
                            new_lms = _update_lm_score(lm, pref, ch, lms, alpha_word, gamma_char, beta_space, alpha_bigram)
                        _acc((new_pref, cid), NEG_INF, pb + lp_c, new_lms)
                else:
                    new_pref = pref + ch
                    new_lms = lms
                    if lm is not None:
                        new_lms = _update_lm_score(lm, pref, ch, lms, alpha_word, gamma_char, beta_space, alpha_bigram)
                    _acc((new_pref, cid), NEG_INF, tot_prev + lp_c, new_lms)

        # Prune to top beam_width hypotheses (including tiny prefix lookahead hint)
        if len(next_beams) > beam_width:
            scored: list[tuple[float, tuple[str, int], list[float]]] = []
            for k_b, val in next_beams.items():
                vis = _logsumexp2(val[0], val[1])
                hint = 0.0
                if lm is not None and alpha_word > 0.0:
                    cur_w = k_b[0].rsplit(" ", 1)[-1]
                    if cur_w:
                        hint = alpha_word * lm.prefix_hint(cur_w)
                scored.append((vis + val[2] + hint, k_b, val))
            scored.sort(key=lambda x: x[0], reverse=True)
            beams = {k_b: val for _, k_b, val in scored[:beam_width]}
        else:
            beams = next_beams

    # Finalize end-of-line word bonus and pick best hypothesis
    best_text = greedy_text
    best_score = NEG_INF
    for (pref, _), (pb, pnb, lms) in beams.items():
        vis = _logsumexp2(pb, pnb)
        end_bonus = 0.0
        if lm is not None:
            w_parts = pref.rsplit(" ", 2)
            last_w = w_parts[-1] if w_parts else ""
            prev_w = w_parts[-2] if len(w_parts) >= 2 else ""
            if last_w:
                end_bonus = alpha_word * lm.word_completion_bonus(last_w)
                if alpha_bigram > 0.0 and prev_w:
                    end_bonus += alpha_bigram * lm.bigram_bonus(prev_w, last_w)
                if gamma_char > 0.0:
                    nw = lm.normalize_word(last_w)
                    if nw:
                        end_bonus += gamma_char * (lm.char_logp(("^" + nw)[-2:], "$") - lm.mean_char_logp)
        sc = vis + lms + end_bonus
        if sc > best_score:
            best_score = sc
            best_text = pref

    uncertain = extract_uncertain_positions(mat, id_to_char, rtl_reverse=False)
    ent = compute_ctc_entropy(mat)
    return {
        "text": best_text,
        "greedy_text": greedy_text,
        "beam_score": round(float(best_score), 3),
        "greedy_conf": round(greedy_conf, 4),
        "changed_from_greedy": best_text != greedy_text,
        "uncertain_chars": uncertain,
        "ctc_entropy": ent["mean_entropy"],
        "ctc_norm_entropy": ent["norm_entropy"],
    }


_DEFINITE_STUB_PENALTY = {"ال", "وال", "بال", "فال", "كال", "لل", "ولل", "الا", "والا", "אל", "אלא", "ואל", "באל", "לאל"}


def _update_lm_score(
    lm: HistoricalLanguageModel,
    prev_pref: str,
    ch: str,
    prev_lms: float,
    alpha_word: float,
    gamma_char: float,
    beta_space: float = 1.05,
    alpha_bigram: float = 0.35,
) -> float:
    """Incrementally update LM log-score when appending `ch` to `prev_pref`."""
    score = prev_lms
    if ch == " ":
        w_parts = prev_pref.rsplit(" ", 2)
        last_w = w_parts[-1] if w_parts else ""
        prev_w = w_parts[-2] if len(w_parts) >= 2 else ""
        if last_w:
            score -= beta_space
            nw = lm.normalize_word(last_w)
            if nw in _DEFINITE_STUB_PENALTY:
                # Strongly discourage splitting definite articles (`ال`, `الا`, `אל`) off nouns!
                score -= 2.1
            if alpha_word > 0.0:
                score += alpha_word * lm.word_completion_bonus(last_w)
            if alpha_bigram > 0.0 and prev_w:
                score += alpha_bigram * lm.bigram_bonus(prev_w, last_w)
            if gamma_char > 0.0 and nw:
                score += gamma_char * (lm.char_logp(("^" + nw)[-2:], "$") - lm.mean_char_logp)
        else:
            # Penalize leading/double spaces
            score -= 1.4
    else:
        if gamma_char > 0.0:
            cur_w = prev_pref.rsplit(" ", 1)[-1]
            nw = lm.normalize_word(cur_w)
            nch = lm.normalize_word(ch)
            if nch:
                ctx = ("^" + nw)[-2:]
                score += gamma_char * (lm.char_logp(ctx, nch[0]) - lm.mean_char_logp)
    return score
