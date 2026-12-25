"""Track 3 (`§14.6`): Cursive & Joining-Script Living Font Engines + CTC Forced-Alignment Bridge.

Extends `allograph_font.py` (discrete/semi-joining scripts) with four production-ready engines:
  1. **Post-Wave 6 CTC Forced-Alignment Bridge (`ctc_viterbi_forced_align`, `extract_ctc_char_boxes`,
     `harvest_bank_via_ctc_alignment`):** Runs exact log-space Viterbi CTC forced alignment over
     Kraken / Wave 6 `PP-OCRv6` `(T, C)` posteriors strictly against **human ground-truth
     transcriptions** (never OCR predictions!) to produce pixel-exact character & PAW bounding boxes.
  2. **Arabic & Syriac Joining-Script Engine (`classify_joining_positions`, `segment_paws`,
     `measure_join_anchors`, `separate_rasm_and_dots`, `render_joining_living_font_line`):**
     Partitions characters into contextual Unicode joining buckets (`iso / init / med / fin`),
     supports atomic PAW & calligraphic ligature grafting (`لا`, `لم`, `في`, `ال`, Syriac `ܬܐ`),
     measures entry/exit anchor heights `(y_in, y_out)`, renders ink-matched sub-pixel baseline
     connector / *kashida* bridges, and separates *rasm* skeletons from floating *iʿjām* dots.
  3. **Devanagari *Shirorekhā* & Conjunct *Akṣara* Engine (`segment_devanagari_aksaras`,
     `render_devanagari_living_font_line`):** Segments Sanskrit/Hindi words into complete
     orthographic *akṣaras* (consonant + halant conjuncts + *mātrā* signs), anchors them to the
     hanging *shirorekhā* topline, and synthesizes a continuous nib-matched word-wide headline bar.
  4. **Flowing European Cursive & German *Kurrent* Engine (`tokenize_cursive_with_ligatures`,
     `render_cursive_european_line`):** Harvests/renders top-K cursive bigram/ligature chunks
     (`sch`, `ch`, `ck`, `st`, `qu`, `en`, `er`, `στ`, `ου`, `אל`) with entry/exit upstroke
     tangent connectors.
"""

from __future__ import annotations

import math
import random
import unicodedata
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from rediscover.ocr.synth_lab.allograph_font import (
    AllographBank,
    AllographGlyph,
    _apply_mild_elastic_warp,
    _sample_harmonized_ink_bgr,
    harvest_from_char_boxes,
)
from rediscover.ocr.synth_lab.multi_orient_composer import IsolatedLine

# ---------------------------------------------------------------------------
# 1. Post-Wave 6 Exact CTC Viterbi Forced-Alignment Bridge (Zero OCR Feedback!)
# ---------------------------------------------------------------------------


def ctc_viterbi_forced_align(
    log_probs: np.ndarray,
    target_ids: Sequence[int],
    *,
    blank_id: int = 0,
) -> list[tuple[int, int, int, float]]:
    """Exact log-space Viterbi CTC forced alignment against a human ground-truth token sequence.

    Args:
      log_probs: `(T, C)` float array of log-probabilities (or log-softmax logits).
      target_ids: Non-blank class indices `[c_0, c_1, ..., c_{L-1}]` derived strictly from human GT.
      blank_id: CTC blank channel index (Kraken / PP-OCRv6 default: `0`).

    Returns:
      List of `(token_pos, t_start, t_end_excl, mean_prob)` for each element of `target_ids`.
      Returns empty list if `T < len(target_ids)` or alignment is impossible.
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    if lp.ndim != 2 or lp.shape[0] == 0 or not target_ids:
        return []
    T, C = lp.shape
    L = len(target_ids)
    # Extended CTC state sequence: [blank, c_0, blank, c_1, ..., blank] (length S = 2*L + 1)
    S = 2 * L + 1
    ext = [blank_id] * S
    for i, cid in enumerate(target_ids):
        if cid < 0 or cid >= C or cid == blank_id:
            return []
        ext[2 * i + 1] = int(cid)

    # Check minimum required frames (repeated adjacent identical tokens require >= 1 blank between)
    min_frames = L + sum(1 for i in range(1, L) if target_ids[i] == target_ids[i - 1])
    if T < min_frames:
        return []

    NEG_INF = -1e18
    dp = np.full((T, S), NEG_INF, dtype=np.float64)
    back = np.full((T, S), -1, dtype=np.int32)

    dp[0, 0] = lp[0, blank_id]
    dp[0, 1] = lp[0, ext[1]]

    for t in range(1, T):
        row = lp[t]
        prev = dp[t - 1]
        for s in range(S):
            best_val = prev[s]
            best_prev = s
            if s >= 1 and prev[s - 1] > best_val:
                best_val = prev[s - 1]
                best_prev = s - 1
            # Skip blank transition allowed between two DIFFERENT non-blank labels
            if s >= 2 and ext[s] != blank_id and ext[s] != ext[s - 2]:
                if prev[s - 2] > best_val:
                    best_val = prev[s - 2]
                    best_prev = s - 2
            if best_val > NEG_INF * 0.5:
                dp[t, s] = best_val + row[ext[s]]
                back[t, s] = best_prev

    end_s = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    if dp[T - 1, end_s] <= NEG_INF * 0.5:
        return []

    path = [0] * T
    cur = end_s
    for t in range(T - 1, -1, -1):
        path[t] = cur
        if t > 0:
            cur = int(back[t, cur])
            if cur < 0:
                return []

    # Collect contiguous frame spans for each odd state (2*i + 1)
    spans: list[tuple[int, int, int, float]] = []
    for i in range(L):
        st = 2 * i + 1
        frames = [t for t, ps in enumerate(path) if ps == st]
        if not frames:
            continue
        t0, t1 = frames[0], frames[-1] + 1
        probs = np.exp(np.clip(lp[t0:t1, ext[st]], -30.0, 0.0))
        spans.append((i, t0, t1, float(np.mean(probs))))
    return spans


def extract_ctc_char_boxes(
    probs_or_log_probs: np.ndarray,
    id_to_char: dict[int, str],
    gt_text: str,
    image_width: int,
    image_height: int,
    *,
    rtl: bool = False,
    blank_id: int = 0,
    is_log_probs: bool = False,
    positional_joining_script: str | None = None,
    group_paws: bool = False,
) -> list[dict[str, Any]]:
    """Map CTC frame posteriors + human GT text into pixel character/PAW bounding boxes.

    Strictly aligns against `gt_text` (human transcription — never unverified OCR predictions!).
    Accepts either `(T, C)` probabilities (`is_log_probs=False`) or log-probs (`is_log_probs=True`).
    Optionally buckets Arabic/Syriac glyphs into contextual positional keys (`ch@init|med|fin|iso`)
    or merges connected letters into atomic PAW boxes (`group_paws=True`).
    """
    arr = np.asarray(probs_or_log_probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or not gt_text.strip():
        return []
    T, _C = arr.shape
    lp = arr if is_log_probs else np.log(np.clip(arr, 1e-12, 1.0))

    char_to_id: dict[str, int] = {}
    for cid, ch in id_to_char.items():
        if cid != blank_id and ch not in char_to_id:
            char_to_id[ch] = int(cid)

    # Filter GT chars to codec-supported tokens while tracking logical positions
    text_clean = unicodedata.normalize("NFC", gt_text.strip())
    logical_chars: list[str] = []
    target_ids: list[int] = []
    for ch in text_clean:
        cid = char_to_id.get(ch)
        if cid is None:
            nfd = unicodedata.normalize("NFD", ch)
            cid = char_to_id.get(nfd[0]) if nfd else None
        if cid is not None:
            logical_chars.append(ch)
            target_ids.append(cid)

    if not target_ids or T < len(target_ids):
        return []

    # Kraken / PP-OCRv6 CTC frames for RTL lines are often reversed relative to visual X;
    # here we align in logical reading order and flip X coordinates cleanly when `rtl=True`.
    spans = ctc_viterbi_forced_align(lp, target_ids, blank_id=blank_id)
    if not spans:
        return []

    # Expand narrow CTC spike peaks symmetrically to midpoints between adjacent tokens
    n_sp = len(spans)
    centers = [0.5 * (t0 + t1) for _, t0, t1, _ in spans]
    raw_boxes: list[dict[str, Any]] = []
    scale_x = float(max(1, image_width)) / float(T)

    # Optional positional tagging for Arabic/Syriac joining scripts
    pos_tags: list[str] = [""] * len(logical_chars)
    if positional_joining_script in ("arabic", "persian", "ottoman", "syriac"):
        # Compute positional tags per whitespace-delimited word
        w_start = 0
        while w_start < len(logical_chars):
            if logical_chars[w_start].isspace():
                w_start += 1
                continue
            w_end = w_start
            while w_end < len(logical_chars) and not logical_chars[w_end].isspace():
                w_end += 1
            word_str = "".join(logical_chars[w_start:w_end])
            jinfo = classify_joining_positions(word_str, script=positional_joining_script)
            for off, (_ch, pos, _jp, _jn) in enumerate(jinfo):
                if w_start + off < len(pos_tags):
                    pos_tags[w_start + off] = pos
            w_start = w_end

    for idx_s, (tok_i, t0, t1, conf) in enumerate(spans):
        ch = logical_chars[tok_i]
        left_f = 0.5 * (centers[idx_s - 1] + centers[idx_s]) if idx_s > 0 else max(0.0, t0 - 1.5)
        right_f = 0.5 * (centers[idx_s] + centers[idx_s + 1]) if idx_s + 1 < n_sp else min(float(T), t1 + 1.5)
        # Cap expansion at 2.4x local median step so spaces don't bloat edge letters
        if n_sp >= 2:
            steps = [centers[k + 1] - centers[k] for k in range(n_sp - 1) if centers[k + 1] > centers[k]]
            med_step = float(np.median(steps)) if steps else 3.0
            left_f = max(left_f, centers[idx_s] - 1.2 * med_step)
            right_f = min(right_f, centers[idx_s] + 1.2 * med_step)

        if rtl:
            x0 = int(round((float(T) - right_f) * scale_x))
            x1 = int(round((float(T) - left_f) * scale_x))
        else:
            x0 = int(round(left_f * scale_x))
            x1 = int(round(right_f * scale_x))
        x0 = max(0, min(image_width - 1, x0))
        x1 = max(x0 + 1, min(image_width, x1))

        key = f"{ch}@{pos_tags[tok_i]}" if (pos_tags[tok_i] and not ch.isspace()) else ch
        raw_boxes.append(
            {
                "char": key,
                "base_char": ch,
                "position": pos_tags[tok_i],
                "bbox": [x0, 0, x1, int(image_height)],
                "conf": round(conf, 4),
                "frames": [t0, t1],
            }
        )

    if not group_paws or positional_joining_script not in ("arabic", "persian", "ottoman", "syriac"):
        return raw_boxes

    # Merge connected Arabic/Syriac letters into atomic PAW boxes while preserving single letters too
    paw_boxes: list[dict[str, Any]] = []
    cur_group: list[dict[str, Any]] = []

    def _flush_paw() -> None:
        if not cur_group:
            return
        if len(cur_group) == 1:
            paw_boxes.append(cur_group[0])
        else:
            text_paw = "".join(b["base_char"] for b in cur_group)
            xs0 = min(b["bbox"][0] for b in cur_group)
            xs1 = max(b["bbox"][2] for b in cur_group)
            mc = float(np.mean([b["conf"] for b in cur_group]))
            paw_boxes.append(
                {
                    "char": text_paw,
                    "base_char": text_paw,
                    "position": "paw",
                    "bbox": [xs0, 0, xs1, int(image_height)],
                    "conf": round(mc, 4),
                }
            )
            # Also retain constituent positional allographs for fallback rendering!
            paw_boxes.extend(cur_group)
        cur_group.clear()

    for b in raw_boxes:
        if b["base_char"].isspace():
            _flush_paw()
            paw_boxes.append(b)
            continue
        pos = b.get("position", "")
        cur_group.append(b)
        if pos in ("iso", "fin", ""):
            _flush_paw()
    _flush_paw()
    return paw_boxes


def harvest_bank_via_ctc_alignment(
    ctc_line_records: Sequence[dict[str, Any]],
    *,
    bank_id: str,
    script: str,
    is_rtl: bool | None = None,
    eval_root: Path | None = Path("data/eval"),
    exclude_stems: set[str] | None = None,
    min_conf: float = 0.25,
    max_variants_per_char: int = 32,
    positional_joining: bool = False,
    group_paws: bool = False,
) -> AllographBank:
    """End-to-end CTC forced-alignment harvester feeding `harvest_from_char_boxes(...)`.

    Each item in `ctc_line_records` provides:
      - `image_bgr` (or `image_path`), `gt_text` (human GT!), `probs` (or `log_probs`), `id_to_char`
      - Optional: `baseline_y`, `origin_id`, `source_stem`, `line_id`, `is_log_probs`, `blank_id`.
    """
    eff_script = (script or "unknown").strip().lower()
    eff_rtl = is_rtl if is_rtl is not None else eff_script in ("arabic", "persian", "ottoman", "syriac", "hebrew")
    join_sc = eff_script if (positional_joining and eff_script in ("arabic", "persian", "ottoman", "syriac")) else None

    box_records: list[dict[str, Any]] = []
    for rec in ctc_line_records:
        img = rec.get("image_bgr")
        if img is None and rec.get("image_path"):
            p = Path(rec["image_path"])
            if p.exists():
                img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            continue
        h, w = img.shape[:2]
        mat = rec.get("log_probs") if rec.get("log_probs") is not None else rec.get("probs")
        if mat is None:
            continue
        cboxes = extract_ctc_char_boxes(
            mat,
            rec["id_to_char"],
            str(rec.get("gt_text") or ""),
            w,
            h,
            rtl=eff_rtl,
            blank_id=int(rec.get("blank_id", 0)),
            is_log_probs=(rec.get("log_probs") is not None) or bool(rec.get("is_log_probs", False)),
            positional_joining_script=join_sc,
            group_paws=group_paws,
        )
        if not cboxes:
            continue
        box_records.append(
            {
                "image_bgr": img,
                "char_boxes": cboxes,
                "baseline_y": rec.get("baseline_y"),
                "baseline": rec.get("baseline"),
                "origin_id": rec.get("origin_id"),
                "source_stem": rec.get("source_stem"),
                "line_id": rec.get("line_id"),
                "script": eff_script,
            }
        )

    return harvest_from_char_boxes(
        box_records,
        bank_id=bank_id,
        script=eff_script,
        is_rtl=eff_rtl,
        eval_root=eval_root,
        exclude_stems=exclude_stems,
        min_conf=min_conf,
        max_variants_per_char=max_variants_per_char,
    )


# ---------------------------------------------------------------------------
# 2. Arabic & Syriac Joining-Script Engine (Positional + PAW + Kashida Bridge)
# ---------------------------------------------------------------------------

# Right-joining-only letters (join to preceding letter, BREAK before following letter!)
ARABIC_RIGHT_JOINING: frozenset[str] = frozenset(
    "اأإآٱدذرزژوؤةىءۀۏۆۇۈۉۋې"
)
ARABIC_DUAL_JOINING: frozenset[str] = frozenset(
    "بپتثجچحخسشصضطظعغفقکكگلمنههيیئـ"
)
# Syriac right-joining letters (Alaph, Dalath, He, Waw, Zayn, Sadhe, Rish, Taw)
SYRIAC_RIGHT_JOINING: frozenset[str] = frozenset(
    "\u0710\u0715\u0717\u0718\u0719\u0728\u072a\u072c"
)
SYRIAC_DUAL_JOINING: frozenset[str] = frozenset(
    "\u0712\u0713\u071a\u071b\u071d\u071f\u0720\u0721\u0722\u0723\u0725\u0726\u0729\u072b"
)

COMMON_ARABIC_PAWS: tuple[str, ...] = (
    "لا", "لأ", "لإ", "لآ", "في", "من", "على", "ال", "لم", "ما", "عن", "بن", "كل", "هم",
)
COMMON_SYRIAC_PAWS: tuple[str, ...] = (
    "\u072c\u0710",  # Taw-Alaph ligature
    "\u0720\u0710",  # Lamadh-Alaph
    "\u0721\u0722",  # Mim-Nun
)


def _joining_type(ch: str, script: str = "arabic") -> str:
    """Return Unicode joining class: `'D'` (dual), `'R'` (right-only), `'T'` (transparent mark), or `'U'` (non-joining)."""
    if not ch:
        return "U"
    cat = unicodedata.category(ch)
    if cat in ("Mn", "Cf"):
        return "T"
    sc = (script or "arabic").lower()
    if sc == "syriac":
        if ch in SYRIAC_RIGHT_JOINING:
            return "R"
        if ch in SYRIAC_DUAL_JOINING or (0x0710 <= ord(ch) <= 0x072F):
            return "D"
        return "U"
    if ch in ARABIC_RIGHT_JOINING:
        return "R"
    if ch in ARABIC_DUAL_JOINING or (0x0620 <= ord(ch) <= 0x064A) or (0x0671 <= ord(ch) <= 0x06D3):
        return "D"
    return "U"


def classify_joining_positions(
    word: str,
    *,
    script: str = "arabic",
) -> list[tuple[str, str, bool, bool]]:
    """Classify every letter in an Arabic/Persian/Ottoman/Syriac word into `(ch, pos, joins_prev, joins_next)`.

    `pos` is one of `'iso'`, `'init'`, `'med'`, `'fin'`. Transparent combining marks (*ḥarakāt* /
    *seyame*) inherit non-breaking transparency so surrounding letters still join properly.
    """
    chars = list(word)
    types = [_joining_type(c, script) for c in chars]
    n = len(chars)
    out: list[tuple[str, str, bool, bool]] = []
    for i, (ch, jt) in enumerate(zip(chars, types)):
        if jt in ("U", "T"):
            out.append((ch, "iso", False, False))
            continue
        # Find nearest non-transparent preceding letter
        prev_jt = "U"
        for k in range(i - 1, -1, -1):
            if types[k] != "T":
                prev_jt = types[k]
                break
        # Find nearest non-transparent following letter
        next_jt = "U"
        for k in range(i + 1, n):
            if types[k] != "T":
                next_jt = types[k]
                break
        joins_prev = prev_jt == "D" and jt in ("D", "R")
        joins_next = jt == "D" and next_jt in ("D", "R")
        if joins_prev and joins_next:
            pos = "med"
        elif joins_next:
            pos = "init"
        elif joins_prev:
            pos = "fin"
        else:
            pos = "iso"
        out.append((ch, pos, joins_prev, joins_next))
    return out


def segment_paws(word: str, *, script: str = "arabic") -> list[str]:
    """Split an Arabic/Persian/Ottoman/Syriac word into atomic Pieces-of-Arabic-Word (PAWs)."""
    jinfo = classify_joining_positions(word, script=script)
    paws: list[str] = []
    cur: list[str] = []
    for ch, pos, _jp, jn in jinfo:
        cur.append(ch)
        if not jn and _joining_type(ch, script) != "T":
            paws.append("".join(cur))
            cur = []
    if cur:
        paws.append("".join(cur))
    return paws


def measure_join_anchors(alpha_u8: np.ndarray, baseline_y: float) -> tuple[float, float]:
    """Measure `(y_left_anchor, y_right_anchor)` stroke center heights on 3px edge strips."""
    h, w = alpha_u8.shape[:2]
    if h == 0 or w == 0:
        return baseline_y, baseline_y
    band = max(1, min(4, w // 4))
    y_l = baseline_y
    y_r = baseline_y
    for side, strip in (("l", alpha_u8[:, :band]), ("r", alpha_u8[:, max(0, w - band) :])):
        ys = np.nonzero(strip >= 48)[0]
        if ys.size >= 2:
            # Prefer ink near baseline (within ±0.45*h of baseline_y)
            near = ys[np.abs(ys - baseline_y) <= max(6.0, 0.35 * h)]
            val = float(np.median(near)) if near.size >= 2 else float(np.median(ys))
            if side == "l":
                y_l = val
            else:
                y_r = val
    return y_l, y_r


def separate_rasm_and_dots(
    alpha_u8: np.ndarray,
    baseline_y: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate connected *rasm* skeleton from floating *iʿjām* dot clusters / Syriac *seyame*.

    Returns `(rasm_alpha_u8, dots_alpha_u8)` of the same shape as `alpha_u8`.
    """
    h, w = alpha_u8.shape[:2]
    bw = (alpha_u8 >= 36).astype(np.uint8)
    num_cc, labels, stats, _centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if num_cc <= 2:
        return alpha_u8.copy(), np.zeros_like(alpha_u8)

    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_cc)]
    max_area = max(areas) if areas else 1
    rasm = np.zeros_like(alpha_u8)
    dots = np.zeros_like(alpha_u8)
    for ci in range(1, num_cc):
        area = int(stats[ci, cv2.CC_STAT_AREA])
        cw = int(stats[ci, cv2.CC_STAT_WIDTH])
        ch = int(stats[ci, cv2.CC_STAT_HEIGHT])
        cy = float(stats[ci, cv2.CC_STAT_TOP]) + 0.5 * ch
        # Small compact floating mark detached from main rasm body -> i'jam dot / seyame
        is_dot = (
            area < 0.22 * max_area
            and max(cw, ch) <= max(10, int(0.32 * h))
            and abs(cy - baseline_y) >= 0.08 * h
        )
        if is_dot:
            dots[labels == ci] = alpha_u8[labels == ci]
        else:
            rasm[labels == ci] = alpha_u8[labels == ci]
    if int(np.count_nonzero(rasm)) == 0:
        return alpha_u8.copy(), np.zeros_like(alpha_u8)
    return rasm, dots


def _pick_joining_glyph(
    bank: AllographBank,
    key: str,
    fallback_ch: str,
    rng: random.Random,
    last_idx: dict[str, int],
) -> AllographGlyph | None:
    for cand in (key, fallback_ch, unicodedata.normalize("NFD", fallback_ch)[:1]):
        gl = bank.glyphs_by_char.get(cand)
        if gl:
            if len(gl) == 1:
                return gl[0]
            prev = last_idx.get(cand, -1)
            idxs = [i for i in range(len(gl)) if i != prev] or [0]
            weights = [max(0.05, float(gl[i].quality_score)) ** 2.0 for i in idxs]
            chosen = rng.choices(idxs, weights=weights, k=1)[0]
            last_idx[cand] = chosen
            return gl[chosen]
    return None


def _bank_ink_bgr(bank: AllographBank, rng: random.Random) -> np.ndarray:
    """Sample a harmonized float32 `(1, 1, 3)` BGR ink vector from `bank.ink_color_stats`."""
    raw = (bank.ink_color_stats or {}).get("median_bgr")
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        base = (int(round(float(raw[0]))), int(round(float(raw[1]))), int(round(float(raw[2]))))
    else:
        base = (38, 44, 52)
    b, g, r = _sample_harmonized_ink_bgr(base, rng)
    return np.array([float(b), float(g), float(r)], dtype=np.float32).reshape(1, 1, 3)


def _draw_connector_bridge(
    canvas_alpha: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    thickness: int,
    peak_alpha: float = 0.88,
) -> None:
    """Draw a smooth ink-matched sub-pixel baseline connector / *kashida* or cursive upstroke bridge."""
    h, w = canvas_alpha.shape[:2]
    n_steps = max(4, int(math.hypot(x1 - x0, y1 - y0) * 1.5))
    rad = max(1, thickness // 2)
    for s in range(n_steps + 1):
        t = s / float(n_steps)
        # Subtle downward sag (0.6 px) mimicking natural reed/quill stroke arc
        px = int(round(x0 + (x1 - x0) * t))
        py = int(round(y0 + (y1 - y0) * t + 0.6 * math.sin(math.pi * t)))
        if 0 <= px < w and 0 <= py < h:
            cv2.circle(canvas_alpha, (px, py), rad, float(peak_alpha), -1, lineType=cv2.LINE_AA)


def render_joining_living_font_line(
    bank: AllographBank,
    text: str,
    *,
    script: str | None = None,
    seed: int = 42,
    bridge_kashida: bool = True,
    prefer_paws: bool = True,
    kashida_prob: float = 0.12,
    elastic_warp: bool = False,
) -> IsolatedLine:
    """Render an Arabic/Persian/Ottoman/Syriac line with positional allographs, PAWs & *kashida* bridges."""
    rng = random.Random(seed)
    eff_script = (script or bank.script or "arabic").lower()
    body_h = max(24.0, float(bank.median_line_height_px or 44.0))
    space_adv = max(10.0, float(bank.space_advance_px or body_h * 0.42))
    last_idx: dict[str, int] = {}

    # Tokenize into visual RTL chunks: each entry is (glyph_or_None, joins_to_visual_left, is_space, label)
    words = text.strip().split()
    placed_items: list[tuple[AllographGlyph | None, bool, bool, str]] = []
    for wi, word in enumerate(words):
        if wi > 0:
            placed_items.append((None, False, True, " "))
        # Try full PAW matches first when prefer_paws=True
        if prefer_paws:
            paws = segment_paws(word, script=eff_script)
            for paw in paws:
                if len(paw) >= 2 and paw in bank.glyphs_by_char:
                    g = _pick_joining_glyph(bank, paw, paw, rng, last_idx)
                    if g is not None:
                        placed_items.append((g, False, False, paw))
                        continue
                for ch, pos, _jp, jn in classify_joining_positions(paw, script=eff_script):
                    g = _pick_joining_glyph(bank, f"{ch}@{pos}", ch, rng, last_idx)
                    if g is not None:
                        placed_items.append((g, jn, False, f"{ch}@{pos}"))
        else:
            for ch, pos, _jp, jn in classify_joining_positions(word, script=eff_script):
                g = _pick_joining_glyph(bank, f"{ch}@{pos}", ch, rng, last_idx)
                if g is not None:
                    placed_items.append((g, jn, False, f"{ch}@{pos}"))

    if not placed_items:
        blank = np.full((int(body_h * 2), 120, 3), 240, dtype=np.uint8)
        return IsolatedLine(image_bgr=blank, text=text, baseline=[(8, int(body_h * 1.4)), (112, int(body_h * 1.4))], polygon=[(4, 4), (116, 4), (116, int(body_h * 2) - 4), (4, int(body_h * 2) - 4)], script=eff_script, origin_id=bank.bank_id, source_stem=f"{bank.bank_id}_join")

    # Compute total width and canvas dimensions (RTL places logical index 0 on the RIGHT!)
    pad_x = int(round(body_h * 0.45))
    canvas_h = int(round(body_h * 2.5))
    bl_y = int(round(canvas_h * 0.68))

    advances: list[float] = []
    extra_kashida: list[float] = []
    for g, jn, is_sp, _lbl in placed_items:
        if is_sp or g is None:
            advances.append(space_adv * rng.uniform(0.90, 1.15))
            extra_kashida.append(0.0)
        else:
            adv = max(4.0, float(g.advance_px or g.alpha.shape[1]))
            k_ext = float(body_h * rng.uniform(0.18, 0.38)) if (bridge_kashida and jn and rng.random() < kashida_prob) else (2.0 if (bridge_kashida and jn) else 1.5)
            advances.append(adv)
            extra_kashida.append(k_ext)

    total_w = int(math.ceil(sum(advances) + sum(extra_kashida) + 2 * pad_x))
    total_w = max(96, total_w)
    canvas_alpha = np.zeros((canvas_h, total_w), dtype=np.float32)

    # Render RTL: start at right edge `cursor_x = total_w - pad_x` and step leftward!
    cursor_x = float(total_w - pad_x)
    drift_y = 0.0
    prev_left_anchor: tuple[float, float] | None = None
    prev_joins_next = False
    nib_thick = max(2, int(round(body_h * 0.065)))

    for (g, jn, is_sp, _lbl), adv, k_ext in zip(placed_items, advances, extra_kashida):
        if is_sp or g is None:
            cursor_x -= adv
            prev_left_anchor = None
            prev_joins_next = False
            continue
        ga = g.alpha.astype(np.float32) / 255.0
        if elastic_warp and ga.shape[0] >= 8 and ga.shape[1] >= 8:
            ga = _apply_mild_elastic_warp((ga * 255.0).astype(np.uint8), rng).astype(np.float32) / 255.0
        gh, gw = ga.shape[:2]
        drift_y = max(-3.0, min(3.0, drift_y + rng.uniform(-0.7, 0.7)))
        x1 = int(round(cursor_x))
        x0 = max(0, x1 - gw)
        y0 = int(round(bl_y + drift_y - float(g.baseline_y)))

        # Composite glyph safely inside canvas bounds
        sy0 = max(0, -y0)
        dy0 = max(0, y0)
        dy1 = min(canvas_h, y0 + gh)
        sy1 = sy0 + (dy1 - dy0)
        sx0 = max(0, -x0)
        dx0 = max(0, x0)
        dx1 = min(total_w, x0 + gw)
        sx1 = sx0 + (dx1 - dx0)
        if dy1 > dy0 and dx1 > dx0:
            canvas_alpha[dy0:dy1, dx0:dx1] = np.maximum(
                canvas_alpha[dy0:dy1, dx0:dx1], ga[sy0:sy1, sx0:sx1]
            )

        y_l_rel, y_r_rel = measure_join_anchors(g.alpha, float(g.baseline_y))
        cur_right_anchor = (float(dx1 - 1), float(y0 + y_r_rel))
        cur_left_anchor = (float(dx0), float(y0 + y_l_rel))

        # Draw ink-matched baseline connector / kashida bridge from preceding right glyph to current left glyph!
        if bridge_kashida and prev_joins_next and prev_left_anchor is not None:
            _draw_connector_bridge(
                canvas_alpha,
                prev_left_anchor[0],
                prev_left_anchor[1],
                cur_right_anchor[0],
                cur_right_anchor[1],
                thickness=nib_thick,
                peak_alpha=float(np.clip(np.percentile(ga[ga > 0.2], 80) if np.any(ga > 0.2) else 0.85, 0.55, 0.95)),
            )

        prev_left_anchor = cur_left_anchor
        prev_joins_next = jn
        cursor_x -= adv + k_ext

    # Composite onto clean warm parchment with harmonized scribal ink chromaticity
    bg_bgr = np.array([228.0, 236.0, 242.0], dtype=np.float32).reshape(1, 1, 3)
    ink_bgr = _bank_ink_bgr(bank, rng)
    a3 = np.clip(canvas_alpha, 0.0, 1.0)[:, :, None]
    out_bgr = np.clip(bg_bgr * (1.0 - a3) + ink_bgr * a3, 0.0, 255.0).astype(np.uint8)
    return IsolatedLine(
        image_bgr=out_bgr,
        text=text.strip(),
        baseline=[(pad_x, bl_y), (total_w - pad_x, bl_y)], polygon=[(pad_x, 4), (total_w - pad_x, 4), (total_w - pad_x, canvas_h - 4), (pad_x, canvas_h - 4)],
        script=eff_script,
        origin_id=bank.bank_id,
        source_stem=f"{bank.bank_id}_join_{seed}",
    )


# ---------------------------------------------------------------------------
# 3. Devanagari Shirorekhā & Conjunct Akṣara Engine
# ---------------------------------------------------------------------------

_DEVA_VIRAMA = "\u094d"
_DEVA_CONSONANTS = frozenset(chr(c) for c in range(0x0915, 0x093A)) | frozenset(chr(c) for c in range(0x0958, 0x0960))
_DEVA_DEP_MARKS = frozenset(chr(c) for c in range(0x093A, 0x0958)) | frozenset(chr(c) for c in range(0x0900, 0x0904))


def segment_devanagari_aksaras(word: str) -> list[str]:
    """Segment a Sanskrit/Hindi Devanagari word into complete orthographic grapheme clusters (*akṣaras*).

    Groups consonant + halant/virama (`्`) conjunct chains together with trailing *mātrā* vowel signs,
    *nukta*, *anusvāra* (`ं`), *visarga* (`ः`), and *candrabindu* (`ँ`).
    """
    chars = list(unicodedata.normalize("NFC", word))
    aksaras: list[str] = []
    i = 0
    n = len(chars)
    while i < n:
        cluster = [chars[i]]
        i += 1
        # Extend conjuncts (C + virama + C) and trailing dependent marks/matras
        while i < n:
            if cluster[-1] == _DEVA_VIRAMA and chars[i] in _DEVA_CONSONANTS:
                cluster.append(chars[i])
                i += 1
            elif chars[i] == _DEVA_VIRAMA or chars[i] in _DEVA_DEP_MARKS or unicodedata.category(chars[i]) in ("Mn", "Mc"):
                cluster.append(chars[i])
                i += 1
            else:
                break
        aksaras.append("".join(cluster))
    return aksaras


def render_devanagari_living_font_line(
    bank: AllographBank,
    text: str,
    *,
    seed: int = 42,
    synthesize_shirorekha: bool = True,
) -> IsolatedLine:
    """Render a Devanagari line anchoring *akṣaras* to the hanging *shirorekhā* topline + continuous word headline bar."""
    rng = random.Random(seed)
    body_h = max(26.0, float(bank.median_line_height_px or 46.0))
    space_adv = max(12.0, float(bank.space_advance_px or body_h * 0.45))
    last_idx: dict[str, int] = {}

    words = text.strip().split()
    word_glyphs: list[list[AllographGlyph]] = []
    for word in words:
        aks_list = segment_devanagari_aksaras(word)
        w_gs: list[AllographGlyph] = []
        for aks in aks_list:
            g = _pick_joining_glyph(bank, aks, aks[0], rng, last_idx)
            if g is not None:
                w_gs.append(g)
            else:
                for sub_c in aks:
                    sg = _pick_joining_glyph(bank, sub_c, sub_c, rng, last_idx)
                    if sg is not None:
                        w_gs.append(sg)
        if w_gs:
            word_glyphs.append(w_gs)

    pad_x = int(round(body_h * 0.45))
    canvas_h = int(round(body_h * 2.4))
    topline_y = int(round(canvas_h * 0.32))
    bl_y = int(round(topline_y + body_h * 0.82))

    total_w = 2 * pad_x
    for wi, w_gs in enumerate(word_glyphs):
        if wi > 0:
            total_w += int(round(space_adv))
        for g in w_gs:
            total_w += int(round(max(6.0, float(g.advance_px or g.alpha.shape[1])) + 1.0))
    total_w = max(96, total_w)

    canvas_alpha = np.zeros((canvas_h, total_w), dtype=np.float32)
    cx = float(pad_x)
    bar_thick = max(2, int(round(body_h * 0.075)))

    for wi, w_gs in enumerate(word_glyphs):
        if wi > 0:
            cx += space_adv * rng.uniform(0.92, 1.12)
        wx0 = cx
        for g in w_gs:
            ga = g.alpha.astype(np.float32) / 255.0
            gh, gw = ga.shape[:2]
            # Anchor top of akṣara ink body to hanging shirorekhā topline_y!
            ys_ink = np.nonzero(g.alpha >= 48)[0]
            top_off = float(np.percentile(ys_ink, 12)) if ys_ink.size >= 4 else 2.0
            y0 = int(round(topline_y - top_off + rng.uniform(-1.0, 1.0)))
            x0 = int(round(cx))
            dy0, dy1 = max(0, y0), min(canvas_h, y0 + gh)
            sy0 = dy0 - y0
            sy1 = sy0 + (dy1 - dy0)
            dx0, dx1 = max(0, x0), min(total_w, x0 + gw)
            sx0 = dx0 - x0
            sx1 = sx0 + (dx1 - dx0)
            if dy1 > dy0 and dx1 > dx0:
                canvas_alpha[dy0:dy1, dx0:dx1] = np.maximum(
                    canvas_alpha[dy0:dy1, dx0:dx1], ga[sy0:sy1, sx0:sx1]
                )
            cx += max(6.0, float(g.advance_px or gw)) + 1.0
        wx1 = cx - 1.0
        if synthesize_shirorekha and (wx1 - wx0) >= 8.0:
            _draw_connector_bridge(
                canvas_alpha,
                wx0,
                float(topline_y),
                wx1,
                float(topline_y),
                thickness=bar_thick,
                peak_alpha=0.88,
            )

    bg_bgr = np.array([232.0, 238.0, 242.0], dtype=np.float32).reshape(1, 1, 3)
    ink_bgr = _bank_ink_bgr(bank, rng)
    a3 = np.clip(canvas_alpha, 0.0, 1.0)[:, :, None]
    out_bgr = np.clip(bg_bgr * (1.0 - a3) + ink_bgr * a3, 0.0, 255.0).astype(np.uint8)
    return IsolatedLine(
        image_bgr=out_bgr,
        text=text.strip(),
        baseline=[(pad_x, bl_y), (total_w - pad_x, bl_y)], polygon=[(pad_x, 4), (total_w - pad_x, 4), (total_w - pad_x, canvas_h - 4), (pad_x, canvas_h - 4)],
        script="sanskrit",
        origin_id=bank.bank_id,
        source_stem=f"{bank.bank_id}_deva_{seed}",
    )


# ---------------------------------------------------------------------------
# 4. Flowing European Cursive & German Kurrent / Sütterlin Bigram Engine
# ---------------------------------------------------------------------------

CURSIVE_LIGATURES: tuple[str, ...] = (
    # German Kurrent / Latin / Early Modern trigrams & bigrams
    "sch", "ch", "ck", "st", "qu", "tz", "th", "en", "er", "ei", "in", "ll", "ss", "ff", "ae", "oe",
    # Greek & Hebrew common cursive ligatures
    "στ", "ου", "αι", "ει", "κα", "\u05d0\u05dc",
)


def tokenize_cursive_with_ligatures(
    word: str,
    available_keys: set[str] | frozenset[str] | dict[str, Any],
) -> list[str]:
    """Greedily match harvested cursive trigram/bigram ligatures before falling back to single chars."""
    out: list[str] = []
    i = 0
    n = len(word)
    while i < n:
        matched = ""
        for span in (3, 2):
            if i + span <= n:
                sub = word[i : i + span]
                if sub in available_keys and (sub.lower() in CURSIVE_LIGATURES or sub in CURSIVE_LIGATURES):
                    matched = sub
                    break
        if matched:
            out.append(matched)
            i += len(matched)
        else:
            out.append(word[i])
            i += 1
    return out


def render_cursive_european_line(
    bank: AllographBank,
    text: str,
    *,
    seed: int = 42,
    connect_upstrokes: bool = True,
) -> IsolatedLine:
    """Render a flowing European cursive / German *Kurrent* line with bigram ligatures & upstroke bridges."""
    rng = random.Random(seed)
    body_h = max(24.0, float(bank.median_line_height_px or 44.0))
    space_adv = max(10.0, float(bank.space_advance_px or body_h * 0.42))
    last_idx: dict[str, int] = {}

    words = text.strip().split()
    word_glyphs: list[list[AllographGlyph]] = []
    for word in words:
        toks = tokenize_cursive_with_ligatures(word, bank.glyphs_by_char)
        gs: list[AllographGlyph] = []
        for tok in toks:
            g = _pick_joining_glyph(bank, tok, tok[0], rng, last_idx)
            if g is not None:
                gs.append(g)
        if gs:
            word_glyphs.append(gs)

    pad_x = int(round(body_h * 0.45))
    canvas_h = int(round(body_h * 2.5))
    bl_y = int(round(canvas_h * 0.66))
    total_w = 2 * pad_x
    for wi, gs in enumerate(word_glyphs):
        if wi > 0:
            total_w += int(round(space_adv))
        for g in gs:
            total_w += int(round(max(4.0, float(g.advance_px or g.alpha.shape[1])) + 1.5))
    total_w = max(96, total_w)

    canvas_alpha = np.zeros((canvas_h, total_w), dtype=np.float32)
    cx = float(pad_x)
    nib_thin = max(1, int(round(body_h * 0.045)))

    for wi, gs in enumerate(word_glyphs):
        if wi > 0:
            cx += space_adv * rng.uniform(0.90, 1.15)
        prev_right: tuple[float, float] | None = None
        for g in gs:
            ga = g.alpha.astype(np.float32) / 255.0
            gh, gw = ga.shape[:2]
            x0 = int(round(cx))
            y0 = int(round(bl_y - float(g.baseline_y) + rng.uniform(-1.2, 1.2)))
            dy0, dy1 = max(0, y0), min(canvas_h, y0 + gh)
            sy0 = dy0 - y0
            sy1 = sy0 + (dy1 - dy0)
            dx0, dx1 = max(0, x0), min(total_w, x0 + gw)
            sx0 = dx0 - x0
            sx1 = sx0 + (dx1 - dx0)
            if dy1 > dy0 and dx1 > dx0:
                canvas_alpha[dy0:dy1, dx0:dx1] = np.maximum(
                    canvas_alpha[dy0:dy1, dx0:dx1], ga[sy0:sy1, sx0:sx1]
                )
            y_l_rel, y_r_rel = measure_join_anchors(g.alpha, float(g.baseline_y))
            cur_left = (float(dx0), float(y0 + y_l_rel))
            cur_right = (float(dx1 - 1), float(y0 + y_r_rel))
            if connect_upstrokes and prev_right is not None:
                _draw_connector_bridge(
                    canvas_alpha,
                    prev_right[0],
                    prev_right[1],
                    cur_left[0],
                    cur_left[1],
                    thickness=nib_thin,
                    peak_alpha=0.72,
                )
            prev_right = cur_right
            cx += max(4.0, float(g.advance_px or gw)) + 1.5

    bg_bgr = np.array([232.0, 238.0, 244.0], dtype=np.float32).reshape(1, 1, 3)
    ink_bgr = _bank_ink_bgr(bank, rng)
    a3 = np.clip(canvas_alpha, 0.0, 1.0)[:, :, None]
    out_bgr = np.clip(bg_bgr * (1.0 - a3) + ink_bgr * a3, 0.0, 255.0).astype(np.uint8)
    return IsolatedLine(
        image_bgr=out_bgr,
        text=text.strip(),
        baseline=[(pad_x, bl_y), (total_w - pad_x, bl_y)], polygon=[(pad_x, 4), (total_w - pad_x, 4), (total_w - pad_x, canvas_h - 4), (pad_x, canvas_h - 4)],
        script=bank.script or "latin",
        origin_id=bank.bank_id,
        source_stem=f"{bank.bank_id}_curs_{seed}",
    )
