"""Region-Aware Reading-Order, Frame-Catena Stream Separation & Marginal Callout Repair.

Solves three structural OCR flow traps on complex historical manuscripts (Byzantine frame catenae,
Talmud / Mikraot Gedolot, Glossa Ordinaria, and annotated codices) without hurting single-column pages:

  1. **Detached Marginal Scholia Numerals:** Kraken's default topological LTR/RTL sorter treats
     narrow outer-margin reference numbers (e.g. Greek `ξδ`–`ρ`, Hebrew/Latin section numbers) as a
     leftmost column and hoists them to the top of the page, splitting words mid-sentence. We detect
     tiny margin fragments adjacent to a wider sibling line at the same Y and re-anchor them directly
     to their sibling line (tagged `zone_role="marginal_numeral"`).
  2. **Supralinear Reference Callout Noise:** Tiny floating marks tucked between wide inset lines
     (e.g. `ξζ̄` / low-confidence punctuation specks) are separated into `apparatus_marks` metadata so
     they never break continuous verse text while remaining preserved for scholarly provenance.
  3. **Multi-Stream Frame-Catena & Column Grouping:** Preserves separate BLLA `regions` AND detects
     C-wrap / L-wrap / Pi-wrap frame-catena layouts even when BLLA collapses them into one `text`
     region (e.g. when a gutter note bridges the whitespace moat). Emits ordered `streams`
     (`catena_frame` vs. `inset_lemma`, or distinct columns) so commentary and main lemma never
     splice into each other.
"""

from __future__ import annotations

import statistics
from typing import Any


def _bbox_metrics(bbox: list[int] | None) -> tuple[float, float, float, float, float, float, float, float] | None:
    if not bbox or len(bbox) != 4:
        return None
    x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    w = max(1.0, x1 - x0)
    h = max(1.0, y1 - y0)
    return x0, y0, x1, y1, w, h, 0.5 * (x0 + x1), 0.5 * (y0 + y1)


def _is_punct_only(text: str) -> bool:
    return not any(ch.isalnum() for ch in (text or ""))


def _find_vertical_valley_splits(
    items: list[dict[str, Any]],
    content_x0: float,
    content_x1: float,
    content_w: float,
    *,
    max_splits: int = 3,
) -> list[float]:
    """Find 1..`max_splits` clean vertical whitespace valleys dividing 2..4 sub-columns.

    Handles 2-column spreads, C/L-wrap frame catenae, tight-gutter 3-column codices (e.g. Syriac
    Vat. sir. 111), unruled 3-column materia medica lists (T-S Ar.39.450 / Or.1080 J272), and
    prose-above-multi-column hybrids (St. Gallen CSG 751), while tolerating tiny inter-column
    gutter marks.
    """
    if len(items) < 6 or content_w < 180:
        return []
    lo = content_x0 + 0.16 * content_w
    hi = content_x0 + 0.84 * content_w
    n_bins = 72
    candidates: list[tuple[float, float]] = []  # (score, x_mid)

    for bi in range(n_bins + 1):
        xc = lo + (hi - lo) * (bi / float(n_bins))
        left_items: list[dict[str, Any]] = []
        right_items: list[dict[str, Any]] = []
        potential_crossers: list[dict[str, Any]] = []
        for it in items:
            x0, _, x1, _, w, _, cx, _ = it["_m"]
            if x1 <= xc + 10.0:
                left_items.append(it)
            elif x0 >= xc - 10.0:
                right_items.append(it)
            else:
                potential_crossers.append(it)

        left_n = len(left_items)
        right_n = len(right_items)
        if left_n < 3 or right_n < 3:
            continue

        ly0 = min(it["_m"][1] for it in left_items)
        ly1 = max(it["_m"][3] for it in left_items)
        ry0 = min(it["_m"][1] for it in right_items)
        ry1 = max(it["_m"][3] for it in right_items)
        ov_y0 = max(ly0, ry0)
        ov_y1 = min(ly1, ry1)
        ov = ov_y1 - ov_y0
        min_span = max(1.0, min(ly1 - ly0, ry1 - ry0))
        if ov / min_span < 0.45:
            continue

        # Only count crossers inside the vertical overlap band [ov_y0, ov_y1]
        wide_crossers = 0
        gutter_crossers = 0
        for it in potential_crossers:
            cy = it["_m"][7]
            if not (ov_y0 <= cy <= ov_y1):
                continue
            if it["_m"][4] <= max(120.0, 0.14 * content_w):
                gutter_crossers += 1
            else:
                wide_crossers += 1

        max_wide_crossers = 1 if (left_n >= 5 and right_n >= 5) else 0
        if wide_crossers > max_wide_crossers or gutter_crossers > 3:
            continue

        # Measure horizontal gap between the immediately flanking items on left and right of xc
        l_near = [it["_m"][2] for it in left_items if ov_y0 <= it["_m"][7] <= ov_y1 and (xc - it["_m"][2]) <= 0.40 * content_w]
        r_near = [it["_m"][0] for it in right_items if ov_y0 <= it["_m"][7] <= ov_y1 and (it["_m"][0] - xc) <= 0.40 * content_w]
        if len(l_near) < 3 or len(r_near) < 3:
            l_near = [it["_m"][2] for it in left_items if ov_y0 <= it["_m"][7] <= ov_y1] or [it["_m"][2] for it in left_items]
            r_near = [it["_m"][0] for it in right_items if ov_y0 <= it["_m"][7] <= ov_y1] or [it["_m"][0] for it in right_items]
        l_xs = sorted(l_near)
        r_xs = sorted(r_near)
        left_edge = l_xs[min(len(l_xs) - 1, int(round(0.85 * (len(l_xs) - 1))))]
        right_edge = r_xs[max(0, int(round(0.15 * (len(r_xs) - 1))))]
        gap = right_edge - left_edge
        if gap < max(22.0, 0.022 * content_w):
            continue

        penalty = 1.0 / (1.0 + 0.35 * wide_crossers + 0.12 * gutter_crossers)
        score = gap * (min(left_n, right_n) ** 0.5) * penalty
        candidates.append((score, 0.5 * (left_edge + right_edge)))

    if not candidates:
        return []

    # Non-maximum suppression: pick distinct valleys separated by >= 16% of content width
    candidates.sort(key=lambda t: t[0], reverse=True)
    chosen: list[float] = []
    min_sep = max(90.0, 0.16 * content_w)
    for sc, xm in candidates:
        if all(abs(xm - ex) >= min_sep for ex in chosen):
            chosen.append(xm)
            if len(chosen) >= max_splits:
                break
    chosen.sort()

    # Validate that every column segment induced by `chosen` actually holds >= 3 non-crossing lines
    while len(chosen) > 1:
        edges = [-1e9] + chosen + [1e9]
        col_counts = [0] * (len(chosen) + 1)
        for it in items:
            cx = it["_m"][6]
            for ci in range(len(col_counts)):
                if edges[ci] <= cx < edges[ci + 1]:
                    col_counts[ci] += 1
                    break
        if min(col_counts) >= 3:
            break
        # Drop the weakest valley (last before sort) by re-evaluating without weakest
        best_map = {xm: sc for sc, xm in candidates}
        weakest = min(chosen, key=lambda xm: best_map.get(xm, 0.0))
        chosen.remove(weakest)

    return chosen


def _find_vertical_valley_split(
    items: list[dict[str, Any]],
    content_x0: float,
    content_x1: float,
    content_w: float,
) -> float | None:
    """Backwards-compatible single-valley wrapper returning the strongest vertical split, if any."""
    splits = _find_vertical_valley_splits(items, content_x0, content_x1, content_w, max_splits=1)
    return splits[0] if splits else None


def _line_vertical_pitch(group: list[dict[str, Any]]) -> float:
    if len(group) < 2:
        return 0.0
    ys = sorted(it["_m"][7] for it in group)
    diffs = [ys[i + 1] - ys[i] for i in range(len(ys) - 1) if ys[i + 1] - ys[i] > 6.0]
    return float(statistics.median(diffs)) if diffs else 0.0


def _median_height(group: list[dict[str, Any]]) -> float:
    if not group:
        return 0.0
    return float(statistics.median(it["_m"][5] for it in group))


def split_gutter_bridged_lines(
    lines: list[dict[str, Any]],
    *,
    page_w: float,
    min_gap_frac: float = 0.042,
    min_gap_px: float = 45.0,
    min_gap_ratio: float = 4.5,
) -> tuple[list[dict[str, Any]], int]:
    """Split lines where a baseline segmenter bridged across a wide margin/column gutter.

    Requires word-level bboxes (`words`) and an abnormal horizontal inter-word gap
    (`>= max(min_gap_px, min_gap_frac * page_w, min_gap_ratio * med_word_gap)`) that aligns
    with an open vertical gutter (few other lines cross through the same X-gap band).
    Returns `(new_lines, splits_count)`.
    """
    if len(lines) < 3 or page_w <= 0:
        return list(lines), 0

    # Collect positive normal word gaps across the page to establish baseline spacing
    word_gaps: list[float] = []
    line_x_spans: list[tuple[float, float]] = []
    for ln in lines:
        bm = _bbox_metrics(ln.get("bbox"))
        if bm is not None:
            line_x_spans.append((bm[0], bm[2]))
        words = ln.get("words") or []
        wb = []
        for wd in words:
            wm = _bbox_metrics(wd.get("bbox"))
            if wm is not None and str(wd.get("text") or "").strip():
                wb.append((wm[0], wm[2]))
        wb.sort(key=lambda t: t[0])
        for i in range(len(wb) - 1):
            g = wb[i + 1][0] - wb[i][1]
            if 1.0 <= g <= 0.06 * page_w:
                word_gaps.append(g)

    med_gap = float(statistics.median(word_gaps)) if word_gaps else 12.0
    gap_thresh = max(float(min_gap_px), float(min_gap_frac) * float(page_w), float(min_gap_ratio) * med_gap)

    out: list[dict[str, Any]] = []
    splits_count = 0
    for ln in lines:
        words = ln.get("words") or []
        valid_words: list[tuple[dict[str, Any], tuple[float, float, float, float, float, float, float, float]]] = []
        for wd in words:
            wm = _bbox_metrics(wd.get("bbox"))
            if wm is not None and str(wd.get("text") or "").strip():
                valid_words.append((wd, wm))
        if len(valid_words) < 3:
            out.append(ln)
            continue

        valid_words.sort(key=lambda item: item[1][0])
        # Find the widest inter-word gap that sits inside an open vertical gutter
        split_idx = -1
        best_gap = 0.0
        for i in range(len(valid_words) - 1):
            gx0 = valid_words[i][1][2]
            gx1 = valid_words[i + 1][1][0]
            g = gx1 - gx0
            if g < gap_thresh:
                continue
            # Check vertical gutter support: at least 55% of lines on the page should NOT bridge [gx0, gx1]
            g_mid = 0.5 * (gx0 + gx1)
            bridgers = sum(1 for lx0, lx1 in line_x_spans if lx0 < (g_mid - 15.0) and lx1 > (g_mid + 15.0))
            if bridgers > max(2, int(0.45 * len(line_x_spans))):
                continue
            if g > best_gap:
                best_gap = g
                split_idx = i

        if split_idx == -1:
            out.append(ln)
            continue

        left_pair = valid_words[: split_idx + 1]
        right_pair = valid_words[split_idx + 1 :]
        left_txt = " ".join(str(w[0].get("text") or "").strip() for w in left_pair).strip()
        right_txt = " ".join(str(w[0].get("text") or "").strip() for w in right_pair).strip()
        if len(left_txt) < 2 or len(right_txt) < 2:
            out.append(ln)
            continue

        for sub_pair, sub_txt in ((left_pair, left_txt), (right_pair, right_txt)):
            sub_words = [dict(w[0]) for w in sub_pair]
            sx0 = int(min(w[1][0] for w in sub_pair))
            sy0 = int(min(w[1][1] for w in sub_pair))
            sx1 = int(max(w[1][2] for w in sub_pair))
            sy1 = int(max(w[1][3] for w in sub_pair))
            confs = [float(w[0].get("conf", w[0].get("confidence", ln.get("conf", 0.9))) or 0.0) for w in sub_pair]
            sub_ln = dict(ln)
            sub_ln["text"] = sub_txt
            sub_ln["bbox"] = [sx0, sy0, sx1, sy1]
            sub_ln["words"] = sub_words
            sub_ln["conf"] = round(sum(confs) / max(1, len(confs)), 4)
            out.append(sub_ln)
        splits_count += 1

    return out, splits_count


def repair_page_reading_order(
    lines: list[dict[str, Any]],
    *,
    regions: list[dict[str, Any]] | None = None,
    page_size: tuple[int, int] | None = None,
    rtl: bool = False,
) -> dict[str, Any]:
    """Repair reading order, re-anchor marginal numerals, and group multi-stream / catena zones.

    Accepts a list of line dicts (each with at least `text`, `bbox`, and optional `conf`, `region_id`,
    `words`, `chars`) and returns:
      {
        "lines": [...reordered line dicts with `region_id` & `zone_role` populated...],
        "streams": [{"stream_id": ..., "zone_role": ..., "region_id": ..., "line_indices": [...], "text": ...}],
        "apparatus_marks": [...tiny supralinear/stray callout marks kept out of main text...],
        "layout_mode": "single_column" | "frame_catena" | "two_column" | "multi_region",
        "reordered": bool,
        "marginal_reattached": int,
        "supralinear_filtered": int,
      }
    """
    if not lines:
        return {
            "lines": [],
            "streams": [],
            "apparatus_marks": [],
            "layout_mode": "single_column",
            "reordered": False,
            "marginal_reattached": 0,
            "supralinear_filtered": 0,
            "spine_stubs_filtered": 0,
            "marginalia_separated": 0,
            "gutter_bridges_split": 0,
        }

    # Pre-pass: split lines where a baseline segmenter bridged across a wide margin/column gutter
    est_pw = float(page_size[0]) if (page_size and page_size[0] > 0) else max(
        (float(ln["bbox"][2]) for ln in lines if ln.get("bbox") and len(ln["bbox"]) == 4),
        default=0.0,
    )
    split_lines, gutter_bridges_split = split_gutter_bridged_lines(lines, page_w=est_pw)

    # Build working copies annotated with bbox metrics and original order
    work: list[dict[str, Any]] = []
    no_bbox: list[dict[str, Any]] = []
    for orig_idx, ln in enumerate(split_lines):
        d = dict(ln)
        d["_orig_idx"] = orig_idx
        m = _bbox_metrics(d.get("bbox"))
        if m is None:
            no_bbox.append(d)
        else:
            d["_m"] = m
            work.append(d)

    if len(work) < 2:
        cleaned = [{k: v for k, v in d.items() if not k.startswith("_")} for d in (work + no_bbox)]
        return {
            "lines": cleaned,
            "streams": [
                {
                    "stream_id": "stream_0",
                    "zone_role": "main",
                    "region_id": cleaned[0].get("region_id", "") if cleaned else "",
                    "line_indices": list(range(len(cleaned))),
                    "text": "\n".join(str(x.get("text") or "") for x in cleaned if (x.get("text") or "").strip()),
                }
            ]
            if cleaned
            else [],
            "apparatus_marks": [],
            "layout_mode": "single_column",
            "reordered": False,
            "marginal_reattached": 0,
            "supralinear_filtered": 0,
            "spine_stubs_filtered": 0,
            "marginalia_separated": 0,
            "gutter_bridges_split": gutter_bridges_split,
        }

    # Infer page & content extents
    all_x0 = min(d["_m"][0] for d in work)
    all_y0 = min(d["_m"][1] for d in work)
    all_x1 = max(d["_m"][2] for d in work)
    all_y1 = max(d["_m"][3] for d in work)
    page_w = float(page_size[0]) if (page_size and page_size[0] > 0) else max(all_x1, 1.0)
    page_h = float(page_size[1]) if (page_size and page_size[1] > 0) else max(all_y1, 1.0)

    wide_lines = [d for d in work if d["_m"][4] >= max(75.0, 0.08 * page_w)]
    if not wide_lines:
        wide_lines = list(work)
    med_w = float(statistics.median(d["_m"][4] for d in wide_lines))
    med_h = float(statistics.median(d["_m"][5] for d in wide_lines))
    content_x0 = min(d["_m"][0] for d in wide_lines)
    content_x1 = max(d["_m"][2] for d in wide_lines)
    content_w = max(1.0, content_x1 - content_x0)

    # -----------------------------------------------------------------------
    # Step 1: Separate facing-page spine-edge stubs, supralinear specks & marginal numerals
    # -----------------------------------------------------------------------
    apparatus_marks: list[dict[str, Any]] = []
    marginal_candidates: list[dict[str, Any]] = []
    body_lines: list[dict[str, Any]] = []
    spine_stubs_filtered = 0

    # Pre-scan for cut-off facing-page word stubs sitting flush against the left or right image boundary
    # (common in tightly-cropped bound codices like 118-G-12 p.286 where the adjacent verso bleeds into
    # the outer 5-7% spine strip). Require real body text separated inward from the edge.
    def _is_edge_stub_cand(d: dict[str, Any], side: str) -> bool:
        x0, y0, x1, y1, w, h, cx, cy = d["_m"]
        txt = str(d.get("text") or "").strip()
        if not txt or len(txt) > 8 or len(txt.split()) > 1:
            return False
        if w > max(70.0, 0.075 * page_w):
            return False
        # Avoid filtering top/bottom folio numbers unless literally clipped at the pixel boundary
        in_mid_y = (0.08 * page_h <= cy <= 0.94 * page_h)
        if side == "left":
            return (x0 <= max(6.0, 0.018 * page_w)) and (x1 <= 0.078 * page_w) and (in_mid_y or x0 <= 3.0)
        return (x1 >= page_w - max(6.0, 0.018 * page_w)) and (x0 >= 0.922 * page_w) and (in_mid_y or x1 >= page_w - 3.0)

    left_edge_cands = [d for d in work if _is_edge_stub_cand(d, "left")]
    right_edge_cands = [d for d in work if _is_edge_stub_cand(d, "right")]
    left_body_clear = sum(1 for d in wide_lines if d["_m"][0] >= 0.065 * page_w) >= max(4, len(wide_lines) // 2)
    right_body_clear = sum(1 for d in wide_lines if d["_m"][2] <= 0.935 * page_w) >= max(4, len(wide_lines) // 2)

    spine_stub_ids: set[int] = set()
    if left_body_clear and len(left_edge_cands) >= 2:
        spine_stub_ids.update(d["_orig_idx"] for d in left_edge_cands)
    if right_body_clear and len(right_edge_cands) >= 2:
        spine_stub_ids.update(d["_orig_idx"] for d in right_edge_cands)

    max_frag_w = min(max(78.0, 0.075 * page_w), max(85.0, 0.28 * med_w))
    for d in work:
        x0, y0, x1, y1, w, h, cx, cy = d["_m"]
        txt = str(d.get("text") or "").strip()
        conf = float(d.get("conf", d.get("confidence", 1.0)) or 0.0)

        # 1.0 Facing-page spine-edge stub (preserved in apparatus_marks, excluded from body prose)
        if d["_orig_idx"] in spine_stub_ids:
            d["zone_role"] = "spine_edge_stub"
            apparatus_marks.append(d)
            spine_stubs_filtered += 1
            continue

        # 1a. Tiny supralinear callout speck (e.g. 12px `⁛⁛` tucked inside/above a wide line)
        is_tiny_speck = (
            w <= max(36.0, 0.035 * page_w)
            and len(txt) <= 3
            and (conf < 0.55 or _is_punct_only(txt))
        )
        if is_tiny_speck:
            # Verify it sits near/overlapping a wider body line horizontally
            near_body = any(
                other is not d
                and other["_m"][4] >= max(90.0, 2.5 * w)
                and (other["_m"][0] - 25.0 <= cx <= other["_m"][2] + 25.0)
                and abs(other["_m"][7] - cy) <= max(45.0, 1.15 * med_h)
                for other in wide_lines
            )
            if near_body:
                d["zone_role"] = "supralinear_callout"
                apparatus_marks.append(d)
                continue

        # 1b. Detached outer-margin numeral / section callout (e.g. Greek ξδ..ρ left of main lines)
        if w <= max_frag_w and len(txt) <= 6:
            marginal_candidates.append(d)
            continue

        body_lines.append(d)

    # Try to attach each marginal candidate to a horizontally adjacent wider body line at the same Y
    attached_by_parent: dict[int, list[dict[str, Any]]] = {}
    marginal_reattached = 0
    for frag in marginal_candidates:
        fx0, fy0, fx1, fy1, fw, fh, fcx, fcy = frag["_m"]
        best_parent: dict[str, Any] | None = None
        best_dist = 1e9
        for cand in body_lines:
            cx0, cy0, cx1, cy1, cw, ch, ccx, ccy = cand["_m"]
            if cw < max(110.0, 2.2 * fw):
                continue
            y_diff = abs(fcy - ccy)
            if y_diff > max(32.0, 0.85 * max(fh, ch)):
                continue
            # Immediately to the left (LTR) or right (RTL) of the sibling line, or in the outer margin
            if not rtl:
                gap_l = cx0 - fx1
                is_outer_side = -18.0 <= gap_l <= max(160.0, 0.14 * page_w)
            else:
                gap_r = fx0 - cx1
                is_outer_side = -18.0 <= gap_r <= max(160.0, 0.14 * page_w)
            if not is_outer_side:
                continue
            dist = y_diff * 2.0 + abs(cx0 - fx1 if not rtl else fx0 - cx1) * 0.25
            if dist < best_dist:
                best_dist = dist
                best_parent = cand
        if best_parent is not None:
            frag["zone_role"] = "marginal_numeral"
            if best_parent.get("region_id"):
                frag["region_id"] = best_parent["region_id"]
            attached_by_parent.setdefault(best_parent["_orig_idx"], []).append(frag)
            marginal_reattached += 1
        else:
            # Not a marginal numeral (e.g. genuine short last line of a paragraph) -> keep in body
            body_lines.append(frag)

    # -----------------------------------------------------------------------
    # Step 2: Frame-Catena / Multi-Stream Detection & Ordering
    # -----------------------------------------------------------------------
    # First inspect whether body_lines exhibit a split band (narrow column beside inset block)
    # framed by top and/or bottom full-width lines.
    full_thresh = max(0.52 * content_w, 0.45 * page_w)
    full_body = [d for d in body_lines if d["_m"][4] >= full_thresh]
    narrow_body = [d for d in body_lines if d["_m"][4] < full_thresh]

    layout_mode = "single_column"
    stream_groups: list[tuple[str, str, list[dict[str, Any]]]] = []  # (zone_role, region_id, lines)

    # Check for 1..3 clean vertical valleys dividing 2..4 sub-columns in narrow_body
    valleys = _find_vertical_valley_splits(narrow_body, content_x0, content_x1, content_w, max_splits=3)
    if len(valleys) >= 2:
        # Multi-column (3 or 4 columns) or prose-above-columns hybrid (e.g. Vat. sir. 111, T-S Ar.39.450, CSG 751)
        edges = [-1e9] + valleys + [1e9]
        n_cols = len(valleys) + 1
        cols: list[list[dict[str, Any]]] = [[] for _ in range(n_cols)]
        straddlers: list[dict[str, Any]] = []
        for d in narrow_body:
            x0, _, x1, _, w, _, cx, _ = d["_m"]
            # Check if line genuinely straddles a valley with wide span -> treat as full-band prose
            crossed = sum(1 for vx in valleys if x0 < vx - 10.0 and x1 > vx + 10.0)
            if crossed > 0 and w >= 0.35 * content_w:
                straddlers.append(d)
                continue
            placed_col = False
            for ci in range(n_cols):
                if edges[ci] <= cx < edges[ci + 1]:
                    cols[ci].append(d)
                    placed_col = True
                    break
            if not placed_col:
                cols[-1].append(d)
        for cl in cols:
            cl.sort(key=lambda x: x["_m"][7])

        full_all = full_body + straddlers
        non_empty_cols = [cl for cl in cols if cl]
        if len(non_empty_cols) >= 3:
            col_top_y = min(cl[0]["_m"][1] for cl in non_empty_cols)
            col_bot_y = max(cl[-1]["_m"][3] for cl in non_empty_cols)
            top_prose = sorted([d for d in full_all if d["_m"][7] <= col_top_y + 0.5 * med_h], key=lambda x: x["_m"][7])
            bot_prose = sorted([d for d in full_all if d not in top_prose and d["_m"][7] >= col_bot_y - 0.5 * med_h], key=lambda x: x["_m"][7])
            # Reassign any narrow lines strictly above top_prose end or below bot_prose start
            if top_prose:
                t_end = top_prose[-1]["_m"][3] + 0.2 * med_h
                for ci in range(len(cols)):
                    moved = [d for d in cols[ci] if d["_m"][7] <= t_end]
                    cols[ci] = [d for d in cols[ci] if d["_m"][7] > t_end]
                    top_prose.extend(moved)
                top_prose.sort(key=lambda x: x["_m"][7])
            if bot_prose:
                b_start = bot_prose[0]["_m"][1] - 0.2 * med_h
                for ci in range(len(cols)):
                    moved = [d for d in cols[ci] if d["_m"][7] >= b_start]
                    cols[ci] = [d for d in cols[ci] if d["_m"][7] < b_start]
                    bot_prose.extend(moved)
                bot_prose.sort(key=lambda x: x["_m"][7])
            # Any stray full-width line inside the column band joins top or bot by proximity
            for mf in [d for d in full_all if d not in top_prose and d not in bot_prose]:
                if bot_prose and abs(mf["_m"][7] - bot_prose[0]["_m"][7]) < abs(mf["_m"][7] - (top_prose[-1]["_m"][7] if top_prose else 0.0)):
                    bot_prose.append(mf)
                else:
                    top_prose.append(mf)
            top_prose.sort(key=lambda x: x["_m"][7])
            bot_prose.sort(key=lambda x: x["_m"][7])

            ordered_cols = list(reversed(cols)) if rtl else list(cols)
            has_prose = bool(top_prose or bot_prose)
            layout_mode = "prose_and_columns" if has_prose else "multi_column"
            if top_prose:
                stream_groups.append(("prose_top", "prose_top", top_prose))
            for ci, cl in enumerate(ordered_cols, start=1):
                if cl:
                    stream_groups.append((f"column_{ci}", f"col_{ci}", cl))
            if bot_prose:
                stream_groups.append(("prose_bottom", "prose_bottom", bot_prose))
    elif len(valleys) == 1:
        valley_x = valleys[0]
        left_col: list[dict[str, Any]] = []
        right_col: list[dict[str, Any]] = []
        straddlers = []
        for d in narrow_body:
            if d["_m"][2] <= valley_x + 10.0:
                left_col.append(d)
            elif d["_m"][0] >= valley_x - 10.0:
                right_col.append(d)
            elif d["_m"][4] >= 0.35 * content_w:
                straddlers.append(d)
            elif d["_m"][6] <= valley_x:
                left_col.append(d)
            else:
                right_col.append(d)
        left_col.sort(key=lambda x: x["_m"][7])
        right_col.sort(key=lambda x: x["_m"][7])
        full_body = full_body + straddlers
        # Classify top / bottom full-width lines relative to the split band's Y extent
        split_y0 = min(left_col[0]["_m"][1], right_col[0]["_m"][1])
        split_y1 = max(left_col[-1]["_m"][3], right_col[-1]["_m"][3])

        # Short final lines of the bottom full-width paragraph (e.g. `τῶν τραπέζων:~`) may fall below
        # split_y1 inside left_col or right_col — keep them with the bottom band rather than the side col!
        # Detect if there are full-width lines below the main split band:
        bot_full_raw = sorted([d for d in full_body if d["_m"][7] > min(left_col[-1]["_m"][3], right_col[-1]["_m"][3]) - 0.3 * med_h], key=lambda x: x["_m"][7])
        top_full_raw = sorted([d for d in full_body if d not in bot_full_raw and d["_m"][7] < max(left_col[0]["_m"][1], right_col[0]["_m"][1]) + 0.5 * med_h], key=lambda x: x["_m"][7])

        # Re-assign any short narrow lines that sit BELOW the start of bot_full_raw (paragraph tail lines!)
        # or ABOVE the end of top_full_raw back to top_full / bot_full so they stay with the frame!
        bot_full = list(bot_full_raw)
        top_full = list(top_full_raw)
        if bot_full_raw:
            bot_start_y = bot_full_raw[0]["_m"][1] - 0.25 * med_h
            tail_left = [d for d in left_col if d["_m"][7] >= bot_start_y]
            tail_right = [d for d in right_col if d["_m"][7] >= bot_start_y]
            left_col = [d for d in left_col if d["_m"][7] < bot_start_y]
            right_col = [d for d in right_col if d["_m"][7] < bot_start_y]
            bot_full = sorted(bot_full + tail_left + tail_right, key=lambda x: x["_m"][7])
        if top_full_raw:
            top_end_y = top_full_raw[-1]["_m"][3] + 0.25 * med_h
            head_left = [d for d in left_col if d["_m"][7] <= top_end_y]
            head_right = [d for d in right_col if d["_m"][7] <= top_end_y]
            left_col = [d for d in left_col if d["_m"][7] > top_end_y]
            right_col = [d for d in right_col if d["_m"][7] > top_end_y]
            top_full = sorted(top_full + head_left + head_right, key=lambda x: x["_m"][7])

        # Any remaining full-width lines sitting right inside the middle band (between top and bottom of left/right)
        mid_full = [d for d in full_body if d not in top_full and d not in bot_full]
        # Guard against single-column letters/documents with a top salutation + bottom signature:
        # if >= 3 full-width prose lines span directly through the middle of the putative split band,
        # left_col and right_col are NOT side-by-side columns (reject false frame_catena / two_column!).
        valid_split = len(mid_full) < 3
        if valid_split:
            for mf in mid_full:
                if bot_full and abs(mf["_m"][7] - bot_full[0]["_m"][7]) < abs(mf["_m"][7] - (top_full[-1]["_m"][7] if top_full else 0.0)):
                    bot_full.append(mf)
                else:
                    top_full.append(mf)
            top_full.sort(key=lambda x: x["_m"][7])
            bot_full.sort(key=lambda x: x["_m"][7])

        has_wrapping_bands = valid_split and ((len(top_full) >= 1) or (len(bot_full) >= 1))
        if has_wrapping_bands and len(left_col) >= 3 and len(right_col) >= 3:
            # Frame-Catena layout! Decide which side column belongs to the outer commentary frame
            # vs. the inset main lemma using:
            #   (a) line-pitch / height contrast (inset lemma is usually larger/wider-spaced),
            #   (b) alignment with the top/bottom frame outer margin, and
            #   (c) vertical reach closer to top & bottom full bands (the wrapping column bridges them!).
            l_pitch = _line_vertical_pitch(left_col) or _median_height(left_col)
            r_pitch = _line_vertical_pitch(right_col) or _median_height(right_col)
            l_span_y = left_col[-1]["_m"][3] - left_col[0]["_m"][1]
            r_span_y = right_col[-1]["_m"][3] - right_col[0]["_m"][1]
            frame_pitch = _line_vertical_pitch(top_full + bot_full) or _median_height(top_full + bot_full)

            l_score = 0.0
            r_score = 0.0
            if frame_pitch > 0:
                if abs(l_pitch - frame_pitch) < abs(r_pitch - frame_pitch):
                    l_score += 2.0
                elif abs(r_pitch - frame_pitch) < abs(l_pitch - frame_pitch):
                    r_score += 2.0
            if l_pitch < r_pitch * 0.90:
                l_score += 2.0
            elif r_pitch < l_pitch * 0.90:
                r_score += 2.0
            if l_span_y > r_span_y * 1.12:
                l_score += 1.5
            elif r_span_y > l_span_y * 1.12:
                r_score += 1.5
            # Tie-breaker: LTR manuscripts normally wrap on the left; RTL on the right
            if not rtl:
                l_score += 0.5
            else:
                r_score += 0.5

            if l_score >= r_score:
                wrap_col, inset_col = left_col, right_col
            else:
                wrap_col, inset_col = right_col, left_col

            frame_lines = top_full + wrap_col + bot_full
            layout_mode = "frame_catena"
            stream_groups = [
                ("catena_frame", "catena_frame", frame_lines),
                ("inset_lemma", "inset_lemma", inset_col),
            ]
        elif valid_split and len(left_col) >= 3 and len(right_col) >= 3:
            # Clean symmetric two-column spread (no top/bottom full-width wrap)
            layout_mode = "two_column"
            if rtl:
                stream_groups = [
                    ("column_1", "col_right", right_col),
                    ("column_2", "col_left", left_col),
                ]
            else:
                stream_groups = [
                    ("column_1", "col_left", left_col),
                    ("column_2", "col_right", right_col),
                ]

    # Fallback: Check for dominant single-column body flanked by outer-margin rubrics/glosses
    # (e.g. 18th-c. chronicles/letters like 118-G-12 p.127 where BLLA places narrow left-margin
    # rubric headings into the same `text` region, interleaving them mid-sentence).
    marginalia_separated = 0
    if not stream_groups:
        dom_thresh = max(0.42 * page_w, 0.48 * content_w)
        dom_body = [d for d in body_lines if d["_m"][4] >= dom_thresh]
        if len(dom_body) >= 5:
            dom_x0s = sorted(d["_m"][0] for d in dom_body)
            dom_x1s = sorted(d["_m"][2] for d in dom_body)
            main_x0 = dom_x0s[max(0, int(round(0.15 * (len(dom_x0s) - 1))))]
            main_x1 = dom_x1s[min(len(dom_x1s) - 1, int(round(0.85 * (len(dom_x1s) - 1))))]
            main_w = max(1.0, main_x1 - main_x0)
            main_y0 = min(d["_m"][1] for d in dom_body)
            main_y1 = max(d["_m"][3] for d in dom_body)
            gap_tol = max(8.0, 0.008 * page_w)
            max_margin_w = min(0.45 * page_w, 0.90 * main_w)

            margin_left: list[dict[str, Any]] = []
            margin_right: list[dict[str, Any]] = []
            main_core: list[dict[str, Any]] = []
            for d in body_lines:
                x0, y0, x1, y1, w, h, cx, cy = d["_m"]
                in_body_y = (main_y0 - 0.35 * med_h) <= cy <= (main_y1 + 3.0 * med_h)
                if w <= max_margin_w and in_body_y and x1 <= (main_x0 - gap_tol):
                    margin_left.append(d)
                elif w <= max_margin_w and in_body_y and x0 >= (main_x1 + gap_tol):
                    margin_right.append(d)
                else:
                    main_core.append(d)

            if (margin_left or margin_right) and len(main_core) >= 5:
                main_core.sort(key=lambda x: x["_m"][7])
                margin_left.sort(key=lambda x: x["_m"][7])
                margin_right.sort(key=lambda x: x["_m"][7])
                layout_mode = "main_with_marginalia"
                marginalia_separated = len(margin_left) + len(margin_right)
                stream_groups.append(("main", "main", main_core))
                if margin_left:
                    stream_groups.append(("marginalia_left", "marginalia_left", margin_left))
                if margin_right:
                    stream_groups.append(("marginalia_right", "marginalia_right", margin_right))

    # Fallback: If not frame_catena / two_column / main_with_marginalia, honor distinct BLLA region_ids
    if not stream_groups:
        by_reg: dict[str, list[dict[str, Any]]] = {}
        reg_order: list[str] = []
        for d in body_lines:
            rid = str(d.get("region_id") or "").strip() or "main"
            if rid not in by_reg:
                by_reg[rid] = []
                reg_order.append(rid)
            by_reg[rid].append(d)
        substantial_regs = [rid for rid in reg_order if len(by_reg[rid]) >= 2]
        if len(substantial_regs) >= 2:
            layout_mode = "multi_region"
            for rid in reg_order:
                grp = sorted(by_reg[rid], key=lambda x: x["_m"][7])
                stream_groups.append(("region", rid, grp))
        else:
            # Standard single-column page: keep original order of body lines (preserving Kraken's order!)
            layout_mode = "single_column"
            rid = reg_order[0] if reg_order else "main"
            stream_groups = [("main", rid, body_lines)]

    # -----------------------------------------------------------------------
    # Step 3: Expand attached marginal numerals directly before their sibling lines
    # -----------------------------------------------------------------------
    final_lines: list[dict[str, Any]] = []
    streams_out: list[dict[str, Any]] = []

    for s_idx, (zone_role, reg_id, grp) in enumerate(stream_groups):
        s_indices: list[int] = []
        s_texts: list[str] = []
        for ln in grp:
            # Insert any marginal numerals anchored to this sibling line immediately before it
            attached = attached_by_parent.pop(ln["_orig_idx"], [])
            attached.sort(key=lambda x: x["_m"][7])
            for mfrag in attached:
                mfrag["region_id"] = mfrag.get("region_id") or reg_id
                mfrag["zone_role"] = "marginal_numeral"
                s_indices.append(len(final_lines))
                final_lines.append(mfrag)
                t_m = str(mfrag.get("text") or "").strip()
                if t_m:
                    s_texts.append(t_m)
            ln["region_id"] = ln.get("region_id") or reg_id
            ln["zone_role"] = zone_role
            s_indices.append(len(final_lines))
            final_lines.append(ln)
            t_ln = str(ln.get("text") or "").strip()
            if t_ln:
                s_texts.append(t_ln)

        streams_out.append(
            {
                "stream_id": f"stream_{s_idx}",
                "zone_role": zone_role,
                "region_id": reg_id,
                "line_indices": s_indices,
                "line_count": len(s_indices),
                "text": "\n".join(s_texts),
            }
        )

    # Append any no-bbox lines safely at the end
    for d in no_bbox:
        final_lines.append(d)

    orig_order = [d["_orig_idx"] for d in final_lines]
    reordered = (orig_order != list(range(len(work)))) or bool(apparatus_marks) or (layout_mode != "single_column")

    cleaned_lines = [{k: v for k, v in d.items() if not k.startswith("_")} for d in final_lines]
    cleaned_apparatus = [{k: v for k, v in d.items() if not k.startswith("_")} for d in apparatus_marks]

    return {
        "lines": cleaned_lines,
        "streams": streams_out,
        "apparatus_marks": cleaned_apparatus,
        "layout_mode": layout_mode,
        "reordered": reordered,
        "marginal_reattached": marginal_reattached,
        "supralinear_filtered": sum(1 for x in cleaned_apparatus if x.get("zone_role") == "supralinear_callout"),
        "spine_stubs_filtered": spine_stubs_filtered,
        "marginalia_separated": marginalia_separated,
        "gutter_bridges_split": gutter_bridges_split,
    }


def build_ruled_table_from_lines(
    lines: list[dict[str, Any]],
    rule_xs_norm: list[float],
    page_w: int,
) -> dict[str, Any]:
    """Split OCR lines/words across detected vertical table rules and align them into Markdown rows.

    Even when a baseline segmenter merges a line horizontally across a vertical ink rule (common on
    18th-c. ruled rosters and archival repertoria), word-level bboxes are split cleanly across the
    rule X-coordinates into distinct table columns, then grouped into horizontal rows by Y proximity.
    """
    if not lines or not rule_xs_norm or page_w <= 0:
        return {"is_table": False, "n_cols": 0, "headers": [], "rows": [], "markdown": ""}

    rule_px = sorted(float(r) * float(page_w) for r in rule_xs_norm if 0.04 < float(r) < 0.96)
    if not rule_px:
        return {"is_table": False, "n_cols": 0, "headers": [], "rows": [], "markdown": ""}

    edges = [0.0] + rule_px + [float(page_w) + 1.0]
    n_raw_cols = len(edges) - 1

    def _col_for_x(cx: float) -> int:
        for ci in range(n_raw_cols):
            if edges[ci] <= cx < edges[ci + 1]:
                return ci
        return n_raw_cols - 1

    # Step 1: Break each line into per-column cell fragments (splitting by word bboxes when available)
    cells: list[dict[str, Any]] = []
    heights: list[float] = []
    for ln in lines:
        m = _bbox_metrics(ln.get("bbox"))
        txt = str(ln.get("text") or "").strip()
        if not txt or m is None:
            continue
        x0, y0, x1, y1, w, h, cx, cy = m
        heights.append(h)

        words = ln.get("words") or []
        valid_words = [
            (str(wd.get("text") or "").strip(), _bbox_metrics(wd.get("bbox")))
            for wd in words
            if str(wd.get("text") or "").strip() and _bbox_metrics(wd.get("bbox")) is not None
        ]
        if valid_words:
            by_col: dict[int, list[tuple[float, str, float]]] = {}
            for wt, wm in valid_words:
                assert wm is not None
                ci = _col_for_x(wm[6])
                by_col.setdefault(ci, []).append((wm[0], wt, wm[7]))
            for ci, wlist in by_col.items():
                wlist.sort(key=lambda t: t[0])
                cell_txt = " ".join(t[1] for t in wlist)
                cell_cy = float(statistics.median(t[2] for t in wlist))
                cells.append({"col": ci, "cy": cell_cy, "y0": y0, "text": cell_txt})
        else:
            ci = _col_for_x(cx)
            cells.append({"col": ci, "cy": cy, "y0": y0, "text": txt})

    if len(cells) < 4:
        return {"is_table": False, "n_cols": 0, "headers": [], "rows": [], "markdown": ""}

    # Keep only active columns that hold at least 2 entries
    col_counts = [0] * n_raw_cols
    for c in cells:
        col_counts[c["col"]] += 1
    active_cols = [ci for ci, cnt in enumerate(col_counts) if cnt >= 2]
    if len(active_cols) < 2:
        return {"is_table": False, "n_cols": 0, "headers": [], "rows": [], "markdown": ""}

    col_remap = {old_ci: new_ci for new_ci, old_ci in enumerate(active_cols)}
    n_cols = len(active_cols)
    med_h = float(statistics.median(heights)) if heights else 28.0
    row_tol = max(14.0, 0.65 * med_h)

    # Step 2: Cluster cells into horizontal rows by Y proximity
    filtered_cells = [c for c in cells if c["col"] in col_remap]
    filtered_cells.sort(key=lambda c: c["cy"])

    row_clusters: list[dict[str, Any]] = []
    for c in filtered_cells:
        if row_clusters and abs(c["cy"] - row_clusters[-1]["cy_anchor"]) <= row_tol:
            rc = row_clusters[-1]
            rc["items"].append(c)
            # Keep anchor gently centered on the row
            rc["cy_anchor"] = float(statistics.mean(it["cy"] for it in rc["items"]))
        else:
            row_clusters.append({"cy_anchor": c["cy"], "items": [c]})

    rows: list[list[str]] = []
    for rc in row_clusters:
        cols_txt = [""] * n_cols
        for it in sorted(rc["items"], key=lambda z: (z["col"], z["cy"])):
            ni = col_remap[it["col"]]
            cols_txt[ni] = (cols_txt[ni] + " " + it["text"]).strip() if cols_txt[ni] else it["text"]
        if any(cols_txt):
            rows.append(cols_txt)

    if len(rows) < 2:
        return {"is_table": False, "n_cols": 0, "headers": [], "rows": [], "markdown": ""}

    def _esc(val: str) -> str:
        return val.replace("|", "\\|").strip()

    header_row = [f"Col {i + 1}" for i in range(n_cols)]
    md_lines = [
        "| " + " | ".join(header_row) + " |",
        "| " + " | ".join(["---"] * n_cols) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(_esc(v) for v in r) + " |")

    return {
        "is_table": True,
        "n_cols": n_cols,
        "rule_xs_norm": [round(x / float(page_w), 4) for x in rule_px],
        "headers": header_row,
        "rows": rows,
        "markdown": "\n".join(md_lines),
    }


def merge_collinear_single_column_lines(
    lines: list[dict[str, Any]],
    *,
    page_w: int,
    layout_mode: str = "single_column",
    rtl: bool = False,
    y_tol_ratio: float = 0.45,
    max_gap_h_mult: float = 4.2,
    max_gap_w_frac: float = 0.24,
    guard_multi_column: bool = True,
) -> dict[str, Any]:
    """Merge shattered same-row line fragments on wide-spaced single-column personal letters.

    Strictly gated on `layout_mode == "single_column"` AND an optional vertical-gutter valley check
    (`guard_multi_column=True`) so multi-column codices, frame catenae, and ruled tables are never
    accidentally spliced across column gutters. Fixes BLLA line shattering observed on wide-spaced
    19th-c. Austrian personal letters (`wbr_4354603`, Johann Strauss II 1855, Rosa Papier 1889).
    """
    if not lines or layout_mode != "single_column" or page_w <= 0:
        return {
            "lines": list(lines),
            "merged_count": 0,
            "original_count": len(lines),
            "final_count": len(lines),
        }

    indexed: list[dict[str, Any]] = []
    no_bbox: list[dict[str, Any]] = []
    heights: list[float] = []
    for idx, ln in enumerate(lines):
        m = _bbox_metrics(ln.get("bbox"))
        if m is None:
            no_bbox.append(dict(ln))
            continue
        heights.append(m[5])
        item = dict(ln)
        item["_m"] = m
        item["_idx"] = idx
        indexed.append(item)

    if len(indexed) < 2:
        return {
            "lines": list(lines),
            "merged_count": 0,
            "original_count": len(lines),
            "final_count": len(lines),
        }

    # Multi-column valley safety guard: refuse to stitch across a clean column gutter!
    if guard_multi_column and len(indexed) >= 8:
        cx0 = min(it["_m"][0] for it in indexed)
        cx1 = max(it["_m"][2] for it in indexed)
        cw = max(1.0, cx1 - cx0)
        valleys = _find_vertical_valley_splits(indexed, cx0, cx1, cw, max_splits=2)
        if valleys:
            return {
                "lines": list(lines),
                "merged_count": 0,
                "original_count": len(lines),
                "final_count": len(lines),
                "skipped_reason": f"detected_multi_column_valleys({len(valleys)})",
            }

    med_h = float(statistics.median(heights)) if heights else 32.0
    y_tol = max(14.0, y_tol_ratio * med_h)
    max_gap = max(max_gap_h_mult * med_h, max_gap_w_frac * float(page_w))
    min_gap = -0.35 * med_h

    # Cluster into horizontal rows by Y center proximity / vertical overlap
    indexed.sort(key=lambda d: d["_m"][7])
    rows: list[list[dict[str, Any]]] = []
    for item in indexed:
        _, y0, _, y1, _, h, _, cy = item["_m"]
        placed = False
        for row in reversed(rows):
            ref_cy = float(statistics.mean(r["_m"][7] for r in row))
            if abs(cy - ref_cy) <= y_tol:
                row.append(item)
                placed = True
                break
            # Also check direct vertical overlap with any sibling already in this row
            best_ov = 0.0
            for r in row:
                _, ry0, _, ry1, _, rh, _, _ = r["_m"]
                ov = max(0.0, min(y1, ry1) - max(y0, ry0))
                best_ov = max(best_ov, ov / max(1.0, min(h, rh)))
            if best_ov >= 0.48:
                row.append(item)
                placed = True
                break
        if not placed:
            rows.append([item])

    merged_out: list[dict[str, Any]] = []
    merged_count = 0

    for row in rows:
        # Sort fragments left-to-right physically to compute gaps cleanly
        row.sort(key=lambda d: d["_m"][0])
        runs: list[list[dict[str, Any]]] = [[row[0]]]
        for frag in row[1:]:
            prev = runs[-1][-1]
            gap = frag["_m"][0] - prev["_m"][2]
            if min_gap <= gap <= max_gap:
                runs[-1].append(frag)
                merged_count += 1
            else:
                runs.append([frag])

        # Emit each merged run (in reading direction: LTR left-to-right, RTL right-to-left)
        ordered_runs = list(reversed(runs)) if rtl else runs
        for run in ordered_runs:
            if len(run) == 1:
                merged_out.append({k: v for k, v in run[0].items() if not k.startswith("_")})
                continue
            read_frags = list(reversed(run)) if rtl else run
            texts = [str(f.get("text") or "").strip() for f in read_frags if str(f.get("text") or "").strip()]
            joined_text = " ".join(texts)
            x0 = int(min(f["_m"][0] for f in run))
            y0 = int(min(f["_m"][1] for f in run))
            x1 = int(max(f["_m"][2] for f in run))
            y1 = int(max(f["_m"][3] for f in run))

            # Word-weighted confidence
            w_sum = 0.0
            c_sum = 0.0
            all_words: list[Any] = []
            all_bl: list[Any] = []
            for f in read_frags:
                ftxt = str(f.get("text") or "").strip()
                wt = float(max(1, len(ftxt)))
                c_sum += float(f.get("confidence", 0.0) or 0.0) * wt
                w_sum += wt
                if isinstance(f.get("words"), list):
                    all_words.extend(f["words"])
            for f in run:
                if isinstance(f.get("baseline"), list):
                    all_bl.extend(f["baseline"])

            base = {k: v for k, v in read_frags[0].items() if not k.startswith("_")}
            base["text"] = joined_text
            base["bbox"] = [x0, y0, x1, y1]
            base["confidence"] = round(c_sum / max(1.0, w_sum), 4)
            if all_words:
                base["words"] = all_words
            if all_bl:
                base["baseline"] = all_bl
            base["merged_fragments"] = len(run)
            merged_out.append(base)

    merged_out.extend(no_bbox)
    return {
        "lines": merged_out,
        "merged_count": merged_count,
        "original_count": len(lines),
        "final_count": len(merged_out),
    }
