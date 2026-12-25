"""High-Density Text Packing & Dual-Component Realistic Bleed-Through Generator.

Designed from Wave 2 & Wave 3 empirical failures on real historical correspondence and notebooks:
  - 1834 Biedermeier thin rag-paper letters (`wbr_biedermeier_3965511`: ~45-55% verso bleed-through)
  - 19th-c. ruled-paper alchemical notebooks (`wellcome_eng_recipes_b19287355`: ruled lines + dense bleed)
  - Dense 16th-19th c. correspondence & codices where tall ascenders/descenders touch across tight leading.

Key invariants (Rediscover Scientific Rigor):
  - **Zero OCR Contamination:** Only accepts human-transcribed ground-truth line crops `(image_bgr, text)`
    (never OCR predictions) and emits exact PageXML polygons + baselines + transcriptions.
  - **Optical Beer-Lambert Compositing:** Extracts illumination-normalized foreground optical ink density
    per line crop and sums ink optically onto synthetic rag paper / parchment / ruled notebook paper so
    overlapping ascenders and descenders blend physically without rectangular crop borders!
  - **Dual-Component Verso Bleed-Through:** Composites a *distinct* mirrored set of real human-transcribed
    lines (optionally higher-density and/or 90-deg cross-written) with sharp iron-gall stroke cores +
    anisotropically fiber-diffused warm-brown / blue-grey halos.
"""
from __future__ import annotations

import json
import xml.sax.saxutils as saxutils
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from rediscover.ocr.script_atlas import clean_polygon_black_mask
from rediscover.ocr.synthetic.decompose import DocumentLayers, compose_document
from rediscover.ocr.synthetic.noise import fbm2d
from rediscover.ocr.synthetic.operators_ink import apply_verso_bleedthrough
from rediscover.ocr.synthetic.operators_substrate import NOTEBOOK_PAPER_STYLES, apply_substrate_fiber_texture


@dataclass
class PackedLineGT:
    line_id: str
    text: str
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    baseline: list[tuple[int, int]]
    polygon: list[tuple[int, int]]
    col_idx: int = 0


@dataclass
class DenseBleedthroughPage:
    image_bgr: np.ndarray
    lines: list[PackedLineGT]
    pagexml: str
    meta: dict[str, Any] = field(default_factory=dict)


def extract_clean_ink_density(line_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract clean `(ink_density_bgr, ink_alpha)` from a real cropped line image in Beer-Lambert space.

    Strips Kraken/CATMuS polygon black-mask corners (`clean_polygon_black_mask`), removes thin
    crop-edge frame artifacts, and estimates local paper illumination smoothly so lines composite
    organically with zero rectangular box edges while preserving cursive hairlines and downstrokes.
    """
    if line_bgr is None or line_bgr.size == 0:
        raise ValueError("Empty line image")
    raw_bgr = cv2.cvtColor(line_bgr, cv2.COLOR_GRAY2BGR) if line_bgr.ndim == 2 else line_bgr
    h, w = raw_bgr.shape[:2]

    # 1. Track border-connected pure-black polygon masks (CATMuS / Kraken polygon crops!) BEFORE cleaning
    is_near_black = (raw_bgr.max(axis=2) <= 12).astype(np.uint8)
    poly_mask_bg = np.zeros((h, w), dtype=bool)
    if int(is_near_black.sum()) > 0:
        n_cc, cc_labels = cv2.connectedComponents(is_near_black, connectivity=4)
        if n_cc > 1:
            border_ids = set(np.unique(cc_labels[0, :]).tolist())
            border_ids.update(np.unique(cc_labels[-1, :]).tolist())
            border_ids.update(np.unique(cc_labels[:, 0]).tolist())
            border_ids.update(np.unique(cc_labels[:, -1]).tolist())
            border_ids.discard(0)
            if border_ids:
                poly_mask_bg = np.isin(cc_labels, list(border_ids))
                # Dilate by 2px so anti-aliased polygon cut seams vanish completely!
                poly_mask_bg = cv2.dilate(
                    poly_mask_bg.astype(np.uint8),
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                ) > 0

    bgr = clean_polygon_black_mask(raw_bgr)
    f = np.clip(bgr.astype(np.float32) / 255.0, 1.0 / 255.0, 1.0)

    # 2. Estimate local paper illumination smoothly via percentile-safe morphological closing + Gaussian blur
    k_bg = max(15, min(61, (max(12, h // 2) | 1)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg, k_bg))
    closed = cv2.morphologyEx(f, cv2.MORPH_CLOSE, kernel)
    paper_est = cv2.GaussianBlur(closed, (0, 0), sigmaX=max(5.0, k_bg * 0.35))
    paper_est = np.maximum(paper_est, 0.25)

    # Beer-Lambert optical ink density: D = -ln(I / I_paper) >= 0
    ratio = np.clip(f / paper_est, 0.02, 1.0)
    od = -np.log(ratio)

    # Zero out polygon-mask background pixels AND a subtle 2px perimeter feather (kills thin crop-box borders)
    if poly_mask_bg.any():
        od[poly_mask_bg] = 0.0
    if h >= 12 and w >= 16:
        edge_w = np.ones((h, w), dtype=np.float32)
        edge_w[0, :] = 0.0
        edge_w[-1, :] = 0.0
        edge_w[:, 0] = 0.0
        edge_w[:, -1] = 0.0
        if h >= 16 and w >= 20:
            edge_w[1, :] *= 0.35
            edge_w[-2, :] *= 0.35
            edge_w[:, 1] *= 0.35
            edge_w[:, -2] *= 0.35
        od *= edge_w[:, :, None]

    # Soft noise floor removes subtle paper grain so lines composite seamlessly onto a new sheet
    od_scalar = od.mean(axis=2)
    active_vals = od_scalar[~poly_mask_bg] if (~poly_mask_bg).any() else od_scalar.reshape(-1)
    noise_floor = max(0.055, float(np.percentile(active_vals, 50)) + 0.035)
    soft_gate = np.clip((od_scalar - noise_floor) / max(0.06, noise_floor * 1.4), 0.0, 1.0)
    clean_od = od * soft_gate[:, :, None]
    p99 = max(0.25, float(np.percentile(clean_od.mean(axis=2), 99.0)))
    alpha = np.clip(clean_od.mean(axis=2) / p99, 0.0, 1.0)
    return clean_od.astype(np.float32), alpha.astype(np.float32)


def _make_paper_substrate(
    h: int,
    w: int,
    rng: np.random.Generator,
    *,
    paper_style: str = "rag_warm",  # "rag_warm" | "parchment" | "blue_notebook" | "cream_letter"
) -> np.ndarray:
    """Create realistic smooth paper reflectance `(h, w, 3)` float32 in `[0, 1]` (BGR)."""
    palettes = {
        "rag_warm": np.array([0.74, 0.83, 0.89], dtype=np.float32),       # warm aged Austrian rag paper
        "parchment": np.array([0.67, 0.79, 0.87], dtype=np.float32),      # medieval warm parchment
        "blue_notebook": np.array([0.88, 0.86, 0.80], dtype=np.float32),  # 19c pale blue-tinted ledger/notebook
        "cream_letter": np.array([0.81, 0.87, 0.91], dtype=np.float32),   # crisp 19c cream stationery
    }
    base = palettes.get(paper_style, palettes["rag_warm"])
    jitter = rng.uniform(-0.035, 0.035, size=(3,)).astype(np.float32)
    base = np.clip(base + jitter, 0.45, 0.96)

    # Gentle multi-scale paper mottling + subtle edge aging
    mottle = (fbm2d(h, w, rng, base_grid=4, octaves=4) - 0.5) * 0.075
    fine = (fbm2d(h, w, rng, base_grid=max(16, min(h, w) // 24), octaves=2) - 0.5) * 0.025
    sub = base[None, None, :] * (1.0 + mottle[:, :, None] + fine[:, :, None])
    return np.clip(sub, 0.25, 0.98).astype(np.float32)


def snap_y_to_paper_lines(
    line_slot_idx: int,
    des_h: int,
    horizontal_ys: Sequence[float],
    rng: np.random.Generator,
    *,
    baseline_frac: float = 0.72,
    jitter_px: float = 3.2,
    row_stride: int = 1,
    drift_offset_px: float = 0.0,
) -> tuple[int, float] | None:
    """Snap a text line's top-y so its baseline (`y0 + des_h * baseline_frac`) sits on a paper rule.

    Returns `(y0, target_rule_y)` with natural human baseline jitter (`+/- jitter_px`, slightly biased
    so strokes occasionally ride 1-2px above or dip onto the rule, while descenders cross beneath it),
    or `None` if no paper rule remains in range.
    """
    if not horizontal_ys:
        return None
    rule_idx = line_slot_idx * max(1, int(row_stride))
    if rule_idx >= len(horizontal_ys):
        return None
    rule_y = float(horizontal_ys[rule_idx])
    # Gaussian-like bounded human jitter around the paper rule
    jit = float(np.clip(rng.normal(0.0, max(0.3, jitter_px * 0.55)), -jitter_px * 1.4, jitter_px * 1.4))
    target_baseline_y = rule_y + jit + float(drift_offset_px)
    y0 = int(round(target_baseline_y - float(des_h) * baseline_frac))
    return max(2, y0), rule_y


def _pack_lines_into_density(
    line_items: Sequence[tuple[np.ndarray, str]],
    *,
    h: int,
    w: int,
    rng: np.random.Generator,
    columns: int = 1,
    target_line_height: int = 58,
    line_pitch_ratio: float = 0.86,
    margin_x_frac: float = 0.075,
    margin_y_frac: float = 0.055,
    record_gt: bool = True,
    rule_geometry: dict[str, Any] | None = None,
    line_alignment: str = "freeform",  # "snapped" | "freeform" | "mixed"
    snap_jitter_px: float = 3.2,
    snap_margin_prob: float = 0.78,
) -> tuple[np.ndarray, np.ndarray, list[PackedLineGT], dict[str, Any]]:
    """Pack real line crops into a high-density optical-density canvas.

    Supports:
      - `line_alignment="snapped"`: snaps baselines to `rule_geometry["horizontal_ys"]` (with human
        jitter, optional row_stride=1/2 for fine grids, and left-margin alignment).
      - `line_alignment="freeform"`: writes independently of paper rulings at tight `line_pitch_ratio`.
      - `line_alignment="mixed"`: mostly snapped, with realistic mid-page off-grid drift / free insertions.
    """
    ink_od = np.zeros((h, w, 3), dtype=np.float32)
    ink_alpha = np.zeros((h, w), dtype=np.float32)
    packed: list[PackedLineGT] = []

    if not line_items:
        return ink_od, ink_alpha, packed, {"alignment_used": line_alignment, "snapped_lines": 0, "freeform_lines": 0}

    n_cols = max(1, min(3, int(columns)))
    rg = rule_geometry or {}
    h_ys: list[float] = [float(y) for y in rg.get("horizontal_ys", [])]
    spacing_px = float(rg.get("spacing_px", 0.0) or 0.0)
    header_y = int(rg.get("header_y", 0) or 0)
    left_mx = rg.get("left_margin_x")
    right_mx = rg.get("right_margin_x")

    use_snap = (line_alignment in ("snapped", "mixed")) and len(h_ys) >= 4
    # Choose row stride naturally: 1 row for standard lined/Seyes/ledger; 1 or 2 rows for fine 5mm grids/mm paper!
    row_stride = 1
    if use_snap and spacing_px > 0.0:
        if spacing_px < target_line_height * 0.62:
            row_stride = 2 if rng.random() < 0.78 else 1
        elif spacing_px < target_line_height * 0.80:
            row_stride = 2 if rng.random() < 0.35 else 1

    # Honor printed vertical margins when snapped (or ~78% of the time on ruled notebooks)
    snap_margins = use_snap and (n_cols == 1) and (rng.random() < snap_margin_prob)
    if snap_margins and left_mx is not None and int(left_mx) < int(w * 0.40):
        mx_left = int(left_mx) + int(rng.integers(4, 18))
    else:
        mx_left = int(round(w * margin_x_frac))
    if snap_margins and right_mx is not None and int(right_mx) > int(w * 0.55):
        mx_right = max(mx_left + 160, int(right_mx) - int(rng.integers(4, 16)))
    else:
        mx_right = w - int(round(w * margin_x_frac))

    my_top = max(int(round(h * margin_y_frac)), header_y + 6)
    my_bot = int(round(h * margin_y_frac))
    gutter = int(round(w * (0.035 if n_cols == 2 else 0.028))) if n_cols > 1 else 0
    usable_w = max(120, (mx_right - mx_left) - gutter * (n_cols - 1))
    col_w = usable_w // n_cols

    idx = 0
    line_num = 0
    snapped_cnt = 0
    freeform_cnt = 0

    for c_idx in range(n_cols):
        cx0 = mx_left + c_idx * (col_w + gutter)
        cur_y = my_top + int(rng.integers(0, max(4, target_line_height // 4)))
        slot_idx = int(rng.integers(0, 2))  # occasionally leave 1 blank top rule
        drift_px = 0.0
        drifted_off_grid = False

        while idx < len(line_items) or not record_gt:
            src_bgr, text = line_items[idx % len(line_items)]
            idx += 1
            try:
                od, al = extract_clean_ink_density(src_bgr)
            except Exception:
                continue
            lh, lw = od.shape[:2]
            if lh < 8 or lw < 16:
                continue

            # When snapped to paper rules, size handwriting proportionally to `spacing_px * row_stride`
            if use_snap and not drifted_off_grid and spacing_px > 0.0:
                eff_pitch = spacing_px * float(row_stride)
                # Real handwriting height is typically ~0.88x..1.25x the ruled pitch (ascenders/descenders overlap slightly)
                des_h = max(24, int(round(eff_pitch * float(rng.uniform(0.92, 1.22)))))
            else:
                des_h = max(24, int(round(target_line_height * float(rng.uniform(0.92, 1.08)))))

            sc = float(des_h) / float(lh)
            new_w = max(24, int(round(lw * sc)))
            max_line_w = int(col_w * float(rng.uniform(0.88, 0.99)))
            if new_w > max_line_w:
                sc_w = float(max_line_w) / float(new_w)
                new_w = max_line_w
                des_h = max(20, int(round(des_h * sc_w)))

            # Determine vertical position: snapped to paper rule OR freeform!
            line_was_snapped = False
            if use_snap and not drifted_off_grid:
                if line_alignment == "mixed" and line_num >= 4 and rng.random() < 0.14:
                    # Mid-page realistic drift off-grid (writer stops following paper rules!)
                    drifted_off_grid = True
                else:
                    # Occasional tiny progressive drift (+/- 0.6px) + rare skipped blank rule
                    if line_num > 0 and rng.random() < 0.08:
                        slot_idx += 1
                    drift_px = float(np.clip(drift_px + rng.uniform(-0.7, 0.7), -4.5, 4.5))
                    snapped = snap_y_to_paper_lines(
                        slot_idx,
                        des_h,
                        h_ys,
                        rng,
                        baseline_frac=0.72,
                        jitter_px=snap_jitter_px,
                        row_stride=row_stride,
                        drift_offset_px=drift_px,
                    )
                    if snapped is None:
                        break
                    y0, _rule_y = snapped
                    slot_idx += 1
                    cur_y = y0 + max(14, int(round(des_h * line_pitch_ratio)))
                    line_was_snapped = True

            if not line_was_snapped:
                if cur_y + int(des_h * 0.72) >= (h - my_bot):
                    break
                y0 = cur_y
                pitch_jit = float(rng.uniform(0.92, 1.08))
                cur_y += max(14, int(round(des_h * line_pitch_ratio * pitch_jit)))

            if y0 + int(des_h * 0.75) >= (h - 6):
                break

            od_rs = cv2.resize(od, (new_w, des_h), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC)
            al_rs = cv2.resize(al, (new_w, des_h), interpolation=cv2.INTER_AREA if sc < 1.0 else cv2.INTER_CUBIC)

            # Slight natural horizontal indent (tighter when margin-aligned!)
            max_ind = 16 if snap_margins else max(3, min(28, max(3, col_w - new_w) // 4))
            indent = int(rng.integers(0, max(2, max_ind)))
            x0 = min(cx0 + indent, max(cx0, cx0 + col_w - new_w))
            y1 = min(h - 4, y0 + des_h)
            x1 = min(w - 4, x0 + new_w)
            ch = y1 - y0
            cw = x1 - x0
            if ch < 14 or cw < 20:
                break

            # Additive optical density: overlapping ascenders/descenders darken naturally without clipping!
            ink_od[y0:y1, x0:x1] += od_rs[:ch, :cw]
            ink_alpha[y0:y1, x0:x1] = np.maximum(ink_alpha[y0:y1, x0:x1], al_rs[:ch, :cw])

            if line_was_snapped:
                snapped_cnt += 1
            else:
                freeform_cnt += 1

            if record_gt:
                line_num += 1
                by = y0 + int(round(ch * 0.72))
                poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                packed.append(
                    PackedLineGT(
                        line_id=f"c{c_idx}_l{line_num:03d}",
                        text=text,
                        bbox=(x0, y0, x1, y1),
                        baseline=[(x0 + 2, by), (x1 - 2, by)],
                        polygon=poly,
                        col_idx=c_idx,
                    )
                )

    pack_meta = {
        "alignment_used": line_alignment,
        "row_stride": row_stride if use_snap else 0,
        "snapped_lines": snapped_cnt,
        "freeform_lines": freeform_cnt,
        "margin_snapped": bool(snap_margins),
    }
    return ink_od, ink_alpha, packed, pack_meta


def build_pagexml_for_packed_lines(
    image_filename: str,
    width: int,
    height: int,
    lines: Sequence[PackedLineGT],
) -> str:
    """Emit standards-compliant PageXML (2019-07-15) with exact polygons, baselines, and GT text."""
    parts = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">',
        "  <Metadata><Creator>Rediscover Synth DenseBleedthrough</Creator></Metadata>",
        f'  <Page imageFilename="{saxutils.escape(image_filename)}" imageWidth="{width}" imageHeight="{height}">',
        f'    <TextRegion id="r0"><Coords points="0,0 {width},0 {width},{height} 0,{height}"/>',
    ]
    for ln in lines:
        p_str = " ".join(f"{x},{y}" for x, y in ln.polygon)
        b_str = " ".join(f"{x},{y}" for x, y in ln.baseline)
        t_esc = saxutils.escape(ln.text)
        parts.append(
            f'      <TextLine id="{ln.line_id}">'
            f'<Coords points="{p_str}"/>'
            f'<Baseline points="{b_str}"/>'
            f"<TextEquiv><Unicode>{t_esc}</Unicode></TextEquiv>"
            f"</TextLine>"
        )
    parts.extend(["    </TextRegion>", "  </Page>", "</PcGts>"])
    return "\n".join(parts)


def synthesize_high_density_page(
    recto_lines: Sequence[tuple[np.ndarray, str]],
    *,
    verso_lines: Sequence[tuple[np.ndarray, str]] | None = None,
    width: int = 1400,
    height: int = 1900,
    columns: int = 1,
    target_line_height: int = 58,
    line_pitch_ratio: float = 0.84,
    bleedthrough_opacity: tuple[float, float] = (0.30, 0.56),
    sharp_core_weight: float = 0.45,
    verso_density_multiplier: float = 1.6,
    cross_writing_prob: float = 0.15,
    bleedthrough_tint: str = "warm_brown",
    ruled_paper: bool = False,
    paper_ruling: str | None = None,  # None | "random_notebook" | any NOTEBOOK_PAPER_STYLES
    line_alignment: str = "auto",     # "auto" (65% snapped / 35% freeform on ruled) | "snapped" | "freeform" | "mixed"
    snap_jitter_px: float = 3.2,
    paper_style: str = "rag_warm",
    image_filename: str = "dense_bleed.jpg",
    seed: int = 42,
) -> DenseBleedthroughPage:
    """Synthesize a higher-density historical/technical manuscript page with realistic heavy verso bleed-through.

    - Supports all 10 procedural paper rulings (`lined_notebook`, `grid_notebook`, `lined_dual_margin`,
      `square_dual_margin`, `millimeter_paper`, `gz_paper`, `engineering_graph`, `seyes_paper`,
      `ledger_columnar`, `dot_grid`) or plain laid rag paper.
    - Supports BOTH rule-snapped handwriting (`line_alignment="snapped"` with human baseline jitter &
      optional margin alignment) AND line-independent freeform handwriting (`line_alignment="freeform"`),
      plus `"mixed"` mid-page drift and `"auto"` (65% snapped / 35% freeform on ruled papers).
    - Preserves 100% exact ground-truth PageXML coordinates and human transcriptions!
    """
    rng = np.random.default_rng(int(seed))
    sub = _make_paper_substrate(height, width, rng, paper_style=paper_style)

    # Resolve paper ruling first so we have exact `rule_geometry` for baseline snapping!
    if paper_ruling == "random_notebook":
        ruling_style: str | None = str(NOTEBOOK_PAPER_STYLES[int(rng.integers(0, len(NOTEBOOK_PAPER_STYLES)))])
    elif paper_ruling is not None:
        ruling_style = str(paper_ruling)
    elif ruled_paper:
        ruling_style = "lined_notebook"
    else:
        ruling_style = None

    layers = DocumentLayers(
        substrate_smooth=sub,
        substrate_micro=np.zeros((height, width, 3), dtype=np.float32),
        ink_density=np.zeros((height, width, 3), dtype=np.float32),
        ink_alpha=np.zeros((height, width), dtype=np.float32),
        extra_density=np.zeros((height, width, 3), dtype=np.float32),
        parchment_mask=np.full((height, width), 255, dtype=np.uint8),
    )

    if ruling_style is not None:
        layers, fiber_meta = apply_substrate_fiber_texture(layers, rng, style=ruling_style, strength=0.23)
    else:
        layers, fiber_meta = apply_substrate_fiber_texture(layers, rng, style="laid", strength=0.10)

    rule_geom = fiber_meta.get("rule_geometry")
    if line_alignment == "auto":
        if rule_geom and rule_geom.get("horizontal_ys"):
            resolved_align = str(rng.choice(["snapped", "mixed", "freeform"], p=[0.50, 0.18, 0.32]))
        else:
            resolved_align = "freeform"
    else:
        resolved_align = line_alignment

    recto_od, recto_alpha, packed_gt, pack_meta = _pack_lines_into_density(
        recto_lines,
        h=height,
        w=width,
        rng=rng,
        columns=columns,
        target_line_height=target_line_height,
        line_pitch_ratio=line_pitch_ratio,
        record_gt=True,
        rule_geometry=rule_geom,
        line_alignment=resolved_align,
        snap_jitter_px=snap_jitter_px,
    )
    layers.ink_density = recto_od
    layers.ink_alpha = recto_alpha

    # Build distinct high-density verso donor density map from verso_lines (or shuffled recto lines)
    donor_src = list(verso_lines) if verso_lines else list(recto_lines)
    if donor_src:
        perm = rng.permutation(len(donor_src)).tolist()
        verso_seq = [donor_src[i] for i in perm]
        verso_pitch = max(0.68, line_pitch_ratio * 0.86)
        # Verso writing may also be snapped or freeform independently of recto!
        verso_align = "snapped" if (rule_geom and rng.random() < 0.55) else "freeform"
        donor_od, _, _, _ = _pack_lines_into_density(
            verso_seq,
            h=height,
            w=width,
            rng=rng,
            columns=columns,
            target_line_height=max(32, int(round(target_line_height * float(rng.uniform(0.90, 1.06))))),
            line_pitch_ratio=verso_pitch,
            record_gt=False,
            rule_geometry=rule_geom,
            line_alignment=verso_align,
            snap_jitter_px=snap_jitter_px,
        )
    else:
        donor_od = None

    layers, bleed_meta = apply_verso_bleedthrough(
        layers,
        rng,
        donor_ink_density=donor_od,
        opacity_range=bleedthrough_opacity,
        tint=bleedthrough_tint,
        sharp_core_weight=sharp_core_weight,
        verso_density_multiplier=verso_density_multiplier,
        cross_writing_prob=cross_writing_prob,
        ink_pooling_gamma=1.12,
    )

    out_bgr = compose_document(layers)
    pagexml = build_pagexml_for_packed_lines(image_filename, width, height, packed_gt)

    ink_density_frac = float((recto_alpha > 0.25).mean())
    return DenseBleedthroughPage(
        image_bgr=out_bgr,
        lines=packed_gt,
        pagexml=pagexml,
        meta={
            "width": width,
            "height": height,
            "columns": columns,
            "n_lines_packed": len(packed_gt),
            "line_pitch_ratio": round(float(line_pitch_ratio), 3),
            "recto_ink_area_frac": round(ink_density_frac, 4),
            "ruled_paper": bool(ruling_style is not None),
            "paper_ruling": fiber_meta.get("style", "laid"),
            "paper_style": paper_style,
            "alignment": pack_meta,
            "bleedthrough": bleed_meta,
            "seed": int(seed),
        },
    )


def generate_dense_bleedthrough_dataset(
    line_pairs: Sequence[tuple[Path, str]],
    out_dir: str | Path,
    *,
    n_pages: int = 12,
    columns_choices: Sequence[int] = (1, 1, 2),
    pitch_range: tuple[float, float] = (0.76, 0.96),
    opacity_range: tuple[float, float] = (0.28, 0.56),
    ruled_prob: float = 0.50,
    paper_ruling_choices: Sequence[str] = NOTEBOOK_PAPER_STYLES,
    line_alignment_choices: Sequence[str] = ("snapped", "snapped", "mixed", "freeform"),
    export_line_crops: bool = True,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Batch-generate high-density + heavy bleed-through training pages (PageXML + optional Kraken line crops).

    Covers all 10 procedural notebook/technical paper styles (lined, square, dual-margin, Millimeterpapier,
    GZ isometric/construction, engineering graph, Seyes, ledger, dot-grid) and both rule-snapped and
    freeform text alignments. Strictly requires human-transcribed `(line_image_path, gt_text)` pairs.
    """
    out = Path(out_dir)
    pages_dir = out / "pages"
    lines_dir = out / "lines"
    pages_dir.mkdir(parents=True, exist_ok=True)
    if export_line_crops:
        lines_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(int(seed))
    loaded: list[tuple[np.ndarray, str]] = []
    for lp, txt in line_pairs:
        if not txt or not lp.exists():
            continue
        arr = np.fromfile(str(lp), dtype=np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is not None and im.shape[0] >= 12 and im.shape[1] >= 24:
            loaded.append((im, txt))

    if len(loaded) < 4:
        raise ValueError(f"Need at least 4 valid human GT line images to synthesize dense pages, got {len(loaded)}")

    manifest_pages: list[dict[str, Any]] = []
    total_lines = 0

    for pi in range(n_pages):
        cols = int(columns_choices[int(rng.integers(0, len(columns_choices)))])
        pitch = float(rng.uniform(*pitch_range))
        ruled = bool(rng.random() < ruled_prob)
        ruling_style = str(paper_ruling_choices[int(rng.integers(0, len(paper_ruling_choices)))]) if ruled else None
        align_mode = str(line_alignment_choices[int(rng.integers(0, len(line_alignment_choices)))]) if ruled else "freeform"
        pstyle = str(rng.choice(["blue_notebook", "cream_letter", "rag_warm"])) if ruled else str(rng.choice(["rag_warm", "parchment", "cream_letter"]))
        lh = int(rng.integers(46, 66)) if cols == 1 else int(rng.integers(38, 52))
        need = min(len(loaded), max(24, int(round((1700 / max(24, lh * pitch)) * cols)) + 6))

        r_idxs = rng.choice(len(loaded), size=need, replace=(need > len(loaded)))
        v_idxs = rng.choice(len(loaded), size=need, replace=(need > len(loaded)))
        recto_seq = [loaded[int(i)] for i in r_idxs]
        verso_seq = [loaded[int(i)] for i in v_idxs]

        img_name = f"dense_bleed_{pi:04d}.jpg"
        page = synthesize_high_density_page(
            recto_seq,
            verso_lines=verso_seq,
            width=1400,
            height=1900,
            columns=cols,
            target_line_height=lh,
            line_pitch_ratio=pitch,
            bleedthrough_opacity=opacity_range,
            sharp_core_weight=float(rng.uniform(0.32, 0.55)),
            verso_density_multiplier=float(rng.uniform(1.4, 2.3)),
            cross_writing_prob=0.18 if (cols == 1 and not ruled) else 0.0,
            bleedthrough_tint="blue_grey" if ruled else "warm_brown",
            ruled_paper=ruled,
            paper_ruling=ruling_style,
            line_alignment=align_mode,
            paper_style=pstyle,
            image_filename=img_name,
            seed=int(seed) + pi * 97,
        )

        img_p = pages_dir / img_name
        xml_p = pages_dir / f"dense_bleed_{pi:04d}.xml"
        cv2.imwrite(str(img_p), page.image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 93])
        xml_p.write_text(page.pagexml, encoding="utf-8")

        if export_line_crops:
            ph, pw = page.image_bgr.shape[:2]
            for ln in page.lines:
                x0, y0, x1, y1 = ln.bbox
                # Slight vertical padding preserves full ascenders/descenders + authentic bleed context!
                pad_y = max(3, int((y1 - y0) * 0.10))
                cy0, cy1 = max(0, y0 - pad_y), min(ph, y1 + pad_y)
                crop = page.image_bgr[cy0:cy1, x0:x1]
                stem = f"dense_bleed_{pi:04d}_{ln.line_id}"
                cv2.imwrite(str(lines_dir / f"{stem}.png"), crop)
                (lines_dir / f"{stem}.gt.txt").write_text(ln.text, encoding="utf-8")

        total_lines += len(page.lines)
        manifest_pages.append({"image": str(img_p), "pagexml": str(xml_p), **page.meta})

    summary = {
        "n_pages": len(manifest_pages),
        "total_recto_lines": total_lines,
        "mean_lines_per_page": round(total_lines / max(1, len(manifest_pages)), 1),
        "pages": manifest_pages,
    }
    (out / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
