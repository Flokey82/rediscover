"""End-to-end deterministic synthetic damage pipeline for pages, line crops, and partial glyphs."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rediscover.ocr.layout import isolate_parchment_clean, probe_contrast_uniformity, probe_ink_chromaticity
from rediscover.ocr.synthetic.asset_bank import AssetBank
from rediscover.ocr.synthetic.decompose import compose_document, decompose_document
from rediscover.ocr.synthetic.gt_trimmer import (
    TrimmedLineAudit,
    trim_line_for_survival_mask,
    write_trimmed_xml,
)
from rediscover.ocr.synthetic.operators_capture import (
    apply_archival_stamp,
    apply_capture_degradation,
    apply_library_watermark,
    build_archival_mat_background,
    embed_on_archival_mat,
)
from rediscover.ocr.synthetic.operators_geometry import apply_warp_and_shading, build_coupled_warp_field
from rediscover.ocr.synthetic.operators_ink import (
    apply_ink_erosion_chardeg,
    apply_ink_washout,
    apply_iron_gall_halo,
    apply_rubrication,
    apply_verso_bleedthrough,
)
from rediscover.ocr.synthetic.operators_structural import (
    apply_papyrus_delamination,
    apply_rulings_and_distractors,
    build_protected_text_mask,
)
from rediscover.ocr.synthetic.operators_strike import apply_strikethroughs
from rediscover.ocr.synthetic.operators_tears import apply_structural_tears, build_tear_lines
from rediscover.ocr.synthetic.operators_substrate import (
    NOTEBOOK_PAPER_STYLES,
    apply_foxing,
    apply_substrate_browning_and_cast,
    apply_substrate_fiber_texture,
    apply_water_stains,
)
from rediscover.ocr.synthetic.presets import DomainPreset, SEVERITY_SCALES, get_preset
from rediscover.ocr.synthetic.xml_warp import (
    ParsedAnnotation,
    load_xml_annotation,
    map_points_affine,
    warp_and_save_xml,
)


@dataclass
class DegradedPageResult:
    """Output bundle from `degrade_page()`."""

    image_bgr: np.ndarray
    survival_mask: np.ndarray  # (H, W) uint8 (255 = intact document, 0 = erased lacuna/hole)
    warped_line_polygons: list[np.ndarray] = field(default_factory=list)
    trim_audits: list[TrimmedLineAudit] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    ink_retention: np.ndarray | None = None  # (H, W) float32 optical ink visibility on surviving substrate


def _scale_prob(p: float, sev_scale: float) -> float:
    return float(np.clip(p * (0.75 + 0.25 * sev_scale), 0.0, 0.98))


def _sample_active_buckets(
    pr: DomainPreset,
    tier: int,
    allow_archival_mat: bool,
    already_matted: bool,
    damage_budget: str,
    rng: np.random.Generator,
    num_defects: int | None = None,
) -> set[str]:
    """Select which physical defect families fire on this page.

    - `natural` (recommended for HTR training): 70% of pages get only 1-2 focused defects,
      20% get 3, and 10% get 4 stacked defects — avoids over-training on max-damage soup!
    - `sparse`: strictly 1-2 defects per page.
    - `heavy`: 3-5 stacked defects per page.
    - `curriculum`: 70% 1-2 defects, then a thinning tail of 3/4/5/6 (14/9/5/2 %).
    - `all`: legacy independent Bernoulli sampling across every operator.
    - `num_defects`: exact number of defect families (overrides the budget; used by `build-set`).
    """
    candidates: list[tuple[str, float]] = [
        ("washout", pr.washout_prob),
        ("water_stain", pr.water_stain_prob),
        ("bleedthrough", pr.bleedthrough_prob),
        ("browning_foxing", max(pr.browning_prob, pr.foxing_prob)),
        ("erosion_halo", max(pr.erosion_prob, pr.iron_gall_halo_prob)),
        ("rubrication", pr.rubrication_prob),
        ("geometry", max(pr.cockling_prob, pr.gutter_prob, pr.fold_prob)),
        ("fiber", pr.fiber_prob),
        ("stamp_watermark", max(pr.stamp_prob, pr.watermark_prob)),
    ]
    if allow_archival_mat and (not already_matted) and pr.mat_prob > 0.0:
        candidates.append(("archival_mount", pr.mat_prob))
    if tier >= 2:
        t2_w = max(pr.tears_holes_prob, pr.papyrus_delam_prob, pr.table_ruling_prob)
        if t2_w > 0.0:
            candidates.append(("tier2_structural", t2_w))
        if pr.strikethrough_prob > 0.0:
            candidates.append(("strikethrough", max(0.12, 2.0 * pr.strikethrough_prob)))

    candidates = [(nm, w) for nm, w in candidates if w > 0.01]
    if not candidates:
        return set()

    if num_defects is not None:
        k = int(num_defects)
    elif damage_budget == "sparse":
        k = int(rng.choice([1, 2], p=[0.50, 0.50]))
    elif damage_budget == "heavy":
        k = int(rng.choice([3, 4, 5], p=[0.40, 0.40, 0.20]))
    elif damage_budget == "curriculum":
        k = int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.38, 0.32, 0.14, 0.09, 0.05, 0.02]))
    else:  # "natural"
        k = int(rng.choice([1, 2, 3, 4], p=[0.35, 0.35, 0.20, 0.10]))

    k = max(1, min(k, len(candidates)))
    names = [c[0] for c in candidates]
    weights = np.array([c[1] for c in candidates], dtype=np.float64)
    weights /= float(weights.sum())
    chosen = rng.choice(names, size=k, replace=False, p=weights)
    return {str(x) for x in chosen}


def degrade_page(
    bgr: np.ndarray,
    *,
    preset: str | DomainPreset = "genizah_fragment",
    tier: int = 1,
    severity: str = "medium",  # "mild" | "medium" | "severe" | "mixed"
    mode: str = "htr",  # "htr" (margin-safe) | "htr_trim" (text-intersecting tears + GT trimming!) | "partial_glyph"
    damage_budget: str = "natural",  # "natural" (70% 1-2 defects) | "sparse" | "heavy" | "all"
    keep_partial_threshold: float = 0.45,
    seed: int = 42,
    annotation: ParsedAnnotation | None = None,
    out_xml_path: str | Path | None = None,
    out_image_filename: str = "degraded.jpg",
    donor_bgr: np.ndarray | None = None,
    asset_bank: AssetBank | None = None,
    allow_archival_mat: bool = True,
    compute_probes: bool = False,
    tear_families: list[str] | tuple[str, ...] | None = None,
    core_keep_threshold: float = 0.60,
    zone_policy: str = "core",
    num_defects: int | None = None,
    strike_styles: list[str] | tuple[str, ...] | None = None,
) -> DegradedPageResult:
    """Apply layered physical degradation to an existing manuscript scan (+ optional PageXML/ALTO).

    - `tier=1`: Harmless zero-GT-mismatch transforms (washout, stains, foxing, rubrication,
      bleed-through, cockling/gutter/fold geometry, archival mats, stamps, watermarks, optical/microfilm).
    - `tier=2`: Adds structural damage (Phase 5.3e tear families: partial edge tears, corners,
      diagonals, vertical splits, knife trims, crumbled/charred edges, fold splits, worm galleries,
      sewn repairs; plus text-aware glyph-top/bottom shaves & line start/end cuts in `htr_trim`)
      — strictly outside `<TextLine>` polygons when `mode="htr"`.
    - `tear_families`: optional override of the preset's tear family weights (uniform over given names).
    - `core_keep_threshold` / `zone_policy`: zone-aware GT trimming rule for `htr_trim`.
    """
    pr = get_preset(preset) if isinstance(preset, str) else preset
    rng = np.random.default_rng(int(seed))

    sev_choice = str(rng.choice(["mild", "medium", "severe"], p=[0.28, 0.47, 0.25])) if severity == "mixed" else severity
    s = SEVERITY_SCALES.get(sev_choice, 1.0)

    h0, w0 = bgr.shape[:2]
    src_line_polys = [ln.polygon for ln in annotation.lines] if annotation is not None else []
    ops_trace: list[dict[str, Any]] = []

    # Resolution-aware guard: scale fine stroke-disrupting ops gently on low-res (<650px) fragments
    res_scale = min(1.0, float(min(h0, w0)) / 650.0)

    # ------------------------------------------------------------------
    # Stage 0: Detect existing document leaf vs museum mat/card/ruler
    # ------------------------------------------------------------------
    doc_mask = np.full((h0, w0), 255, dtype=np.uint8)
    already_matted = False
    existing_mat_bgr: np.ndarray | None = None
    if min(h0, w0) >= 180:
        sc_m = min(1.0, 640.0 / float(max(h0, w0)))
        sm_bgr = cv2.resize(bgr, (max(64, int(w0 * sc_m)), max(64, int(h0 * sc_m))), interpolation=cv2.INTER_AREA) if sc_m < 1.0 else bgr
        _, sm_mask, (bx0, by0, bx1, by1) = isolate_parchment_clean(sm_bgr)
        full_sm = np.zeros(sm_bgr.shape[:2], dtype=np.uint8)
        full_sm[by0:by1, bx0:bx1] = sm_mask
        bg_frac = float((full_sm == 0).mean())
        if 0.06 <= bg_frac <= 0.85:
            doc_mask = cv2.resize(full_sm, (w0, h0), interpolation=cv2.INTER_NEAREST)
            already_matted = bg_frac >= 0.08
            bg_pix = bgr[doc_mask == 0]
            if bg_pix.size >= 300:
                med_bg = np.median(bg_pix.reshape(-1, 3), axis=0).astype(np.float32)
                std_bg = float(np.clip(np.std(bg_pix.reshape(-1, 3)), 2.5, 10.0))
                grain = rng.normal(0.0, std_bg * 0.45, size=(max(64, h0 // 4), max(64, w0 // 4), 1)).astype(np.float32)
                grain_up = cv2.resize(grain, (w0, h0), interpolation=cv2.INTER_LINEAR)[:, :, None]
                existing_mat_bgr = np.clip(med_bg[None, None, :] + grain_up, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # Stage 1: Optical Beer-Lambert Ink-Substrate Decomposition
    # ------------------------------------------------------------------
    layers = decompose_document(bgr, parchment_mask=doc_mask)

    use_budget = damage_budget != "all"
    active_buckets = (
        _sample_active_buckets(pr, tier, allow_archival_mat, already_matted, damage_budget, rng, num_defects=num_defects)
        if use_budget
        else set()
    )

    def _bucket_on(bucket: str, fallback_prob: float) -> bool:
        if use_budget:
            return bucket in active_buckets
        return bool(rng.random() < fallback_prob)

    # ------------------------------------------------------------------
    # Stage 2: Independent Substrate & Ink Operators (Optical Space)
    # ------------------------------------------------------------------
    moisture_mask: np.ndarray | None = None
    stain_specs: list[tuple[float, float, float]] = []

    if _bucket_on("water_stain", _scale_prob(pr.water_stain_prob, s)):
        st_lo = pr.water_stain_strength[0] * s
        st_hi = min(0.75, pr.water_stain_strength[1] * s)
        layers, moisture_mask, stain_specs, m = apply_water_stains(
            layers,
            rng,
            n_stains_range=pr.water_stain_count,
            strength_range=(st_lo, max(st_lo + 0.04, st_hi)),
            oil_stain_prob=pr.oil_stain_prob,
        )
        ops_trace.append(m)

    if use_budget:
        if "browning_foxing" in active_buckets:
            do_brown = pr.browning_prob > 0.0 and (rng.random() < 0.72 or pr.foxing_prob <= 0.01)
            do_fox = pr.foxing_prob > 0.0 and (rng.random() < 0.60 or not do_brown)
            if do_fox:
                layers, m = apply_foxing(layers, rng, intensity_range=(0.14 * s, min(0.68, 0.48 * s)))
                ops_trace.append(m)
            if do_brown:
                cast = pr.color_cast
                if pr.name == "frontier_codex_pothi" and rng.random() < 0.14:
                    cast = "cyan_scroll"
                b_lo = pr.browning_range[0] * s
                b_hi = min(0.62, pr.browning_range[1] * s)
                layers, m = apply_substrate_browning_and_cast(
                    layers,
                    rng,
                    browning_range=(b_lo, max(b_lo + 0.04, b_hi)),
                    edge_soiling=min(0.55, pr.edge_soiling * s),
                    color_cast=cast,
                )
                ops_trace.append(m)
    else:
        if rng.random() < _scale_prob(pr.foxing_prob, s):
            layers, m = apply_foxing(layers, rng, intensity_range=(0.14 * s, min(0.68, 0.48 * s)))
            ops_trace.append(m)

        if rng.random() < _scale_prob(pr.browning_prob, s):
            cast = pr.color_cast
            if pr.name == "frontier_codex_pothi" and rng.random() < 0.14:
                cast = "cyan_scroll"
            b_lo = pr.browning_range[0] * s
            b_hi = min(0.62, pr.browning_range[1] * s)
            layers, m = apply_substrate_browning_and_cast(
                layers,
                rng,
                browning_range=(b_lo, max(b_lo + 0.04, b_hi)),
                edge_soiling=min(0.55, pr.edge_soiling * s),
                color_cast=cast,
            )
            ops_trace.append(m)

    is_notebook_ruling = pr.fiber_style in NOTEBOOK_PAPER_STYLES
    if (is_notebook_ruling and rng.random() < _scale_prob(pr.fiber_prob, s)) or _bucket_on("fiber", _scale_prob(pr.fiber_prob, s)):
        tile = None
        if asset_bank is not None and not is_notebook_ruling:
            pool_key = "papyrus" if pr.fiber_style == "papyrus" else ("parchment" if pr.fiber_style != "laid" else "rag_paper")
            tiles = asset_bank.substrates.get(pool_key)
            if tiles:
                tile = tiles[int(rng.integers(0, len(tiles)))]
        layers, m = apply_substrate_fiber_texture(
            layers,
            rng,
            style=pr.fiber_style,
            strength=min(0.45, pr.fiber_strength * s * (1.0 if is_notebook_ruling else max(0.35, res_scale))),
            tile=tile,
        )
        ops_trace.append(m)

    # Foreground ink degradations (keep readability floor higher when stacked with heavy stains)
    has_heavy_stain = (moisture_mask is not None) and float((moisture_mask > 0.3).mean()) > 0.25
    if _bucket_on("washout", _scale_prob(pr.washout_prob, s)):
        g_lo = max(0.34 if has_heavy_stain else 0.28, 1.0 - (1.0 - pr.washout_global_ret[0]) * s)
        g_hi = min(1.0, pr.washout_global_ret[1])
        loc_min = max(0.24 if has_heavy_stain else 0.18, pr.washout_local_min / max(0.6, s))
        layers, m = apply_ink_washout(
            layers,
            rng,
            global_retention=(min(g_lo, g_hi), g_hi),
            local_min_retention=min(0.65, loc_min),
            local_strength=min(0.88, 0.62 * s),
            directional_swipe=(rng.random() < pr.washout_swipe_prob),
        )
        ops_trace.append(m)

    if use_budget:
        if "erosion_halo" in active_buckets:
            do_erode = pr.erosion_prob > 0.0 and (rng.random() < 0.70 or pr.iron_gall_halo_prob <= 0.01)
            do_halo = pr.iron_gall_halo_prob > 0.0 and (rng.random() < 0.60 or not do_erode)
            if do_erode:
                layers, m = apply_ink_erosion_chardeg(
                    layers, rng, strength=min(0.68, pr.erosion_strength * s * max(0.35, res_scale))
                )
                ops_trace.append(m)
            if do_halo:
                layers, m = apply_iron_gall_halo(
                    layers,
                    rng,
                    moisture_mask=moisture_mask,
                    halo_strength=min(0.55, 0.30 * s),
                )
                ops_trace.append(m)
    else:
        if rng.random() < _scale_prob(pr.erosion_prob, s):
            layers, m = apply_ink_erosion_chardeg(
                layers, rng, strength=min(0.68, pr.erosion_strength * s * max(0.35, res_scale))
            )
            ops_trace.append(m)

        if rng.random() < _scale_prob(pr.iron_gall_halo_prob, s):
            layers, m = apply_iron_gall_halo(
                layers,
                rng,
                moisture_mask=moisture_mask,
                halo_strength=min(0.55, 0.30 * s),
            )
            ops_trace.append(m)

    if _bucket_on("rubrication", pr.rubrication_prob):
        layers, m = apply_rubrication(layers, rng, line_polygons=src_line_polys, n_lines_range=pr.rubrication_lines)
        ops_trace.append(m)

    if _bucket_on("bleedthrough", _scale_prob(pr.bleedthrough_prob, s)):
        donor_ink = None
        if donor_bgr is not None:
            donor_ink = decompose_document(donor_bgr).ink_density
        op_lo = pr.bleedthrough_opacity[0] * s
        op_hi = min(0.68, pr.bleedthrough_opacity[1] * s)
        layers, m = apply_verso_bleedthrough(
            layers,
            rng,
            donor_ink_density=donor_ink,
            opacity_range=(op_lo, max(op_lo + 0.03, op_hi)),
            tint=pr.bleedthrough_tint,
            sharp_core_weight=pr.bleedthrough_sharp_core,
            verso_density_multiplier=pr.bleedthrough_density_mult,
            cross_writing_prob=pr.bleedthrough_cross_writing_prob,
        )
        ops_trace.append(m)

    # ------------------------------------------------------------------
    # Stage 3: Coupled 2.5D Geometry + Grazing-Light Shading
    # ------------------------------------------------------------------
    if use_budget:
        geom_on = "geometry" in active_buckets
        do_cockle = geom_on and (pr.cockling_prob > 0.0) and (rng.random() < 0.72)
        do_gutter = geom_on and (pr.gutter_prob > 0.0) and (rng.random() < pr.gutter_prob)
        do_folds = geom_on and (pr.fold_prob > 0.0) and (rng.random() < max(0.45, pr.fold_prob))
        if geom_on and not (do_cockle or do_gutter or do_folds):
            do_cockle = True
        do_wwarp = (moisture_mask is not None) and (rng.random() < _scale_prob(pr.water_warp_prob, s))
    else:
        do_cockle = rng.random() < _scale_prob(pr.cockling_prob, s)
        do_gutter = rng.random() < _scale_prob(pr.gutter_prob, s)
        do_wwarp = (moisture_mask is not None) and (rng.random() < _scale_prob(pr.water_warp_prob, s))
        do_folds = rng.random() < _scale_prob(pr.fold_prob, s)

    warp = None
    if do_cockle or do_gutter or do_wwarp or do_folds:
        warp, m = build_coupled_warp_field(
            h0,
            w0,
            rng,
            enable_cockling=do_cockle,
            cockle_amp_px=(pr.cockle_amp_px[0] * s, pr.cockle_amp_px[1] * s),
            enable_gutter=do_gutter,
            gutter_depth=(pr.gutter_depth[0] * s, min(0.52, pr.gutter_depth[1] * s)),
            enable_water_warp=do_wwarp,
            moisture_mask=moisture_mask,
            stain_specs=stain_specs,
            enable_folds=do_folds,
            fold_mode=pr.fold_mode,
        )
        # Apply subtle fold-crease ink abrasion BEFORE recomposing!
        if float(warp.crease_wear.max()) > 0.05:
            layers.ink_density = layers.ink_density * (1.0 - warp.crease_wear[:, :, None])
        ops_trace.append(m)

    img = compose_document(layers)
    cur_doc_mask = doc_mask.copy()
    cur_ink_alpha = layers.ink_alpha.copy()
    if warp is not None:
        img = apply_warp_and_shading(img, warp)
        cur_doc_mask = (warp.warp_image(cur_doc_mask) > 127).astype(np.uint8) * 255
        cur_ink_alpha = np.clip(warp.warp_image(cur_ink_alpha), 0.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------------
    # Stage 4a: Tier-1 Archival Mat Mount + Affine Coordinate Tracking
    # ------------------------------------------------------------------
    affine_2x3: np.ndarray | None = None
    mat_bg: np.ndarray | None = existing_mat_bgr
    # Never double-mat a scan that already includes a museum mat/grid/ruler!
    if allow_archival_mat and (not already_matted) and _bucket_on("archival_mount", pr.mat_prob):
        m_style = str(rng.choice(list(pr.mat_styles)))
        img, mat_bg, affine_2x3, frag_mask, m = embed_on_archival_mat(
            img,
            rng,
            style=m_style,
            rotation_deg_range=pr.mat_rotation_deg,
            add_ruler=pr.mat_add_ruler,
            add_facing_edge=pr.mat_add_facing_edge,
        )
        cur_doc_mask = frag_mask
        cur_ink_alpha = cv2.warpAffine(
            cur_ink_alpha,
            affine_2x3,
            (img.shape[1], img.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        ops_trace.append(m)

    h1, w1 = img.shape[:2]

    # Build unified source -> output coordinate mapper
    def _map_pts(pts: np.ndarray) -> np.ndarray:
        out_pts = warp.map_points_forward(pts) if warp is not None else np.asarray(pts, dtype=np.float32)
        if affine_2x3 is not None:
            out_pts = map_points_affine(out_pts, affine_2x3)
        return out_pts

    warped_polys = [_map_pts(p) for p in src_line_polys] if src_line_polys else []

    # ------------------------------------------------------------------
    # Stage 4b: Tier-1 Overlays (Stamps, Watermarks) & Tier-2 Structural
    # ------------------------------------------------------------------
    if use_budget:
        if "stamp_watermark" in active_buckets:
            if pr.watermark_prob > 0.0 and rng.random() < (pr.watermark_prob / max(0.01, pr.stamp_prob + pr.watermark_prob)):
                img, m = apply_library_watermark(img, rng)
                ops_trace.append(m)
            elif pr.stamp_prob > 0.0:
                img, m = apply_archival_stamp(img, rng)
                ops_trace.append(m)
    else:
        if rng.random() < pr.stamp_prob:
            img, m = apply_archival_stamp(img, rng)
            ops_trace.append(m)

        if rng.random() < pr.watermark_prob:
            img, m = apply_library_watermark(img, rng)
            ops_trace.append(m)

    survival_mask = np.full((h1, w1), 255, dtype=np.uint8)
    ink_retention = np.ones((h1, w1), dtype=np.float32)

    # Output-space GT line geometry + zone models (shared by strikethroughs & text-aware tears)
    _page_lines_cache: list = []

    def _page_lines() -> list:
        if not _page_lines_cache and annotation is not None and annotation.lines:
            w_bases = [
                _map_pts(ln.baseline) if (ln.baseline is not None and len(ln.baseline) >= 2) else None
                for ln in annotation.lines
            ]
            _page_lines_cache.extend(
                build_tear_lines(
                    [_map_pts(ln.polygon) for ln in annotation.lines],
                    w_bases,
                    [ln.text for ln in annotation.lines],
                    cur_ink_alpha,
                )
            )
        return _page_lines_cache

    # Stage 4b': Varied pen strikethroughs / cancellations (own damage bucket, tier >= 2)
    if tier >= 2 and mode != "partial_glyph":
        do_strike = bool(strike_styles) or (
            ("strikethrough" in active_buckets) if use_budget else (rng.random() < _scale_prob(pr.strikethrough_prob, s))
        )
        if do_strike and _page_lines():
            img, ret_s, m = apply_strikethroughs(img, rng, lines=_page_lines(), mode=mode, styles=strike_styles)
            ink_retention = ink_retention * ret_s
            ops_trace.append(m)

    run_tier2 = (tier >= 2) and (
        (not use_budget) or ("tier2_structural" in active_buckets) or mode == "partial_glyph" or bool(tear_families)
    )
    if run_tier2:
        prot_mask = build_protected_text_mask(h1, w1, warped_polys, margin_px=6) if (mode == "htr" and warped_polys) else None
        if mat_bg is None or mat_bg.shape[:2] != (h1, w1):
            mat_bg = (
                cv2.resize(mat_bg, (w1, h1), interpolation=cv2.INTER_LINEAR)
                if mat_bg is not None
                else build_archival_mat_background(h1, w1, rng, style="black_studio")
            )

        if rng.random() < _scale_prob(pr.table_ruling_prob, s):
            img, m = apply_rulings_and_distractors(img, rng, line_polygons=warped_polys, add_table_ruling=True)
            ops_trace.append(m)

        did_t2_cut = False
        if rng.random() < _scale_prob(pr.papyrus_delam_prob, s):
            img, sm_delam, m = apply_papyrus_delamination(
                img,
                rng,
                mat_bgr=mat_bg,
                doc_mask=cur_doc_mask,
                protected_mask=prot_mask,
                mode=mode,
            )
            survival_mask = np.minimum(survival_mask, sm_delam)
            ops_trace.append(m)
            did_t2_cut = True

        if (use_budget and not did_t2_cut) or mode == "partial_glyph" or bool(tear_families) or (rng.random() < _scale_prob(pr.tears_holes_prob, s)):
            hole_bank = asset_bank.holes if asset_bank is not None else None
            # Text-aware tear targeting needs output-space line geometry + zone models
            tear_lines = _page_lines() if mode != "htr" else []
            crease_out = None
            if warp is not None and float(warp.crease_wear.max()) > 0.05:
                crease_out = warp.warp_image(warp.crease_wear.astype(np.float32), border_mode=cv2.BORDER_CONSTANT)
                if affine_2x3 is not None:
                    crease_out = cv2.warpAffine(crease_out, affine_2x3, (w1, h1), flags=cv2.INTER_LINEAR, borderValue=0.0)
            img, sm_holes, ret_t, m = apply_structural_tears(
                img,
                rng,
                mat_bgr=mat_bg,
                doc_mask=cur_doc_mask,
                protected_mask=prot_mask,
                mode=mode,
                profile=pr.tear_profile,
                lines=tear_lines,
                crease=crease_out,
                hole_bank=hole_bank,
                severity_scale=s,
                wormholes_range=pr.wormholes_range,
                string_holes=(rng.random() < pr.string_holes_prob),
                families=tear_families,
            )
            survival_mask = np.minimum(survival_mask, sm_holes)
            ink_retention = np.minimum(ink_retention, ret_t)
            ops_trace.append(m)

    # Stage 4c: Optical / Compression / Microfilm Capture Degradation
    img, m = apply_capture_degradation(
        img,
        rng,
        grayscale_prob=pr.grayscale_prob,
        microfilm_prob=pr.microfilm_prob,
        blur_prob=pr.blur_prob * res_scale,
        vignette_prob=pr.vignette_prob,
        jpeg_prob=pr.jpeg_prob,
    )
    ops_trace.append(m)

    # ------------------------------------------------------------------
    # Stage 5: Exact XML Geometry Propagation / Tier-2 GT Trimming & Probes
    # ------------------------------------------------------------------
    trim_audits: list[TrimmedLineAudit] = []
    if annotation is not None and tier >= 2 and mode == "htr_trim":
        for ln in annotation.lines:
            wp = _map_pts(ln.polygon)
            wb = _map_pts(ln.baseline) if (ln.baseline is not None and len(ln.baseline) >= 2) else None
            aud = trim_line_for_survival_mask(
                ln.line_id,
                ln.text,
                wp,
                wb,
                cur_ink_alpha,
                survival_mask,
                keep_partial_threshold=keep_partial_threshold,
                ink_retention=ink_retention,
                core_keep_threshold=core_keep_threshold,
                zone_policy=zone_policy,
            )
            trim_audits.append(aud)
        if out_xml_path is not None:
            warped_polys = write_trimmed_xml(
                annotation,
                out_xml_path,
                out_image_filename=out_image_filename,
                new_width=w1,
                new_height=h1,
                line_audits=trim_audits,
            )
        else:
            warped_polys = [seg.polygon for aud in trim_audits for seg in aud.segments]
    elif annotation is not None and out_xml_path is not None:
        warped_polys = warp_and_save_xml(
            annotation,
            out_xml_path,
            out_image_filename=out_image_filename,
            new_width=w1,
            new_height=h1,
            point_mapper=_map_pts,
        )

    meta: dict[str, Any] = {
        "preset": pr.name,
        "tier": tier,
        "severity": sev_choice,
        "mode": mode,
        "damage_budget": damage_budget,
        "active_buckets": sorted(active_buckets) if use_budget else "all",
        "seed": int(seed),
        "src_wh": [w0, h0],
        "out_wh": [w1, h1],
        "ops": ops_trace,
    }
    if trim_audits:
        meta["htr_trim"] = {
            "keep_partial_threshold": keep_partial_threshold,
            "lines_orig": len(trim_audits),
            "lines_after": sum(len(a.segments) for a in trim_audits),
            "lines_modified": sum(1 for a in trim_audits if a.was_modified),
            "lines_split": sum(1 for a in trim_audits if len(a.segments) >= 2),
            "lines_erased_all": sum(1 for a in trim_audits if a.was_modified and len(a.segments) == 0),
            "chars_orig": sum(a.n_chars_orig for a in trim_audits),
            "chars_kept": sum(a.n_chars_kept for a in trim_audits),
            "chars_dropped": sum(a.n_chars_dropped for a in trim_audits),
            "partials_kept": sum(a.n_partials_kept for a in trim_audits),
            "core_keep_threshold": core_keep_threshold,
            "zone_policy": zone_policy,
            "segments_clipped_top": sum(1 for a in trim_audits for sg in a.segments if sg.clip_zone == "top"),
            "segments_clipped_bottom": sum(1 for a in trim_audits for sg in a.segments if sg.clip_zone == "bottom"),
            "segments_clipped_both": sum(1 for a in trim_audits for sg in a.segments if sg.clip_zone == "both"),
        }
    tear_ops = [op for op in ops_trace if op.get("op") == "structural_tears"]
    if tear_ops:
        meta["tear_events"] = [ev for op in tear_ops for ev in op.get("tear_events", [])]
    if compute_probes:
        def _probe_view(im: np.ndarray) -> np.ndarray:
            ph, pw = im.shape[:2]
            psc = min(1.0, 1200.0 / float(max(ph, pw)))
            return cv2.resize(im, (max(64, int(pw * psc)), max(64, int(ph * psc))), interpolation=cv2.INTER_AREA) if psc < 1.0 else im

        b_v, a_v = _probe_view(bgr), _probe_view(img)
        meta["contrast_before"] = probe_contrast_uniformity(b_v)
        meta["contrast_after"] = probe_contrast_uniformity(a_v)
        meta["chroma_after"] = probe_ink_chromaticity(a_v)

    return DegradedPageResult(
        image_bgr=img,
        survival_mask=survival_mask,
        warped_line_polygons=warped_polys,
        trim_audits=trim_audits,
        meta=meta,
        ink_retention=ink_retention,
    )


def degrade_line(
    line_bgr: np.ndarray,
    *,
    preset: str | DomainPreset = "genizah_fragment",
    severity: str = "medium",
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fast Tier-1 degradation for standalone line crops (`exotic_htr_gt` parquet / router strips)."""
    res = degrade_page(
        line_bgr,
        preset=preset,
        tier=1,
        severity=severity,
        mode="htr",
        seed=seed,
        allow_archival_mat=False,
        compute_probes=False,
    )
    return res.image_bgr, res.meta


def degrade_glyph_crop(
    glyph_bgr: np.ndarray,
    *,
    preset: str | DomainPreset = "genizah_fragment",
    severity: str = "severe",
    seed: int = 42,
    asset_bank: AssetBank | None = None,
    tear_families: list[str] | tuple[str, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Tier-2 realistic partial-erasure generator for `MaskedGlyphNet` & `Hangman` training.

    Uses glyph-scale tear geometry (edge losses 25-60% of the crop, corners, diagonals, splits,
    holes r=10-25%, stepped ply peels) for crops <= 384 px. Returns `(degraded_bgr, survival_mask_uint8, meta)`
    where `survival_mask` marks legible-intact pixels (255) vs physically torn/holed/delaminated pixels
    or pixels whose ink-bearing top ply was peeled / occluded (0).
    """
    res = degrade_page(
        glyph_bgr,
        preset=preset,
        tier=2,
        severity=severity,
        mode="partial_glyph",
        seed=seed,
        asset_bank=asset_bank,
        allow_archival_mat=False,
        compute_probes=False,
        tear_families=tear_families,
    )
    legible = res.survival_mask.copy()
    if res.ink_retention is not None:
        legible[res.ink_retention < 0.5] = 0
    return res.image_bgr, legible, res.meta


def render_qc_comparison(
    clean_bgr: np.ndarray,
    result: DegradedPageResult,
    *,
    title: str = "",
    panel_height: int = 540,
) -> np.ndarray:
    """Render a 3-panel QC strip: [Clean Original | Degraded Output | Warped XML Overlay]."""
    def _fit(im: np.ndarray) -> np.ndarray:
        h, w = im.shape[:2]
        sc = panel_height / float(max(1, h))
        return cv2.resize(im, (max(64, int(round(w * sc))), panel_height), interpolation=cv2.INTER_AREA)

    p1 = _fit(clean_bgr)
    p2 = _fit(result.image_bgr)

    overlay = result.image_bgr.copy()
    if result.trim_audits:
        # Highlight dropped character spans in translucent red, kept intact in green, kept w/ partial glyph in cyan!
        red_layer = overlay.copy()
        for aud in result.trim_audits:
            for dpoly in aud.dropped_polys:
                arr = np.round(dpoly).astype(np.int32)
                if len(arr) >= 3:
                    cv2.fillPoly(red_layer, [arr], (30, 30, 235))
        overlay = cv2.addWeighted(red_layer, 0.35, overlay, 0.65, 0.0)
        for aud in result.trim_audits:
            for dpoly in aud.dropped_polys:
                arr = np.round(dpoly).astype(np.int32)
                if len(arr) >= 3:
                    cv2.polylines(overlay, [arr], isClosed=True, color=(40, 40, 255), thickness=2, lineType=cv2.LINE_AA)
            for seg in aud.segments:
                arr = np.round(seg.polygon).astype(np.int32)
                col = (240, 210, 0) if seg.has_partial_glyph else (0, 220, 60)
                if len(arr) >= 3:
                    cv2.polylines(overlay, [arr], isClosed=True, color=col, thickness=2, lineType=cv2.LINE_AA)
    else:
        for poly in result.warped_line_polygons:
            arr = np.round(poly).astype(np.int32)
            if len(arr) >= 3:
                cv2.polylines(overlay, [arr], isClosed=True, color=(0, 220, 60), thickness=2, lineType=cv2.LINE_AA)
    # Magenta contour of every physically removed region (survival mask boundary)
    if int((result.survival_mask == 0).sum()) > 0:
        cnts, _ = cv2.findContours((result.survival_mask == 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        th = max(1, int(round(max(overlay.shape[:2]) / 900.0)))
        cv2.drawContours(overlay, cnts, -1, (220, 40, 220), th, cv2.LINE_AA)
    # Label shaved segments: T (glyph tops lost), B (bottoms lost), TB (both)
    for aud in result.trim_audits:
        for seg in aud.segments:
            if seg.clip_zone:
                arr = np.round(seg.polygon).astype(np.int32)
                if len(arr) >= 3:
                    lab = {"top": "T", "bottom": "B", "both": "TB"}[seg.clip_zone]
                    org = (int(arr[:, 0].min()), int(arr[:, 1].min()) - 3)
                    fs = max(0.5, max(overlay.shape[:2]) / 1600.0)
                    cv2.putText(overlay, lab, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 140, 255), max(1, int(fs * 2)), cv2.LINE_AA)
    p3 = _fit(overlay)

    # Label bars
    bar_h = 28
    def _label(im: np.ndarray, txt: str) -> np.ndarray:
        out = np.full((im.shape[0] + bar_h, im.shape[1], 3), 24, dtype=np.uint8)
        out[bar_h:, :] = im
        cv2.putText(out, txt, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 235), 1, cv2.LINE_AA)
        return out

    ops_short = ", ".join(op.get("op", "?") for op in result.meta.get("ops", []))[:72]
    sep = np.full((panel_height + bar_h, 4, 3), 60, dtype=np.uint8)
    return np.hstack(
        [
            _label(p1, f"CLEAN: {title}"),
            sep,
            _label(p2, f"SYNTH [{result.meta.get('preset')}|T{result.meta.get('tier')}|{result.meta.get('severity')}]"),
            sep,
            _label(p3, f"XML WARP ({len(result.warped_line_polygons)} lines) | {ops_short}"),
        ]
    )
