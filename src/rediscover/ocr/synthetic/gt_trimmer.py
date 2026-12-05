"""Tier-2 Ground-Truth Transcription Trimmer & Line Splitter for Text-Intersecting Tears/Holes.

When `mode="htr_trim"` allows jagged outer edge tears, wormholes, or papyrus delamination
to cut directly through `<TextLine>` text:
  1. Projects each line into a baseline-aligned local coordinate frame `(u, v)` so even tilted
     (±35°) or cockled lines map characters accurately along the writing axis.
  2. Trims empty polygon margin to actual pre-tear ink extent `[u_ink_min, u_ink_max]`, then
     allocates character slots using Rediscover's script-aware `char_relative_width` (honoring
     RTL Hebrew/Arabic/Syriac vs LTR Greek/Latin/German) and valley-snaps boundaries to real
     column-projection ink minima (snapping word spaces first!).
  3. Scores true foreground-ink survival `s_i = ink_after_i / ink_before_i` for every character:
       - `s_i < keep_partial_threshold`: character is erased/illegible -> DROPPED
       - `s_i >= keep_partial_threshold`: intact or legible torn partial -> KEPT
  4. Splits any line bisected by an interior wormhole into separate surviving `<TextLine>`
     segments, clips each surviving polygon & baseline tightly to `[u_kept_start, u_kept_end]`
     (zero erased hole or unreadable sliver left inside the line crop!), and writes valid
     Kraken-compatible PageXML / ALTO v4 output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from rediscover.core.hangman import char_relative_width
from rediscover.ocr.synthetic.xml_warp import (
    ParsedAnnotation,
    _extract_ns,
    _format_alto_points,
    _format_page_points,
    _local_tag,
)


@dataclass
class CharSlot:
    """Single character mapped along a line's local left-to-right axis `u`."""

    logical_idx: int
    char: str
    u0: float
    u1: float
    ink_before: float
    ink_after: float
    survival: float
    kept: bool
    core_survival: float = 1.0
    top_before: float = 0.0
    top_after: float = 0.0
    bot_before: float = 0.0
    bot_after: float = 0.0


@dataclass
class SurvivingSegment:
    """One surviving (possibly clipped or split) `<TextLine>` segment after Tier-2 damage."""

    seg_id: str
    text: str
    polygon: np.ndarray  # (K, 2) float32
    baseline: np.ndarray | None  # (M, 2) float32 or None
    u_start: float
    u_end: float
    min_kept_survival: float
    has_partial_glyph: bool
    clip_zone: str = ""  # "" | "top" | "bottom" | "both" (which glyph halves were shaved by damage)


@dataclass
class TrimmedLineAudit:
    """Complete trim audit for one source `<TextLine>` (for QC visualization & diagnostics)."""

    source_line_id: str
    orig_text: str
    rtl: bool
    orig_polygon: np.ndarray
    slots: list[CharSlot] = field(default_factory=list)
    segments: list[SurvivingSegment] = field(default_factory=list)
    dropped_polys: list[np.ndarray] = field(default_factory=list)
    n_chars_orig: int = 0
    n_chars_kept: int = 0
    n_chars_dropped: int = 0
    n_partials_kept: int = 0
    was_modified: bool = False


def detect_rtl(text: str, explicit_dir: str = "") -> bool:
    """Determine if a line is RTL (Hebrew/Arabic/Syriac) from XML metadata or Unicode script."""
    if explicit_dir:
        d = explicit_dir.strip().lower()
        if d in ("rtl", "r", "right-to-left"):
            return True
        if d in ("ltr", "l", "left-to-right"):
            return False
    rtl_cnt = 0
    ltr_cnt = 0
    for ch in text:
        cp = ord(ch)
        if (
            0x0590 <= cp <= 0x05FF  # Hebrew
            or 0x0600 <= cp <= 0x06FF  # Arabic
            or 0x0700 <= cp <= 0x074F  # Syriac
            or 0x0750 <= cp <= 0x077F  # Arabic Supplement
            or 0x08A0 <= cp <= 0x08FF  # Arabic Extended-A
            or 0xFB1D <= cp <= 0xFEFF  # Presentation forms
        ):
            rtl_cnt += 1
        elif ch.isalpha():
            ltr_cnt += 1
    return rtl_cnt > ltr_cnt


def _fit_line_axis(polygon: np.ndarray, baseline: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(origin, e_u, e_v)` where `e_u` points left-to-right along the text line."""
    if baseline is not None and len(baseline) >= 2:
        p0 = baseline[0].astype(np.float32)
        p1 = baseline[-1].astype(np.float32)
        vec = p1 - p0
        ln = float(np.hypot(vec[0], vec[1]))
        if ln > 4.0:
            eu = vec / ln
            if eu[0] < 0.0:
                eu = -eu
            ev = np.array([-eu[1], eu[0]], dtype=np.float32)
            # Ensure ev points downward (+y)
            if ev[1] < 0.0:
                ev = -ev
            origin = polygon.mean(axis=0).astype(np.float32)
            return origin, eu, ev

    # Fallback: PCA / minAreaRect long axis of polygon
    pts = polygon.astype(np.float32)
    origin = pts.mean(axis=0)
    centered = pts - origin
    cov = centered.T @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    eu = eigvecs[:, int(np.argmax(eigvals))].astype(np.float32)
    eu /= max(1e-6, float(np.hypot(eu[0], eu[1])))
    if eu[0] < 0.0:
        eu = -eu
    ev = np.array([-eu[1], eu[0]], dtype=np.float32)
    if ev[1] < 0.0:
        ev = -ev
    return origin, eu, ev


@dataclass
class LineZones:
    """Baseline-relative vertical zone model of one text line in its local `(u, v)` frame.

    `dv` is measured along `ev` (pointing down the page) *relative to the local baseline*
    (which may be curved by cockling), so `dv_top < dv_xtop < dv_base <= dv_bottom`:
      - `[dv_top, dv_xtop)`  ascender zone
      - `[dv_xtop, dv_base]` x-height core band (where most letter identity lives)
      - `(dv_base, dv_bottom]` descender zone
    """

    origin: np.ndarray
    eu: np.ndarray
    ev: np.ndarray
    base_u: np.ndarray
    base_v: np.ndarray
    dv_top: float
    dv_xtop: float
    dv_base: float
    dv_bottom: float
    u_min: float
    u_max: float
    u_ink_min: float
    u_ink_max: float
    rtl: bool = False
    ink_total: float = 0.0

    @property
    def core_height(self) -> float:
        return max(1.0, self.dv_base - self.dv_xtop)

    @property
    def full_height(self) -> float:
        return max(1.0, self.dv_bottom - self.dv_top)

    def baseline_v(self, u: np.ndarray | float) -> np.ndarray:
        return np.interp(np.asarray(u, dtype=np.float32), self.base_u, self.base_v).astype(np.float32)

    def rel_uv(self, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(u, dv)` for world points, `dv` relative to the (curved) baseline."""
        d = np.asarray(pts_world, dtype=np.float32).reshape(-1, 2) - self.origin[None, :]
        u = d @ self.eu
        v = d @ self.ev
        return u.astype(np.float32), (v - self.baseline_v(u)).astype(np.float32)

    def world(self, u: np.ndarray, dv: np.ndarray) -> np.ndarray:
        u_arr = np.asarray(u, dtype=np.float32).ravel()
        dv_arr = np.broadcast_to(np.asarray(dv, dtype=np.float32), u_arr.shape)
        v = self.baseline_v(u_arr) + dv_arr
        return (self.origin[None, :] + u_arr[:, None] * self.eu[None, :] + v[:, None] * self.ev[None, :]).astype(np.float32)


def estimate_line_zones(
    polygon: np.ndarray,
    baseline: np.ndarray | None,
    ink_alpha: np.ndarray,
    text: str = "",
    *,
    explicit_dir: str = "",
) -> LineZones | None:
    """Estimate ascender / x-height core / descender bands of a line from its ink row profile."""
    poly = np.asarray(polygon, dtype=np.float32)
    if poly.ndim != 2 or poly.shape[0] < 3:
        return None
    h, w = ink_alpha.shape[:2]
    x0 = max(0, int(np.floor(float(poly[:, 0].min()))))
    y0 = max(0, int(np.floor(float(poly[:, 1].min()))))
    x1 = min(w, int(np.ceil(float(poly[:, 0].max()))) + 1)
    y1 = min(h, int(np.ceil(float(poly[:, 1].max()))) + 1)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return None

    origin, eu, ev = _fit_line_axis(poly, baseline)
    lmask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(lmask, [np.round(poly - np.array([x0, y0], dtype=np.float32)).astype(np.int32)], 255)
    py, px = np.where(lmask > 0)
    if py.size < 8:
        return None
    pts = np.stack([px.astype(np.float32) + x0, py.astype(np.float32) + y0], axis=1)
    d = pts - origin[None, :]
    u = d @ eu
    v = d @ ev
    ink = ink_alpha[y0:y1, x0:x1][py, px].astype(np.float32)

    # Baseline v(u): from the annotated (warped) baseline when present, else flat (fixed below)
    has_base = baseline is not None and len(baseline) >= 2
    if has_base:
        bd = np.asarray(baseline, dtype=np.float32) - origin[None, :]
        bu, bv = bd @ eu, bd @ ev
        order = np.argsort(bu)
        base_u, base_v = bu[order].astype(np.float32), bv[order].astype(np.float32)
    else:
        base_u = np.array([float(u.min()), float(u.max())], dtype=np.float32)
        base_v = np.zeros(2, dtype=np.float32)
    dv = v - np.interp(u, base_u, base_v)

    lo = int(np.floor(float(dv.min())))
    n_rows = max(3, int(np.ceil(float(dv.max()))) - lo + 1)
    ridx = np.clip(np.floor(dv - lo).astype(np.int32), 0, n_rows - 1)
    prof = np.bincount(ridx, weights=ink, minlength=n_rows).astype(np.float32)
    ink_total = float(prof.sum())

    if ink_total < 2.0 or float(prof.max()) <= 1e-4:
        span = float(dv.max() - dv.min())
        dv_top, dv_bottom = float(dv.min()), float(dv.max())
        dv_xtop, dv_base = dv_top + 0.3 * span, dv_top + 0.75 * span
    else:
        k = max(3, (n_rows // 12) | 1)
        sm = cv2.GaussianBlur(prof.reshape(-1, 1), (1, k), 0).ravel() if n_rows >= 5 else prof
        peak = float(sm.max())
        thr = 0.45 * peak
        ip = int(np.argmax(sm))
        a = ip
        while a > 0 and sm[a - 1] >= thr:
            a -= 1
        b = ip
        while b < n_rows - 1 and sm[b + 1] >= thr:
            b += 1
        nz = np.where(prof > 0.06 * float(prof.max()))[0]
        dv_top = float(lo + (nz[0] if nz.size else 0))
        dv_bottom = float(lo + (nz[-1] + 1 if nz.size else n_rows))
        dv_xtop = float(lo + a)
        dv_base = float(lo + b + 1)
        if dv_base - dv_xtop < 2.0:
            mid = 0.5 * (dv_xtop + dv_base)
            dv_xtop, dv_base = mid - 1.5, mid + 1.5

    if not has_base:
        # Re-anchor the flat baseline at the bottom of the core band
        shift = dv_base
        base_v = base_v + shift
        dv_top, dv_xtop, dv_base, dv_bottom = dv_top - shift, dv_xtop - shift, 0.0, dv_bottom - shift

    # Horizontal ink extent
    u_min, u_max = float(u.min()), float(u.max())
    n_b = max(4, int(np.ceil(u_max - u_min)) + 1)
    bidx = np.clip(np.floor(u - u_min).astype(np.int32), 0, n_b - 1)
    uprof = np.bincount(bidx, weights=ink, minlength=n_b)
    nzu = np.where(uprof > max(1e-4, 0.06 * float(uprof.max() if uprof.size else 0.0)))[0]
    u_ink_min = u_min + float(nzu[0]) if nzu.size >= 2 else u_min
    u_ink_max = u_min + float(nzu[-1]) + 1.0 if nzu.size >= 2 else u_max

    return LineZones(
        origin=origin.astype(np.float32),
        eu=eu.astype(np.float32),
        ev=ev.astype(np.float32),
        base_u=base_u,
        base_v=base_v.astype(np.float32),
        dv_top=float(min(dv_top, dv_xtop - 0.5)),
        dv_xtop=float(dv_xtop),
        dv_base=float(dv_base),
        dv_bottom=float(max(dv_bottom, dv_base + 0.5)),
        u_min=u_min,
        u_max=u_max,
        u_ink_min=float(u_ink_min),
        u_ink_max=float(u_ink_max),
        rtl=detect_rtl(re.sub(r"\s+", " ", text or "").strip(), explicit_dir),
        ink_total=ink_total,
    )


def _clip_polygon_to_u_band(
    polygon: np.ndarray,
    origin: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    u_min: float,
    u_max: float,
) -> np.ndarray:
    """Clip a 2D polygon cleanly to the half-space slab `u_min <= (p - origin)·eu <= u_max` (Sutherland-Hodgman)."""
    pts = np.asarray(polygon, dtype=np.float32)
    if pts.shape[0] < 3:
        return pts

    def _clip_halfplane(poly_in: list[np.ndarray], val_fn) -> list[np.ndarray]:
        if not poly_in:
            return []
        out: list[np.ndarray] = []
        n = len(poly_in)
        for i in range(n):
            a = poly_in[i]
            b = poly_in[(i + 1) % n]
            da = float(val_fn(a))
            db = float(val_fn(b))
            if da >= 0.0:
                out.append(a)
                if db < 0.0:
                    denom = da - db
                    t = float(np.clip(da / denom, 0.0, 1.0)) if abs(denom) > 1e-6 else 0.0
                    out.append(a + t * (b - a))
            elif db >= 0.0:
                denom = db - da
                t = float(np.clip((-da) / denom, 0.0, 1.0)) if abs(denom) > 1e-6 else 0.0
                out.append(a + t * (b - a))
        return out

    plist = [p.copy() for p in pts]
    plist = _clip_halfplane(plist, lambda p: float(np.dot(p - origin, eu)) - u_min)
    plist = _clip_halfplane(plist, lambda p: u_max - float(np.dot(p - origin, eu)))

    if len(plist) < 3:
        # Fallback oriented rectangle matching original v-extent
        vs = (pts - origin) @ ev
        v0, v1 = float(vs.min()), float(vs.max())
        return np.array(
            [
                origin + u_min * eu + v0 * ev,
                origin + u_max * eu + v0 * ev,
                origin + u_max * eu + v1 * ev,
                origin + u_min * eu + v1 * ev,
            ],
            dtype=np.float32,
        )
    return np.stack(plist, axis=0).astype(np.float32)


def _clip_baseline_to_u_band(
    baseline: np.ndarray | None,
    origin: np.ndarray,
    eu: np.ndarray,
    u_min: float,
    u_max: float,
) -> np.ndarray | None:
    """Clip an open `<Baseline>` polyline cleanly to `u in [u_min, u_max]`."""
    if baseline is None or len(baseline) < 2:
        return None
    pts = np.asarray(baseline, dtype=np.float32)
    us = (pts - origin) @ eu
    # Keep original point ordering (LTR or RTL); orient ascending for clipping then restore if needed
    reversed_order = bool(us[-1] < us[0])
    if reversed_order:
        pts = pts[::-1]
        us = us[::-1]

    out: list[np.ndarray] = []
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        ua, ub = float(us[i]), float(us[i + 1])
        if max(ua, ub) < u_min or min(ua, ub) > u_max:
            continue
        du = ub - ua
        if abs(du) < 1e-5:
            if u_min <= ua <= u_max:
                out.append(a)
            continue
        t0 = max(0.0, min(1.0, (u_min - ua) / du)) if du > 0 else max(0.0, min(1.0, (u_max - ua) / du))
        t1 = max(0.0, min(1.0, (u_max - ua) / du)) if du > 0 else max(0.0, min(1.0, (u_min - ua) / du))
        if t0 > t1:
            t0, t1 = t1, t0
        p_start = a + t0 * (b - a)
        p_end = a + t1 * (b - a)
        if not out or float(np.hypot(*(p_start - out[-1]))) > 1.0:
            out.append(p_start)
        if float(np.hypot(*(p_end - out[-1]))) > 1.0:
            out.append(p_end)

    if len(out) < 2:
        # Synthesize 2-point baseline projected onto median baseline v
        v_mean = float(np.mean((pts - origin) @ np.array([-eu[1], eu[0]], dtype=np.float32)))
        ev = np.array([-eu[1], eu[0]], dtype=np.float32)
        out = [origin + u_min * eu + v_mean * ev, origin + u_max * eu + v_mean * ev]

    arr = np.stack(out, axis=0).astype(np.float32)
    return arr[::-1].copy() if reversed_order else arr


def _allocate_valley_snapped_slots(
    text: str,
    rtl: bool,
    u_ink_min: float,
    u_ink_max: float,
    ink_prof: np.ndarray,
    u_offset: float,
) -> list[tuple[int, str, float, float]]:
    """Allocate `(logical_idx, char, u0, u1)` left-to-right using proportional widths + ink-valley snapping.

    Snaps inter-word space boundaries first (larger search radius) so word boundaries lock onto
    real visual whitespace gaps, then snaps character cuts within each word cleanly!
    """
    raw = re.sub(r"\s+", " ", (text or "").strip())
    if not raw:
        return []

    chars_logical = list(enumerate(raw))
    # Visual left-to-right order
    vis = list(reversed(chars_logical)) if rtl else chars_logical
    weights = [0.70 if ch == " " else char_relative_width(ch) for _, ch in vis]
    w_sum = sum(weights) or 1.0
    span = max(2.0, u_ink_max - u_ink_min)
    n_bins = len(ink_prof)

    # Smooth 1D ink projection slightly to find stable inter-character / inter-word valleys
    if n_bins >= 5:
        prof_sm = cv2.GaussianBlur(ink_prof.astype(np.float32).reshape(1, -1), (1, 5), 0).ravel()
    else:
        prof_sm = ink_prof.astype(np.float32)

    # Compute nominal cumulative cuts in u-coordinates
    nom_cuts = [u_ink_min]
    acc = 0.0
    for wt in weights:
        acc += wt
        nom_cuts.append(u_ink_min + span * (acc / w_sum))

    # Stage 1: Anchor WORD-SPACE intervals to genuine low-ink visual whitespace gaps
    # (prevents cumulative width drift on medieval scribal stretching / wide glyphs!)
    mean_cw = span / max(1.0, float(len(vis)))
    prof_max = max(float(prof_sm.max()), 1e-4)
    prof_norm = prof_sm / prof_max

    space_idxs = [i for i, (_, ch) in enumerate(vis) if ch == " "]
    anchored: dict[int, float] = {0: u_ink_min, len(vis): u_ink_max}
    last_anchor_u = u_ink_min
    for si in space_idxs:
        nom_mid = 0.5 * (nom_cuts[si] + nom_cuts[si + 1])
        sp_w = max(2.0, nom_cuts[si + 1] - nom_cuts[si])
        rad = max(4.0, mean_cw * 1.45)
        b_lo = max(int(np.floor(last_anchor_u - u_offset)) + 2, int(np.floor(nom_mid - rad - u_offset)))
        b_hi = min(n_bins - 3, int(np.ceil(nom_mid + rad - u_offset)))
        if b_hi > b_lo:
            bs = np.arange(b_lo, b_hi + 1, dtype=np.float32)
            # Prefer real zero-ink valleys close to nominal space midpoint
            dist_pen = 0.18 * np.abs((bs + u_offset) - nom_mid) / max(1.0, rad)
            score = prof_norm[b_lo : b_hi + 1] + dist_pen
            best_b = b_lo + int(np.argmin(score))
            mid_u = float(best_b) + u_offset
            # Expand slightly across contiguous low-ink gap around best_b
            gap_thr = max(0.08, float(prof_norm[best_b]) + 0.06)
            g_l = best_b
            while g_l > b_lo and prof_norm[g_l - 1] <= gap_thr and (best_b - g_l) < sp_w * 0.85:
                g_l -= 1
            g_r = best_b
            while g_r < b_hi and prof_norm[g_r + 1] <= gap_thr and (g_r - best_b) < sp_w * 0.85:
                g_r += 1
            u_l = max(last_anchor_u + 1.0, float(g_l) + u_offset)
            u_r = max(u_l + 1.0, float(g_r + 1) + u_offset)
            anchored[si] = u_l
            anchored[si + 1] = u_r
            last_anchor_u = u_r

    # Stage 2: Allocate characters within each anchored word span + gentle local valley-snap
    cuts = [0.0] * (len(vis) + 1)
    anchor_keys = sorted(anchored.keys())
    for a_idx in range(len(anchor_keys) - 1):
        i0 = anchor_keys[a_idx]
        i1 = anchor_keys[a_idx + 1]
        u0_a = anchored[i0]
        u1_a = anchored[i1]
        cuts[i0] = u0_a
        cuts[i1] = u1_a
        if i1 - i0 <= 1:
            continue
        seg_w = weights[i0:i1]
        seg_sum = sum(seg_w) or 1.0
        seg_span = max(1.0, u1_a - u0_a)
        sub_nom = [u0_a]
        sub_acc = 0.0
        for wt in seg_w:
            sub_acc += wt
            sub_nom.append(u0_a + seg_span * (sub_acc / seg_sum))
        for local_k in range(1, len(sub_nom) - 1):
            k = i0 + local_k
            nom = sub_nom[local_k]
            avg_cw = 0.5 * ((sub_nom[local_k] - sub_nom[local_k - 1]) + (sub_nom[local_k + 1] - sub_nom[local_k]))
            rad = max(1.0, avg_cw * 0.24)
            b_lo = max(int(np.floor(cuts[k - 1] - u_offset)) + 1, int(np.floor(nom - rad - u_offset)))
            b_hi = min(n_bins - 2, int(np.ceil(nom + rad - u_offset)))
            if b_hi > b_lo:
                best_b = b_lo + int(np.argmin(prof_sm[b_lo : b_hi + 1]))
                snapped = float(best_b) + u_offset
                cuts[k] = max(cuts[k - 1] + 1.0, min(sub_nom[local_k + 1] - 0.5, snapped))
            else:
                cuts[k] = max(cuts[k - 1] + 0.5, nom)

    out: list[tuple[int, str, float, float]] = []
    for k, (log_idx, ch) in enumerate(vis):
        out.append((log_idx, ch, cuts[k], cuts[k + 1]))
    return out


def trim_line_for_survival_mask(
    line_id: str,
    text: str,
    polygon: np.ndarray,
    baseline: np.ndarray | None,
    ink_alpha_warped: np.ndarray,
    survival_mask: np.ndarray,
    *,
    explicit_dir: str = "",
    keep_partial_threshold: float = 0.45,
    intact_threshold: float = 0.80,
    min_surviving_chars: int = 2,
    pad_u_px: float = 2.0,
    ink_retention: np.ndarray | None = None,
    core_keep_threshold: float = 0.60,
    zone_policy: str = "core",  # "core" (zone-aware, default) | "ink" (legacy total-ink rule)
) -> TrimmedLineAudit:
    """Trim or split a single `<TextLine>` against `survival_mask` using true foreground ink survival.

    `ink_retention` (float `[0, 1]`, same shape as `survival_mask`) captures ink that is still on
    surviving substrate but optically lost (peeled two-ply tear bands, charring, repair thread).

    Zone-aware legibility (`zone_policy="core"`): a glyph is kept only if total surviving ink is
    `>= keep_partial_threshold` AND surviving ink inside its x-height core band is
    `>= core_keep_threshold`. Losing ascenders/descenders alone is safe; losing the core (where
    `h`/`b`/`l`, `n`/`r`, `ב`/`כ` are distinguished) is not — such glyphs are dropped.
    """
    clean_text = re.sub(r"\s+", " ", (text or "").strip())
    rtl = detect_rtl(clean_text, explicit_dir)
    poly = np.asarray(polygon, dtype=np.float32)

    audit = TrimmedLineAudit(
        source_line_id=line_id,
        orig_text=clean_text,
        rtl=rtl,
        orig_polygon=poly,
        n_chars_orig=len(clean_text),
    )
    if not clean_text or poly.shape[0] < 3:
        return audit

    h, w = survival_mask.shape[:2]
    x0 = max(0, int(np.floor(float(poly[:, 0].min()))))
    y0 = max(0, int(np.floor(float(poly[:, 1].min()))))
    x1 = min(w, int(np.ceil(float(poly[:, 0].max()))) + 1)
    y1 = min(h, int(np.ceil(float(poly[:, 1].max()))) + 1)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return audit

    # Rasterize line polygon inside tight ROI
    roi_h, roi_w = y1 - y0, x1 - x0
    poly_local = np.round(poly - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
    lmask = np.zeros((roi_h, roi_w), dtype=np.uint8)
    cv2.fillPoly(lmask, [poly_local], 255)

    roi_surv = survival_mask[y0:y1, x0:x1] > 0
    roi_ink = ink_alpha_warped[y0:y1, x0:x1].astype(np.float32)
    has_ret = ink_retention is not None and ink_retention.shape[:2] == survival_mask.shape[:2]
    roi_ret = ink_retention[y0:y1, x0:x1].astype(np.float32) if has_ret else None

    # Fast path: if 100% of pixels inside the line polygon survived intact, no trim needed!
    inside = lmask > 0
    touched = bool(np.any(inside & (~roi_surv)))
    if not touched and roi_ret is not None:
        touched = bool(np.any((roi_ret < 0.97) & inside & (roi_ink > 0.15)))
    if not touched:
        audit.segments = [
            SurvivingSegment(
                seg_id=line_id,
                text=clean_text,
                polygon=poly,
                baseline=baseline,
                u_start=0.0,
                u_end=0.0,
                min_kept_survival=1.0,
                has_partial_glyph=False,
            )
        ]
        audit.n_chars_kept = len(clean_text)
        audit.was_modified = False
        return audit

    # Line was touched by a Tier-2 tear/hole! Project inside pixels onto baseline-aligned axis `u`.
    origin, eu, ev = _fit_line_axis(poly, baseline)
    py, px = np.where(inside)
    if py.size < 8:
        return audit

    pts_world = np.stack([px.astype(np.float32) + x0, py.astype(np.float32) + y0], axis=1)
    u_vals = (pts_world - origin) @ eu
    u_poly_min = float(u_vals.min())
    u_poly_max = float(u_vals.max())
    n_bins = max(8, int(np.ceil(u_poly_max - u_poly_min)) + 1)
    bin_idx = np.clip(np.floor(u_vals - u_poly_min).astype(np.int32), 0, n_bins - 1)

    ink_pix = roi_ink[py, px]
    surv_pix = roi_surv[py, px].astype(np.float32)
    if roi_ret is not None:
        surv_ink = surv_pix * np.clip(roi_ret[py, px], 0.0, 1.0)
    else:
        surv_ink = surv_pix

    # 1D profiles along u: total ink before tear, surviving ink after tear, total pixels, surviving pixels
    ink_before_prof = np.bincount(bin_idx, weights=ink_pix, minlength=n_bins).astype(np.float32)
    ink_after_prof = np.bincount(bin_idx, weights=ink_pix * surv_ink, minlength=n_bins).astype(np.float32)
    pix_before_prof = np.bincount(bin_idx, minlength=n_bins).astype(np.float32)
    pix_after_prof = np.bincount(bin_idx, weights=surv_pix, minlength=n_bins).astype(np.float32)

    # Zone-aware profiles: x-height core band + upper/lower glyph halves (baseline-relative, curved)
    zones = estimate_line_zones(poly, baseline, ink_alpha_warped, clean_text, explicit_dir=explicit_dir)
    use_zones = zones is not None and zone_policy == "core"
    if zones is not None:
        dv_pix = (pts_world - zones.origin) @ zones.ev - zones.baseline_v((pts_world - zones.origin) @ zones.eu)
        in_core = ((dv_pix >= zones.dv_xtop) & (dv_pix <= zones.dv_base)).astype(np.float32)
        mid = 0.5 * (zones.dv_xtop + zones.dv_base)
        in_top = (dv_pix < mid).astype(np.float32)
    else:
        in_core = np.ones_like(ink_pix)
        in_top = np.zeros_like(ink_pix)
    in_bot = 1.0 - in_top
    core_before_prof = np.bincount(bin_idx, weights=ink_pix * in_core, minlength=n_bins).astype(np.float32)
    core_after_prof = np.bincount(bin_idx, weights=ink_pix * surv_ink * in_core, minlength=n_bins).astype(np.float32)
    top_before_prof = np.bincount(bin_idx, weights=ink_pix * in_top, minlength=n_bins).astype(np.float32)
    top_after_prof = np.bincount(bin_idx, weights=ink_pix * surv_ink * in_top, minlength=n_bins).astype(np.float32)
    bot_before_prof = np.bincount(bin_idx, weights=ink_pix * in_bot, minlength=n_bins).astype(np.float32)
    bot_after_prof = np.bincount(bin_idx, weights=ink_pix * surv_ink * in_bot, minlength=n_bins).astype(np.float32)

    # Trim empty horizontal polygon margin to actual ink extent so character slots anchor accurately!
    peak_ink = float(ink_before_prof.max()) if n_bins else 0.0
    if peak_ink > 0.15:
        nz = np.where(ink_before_prof > peak_ink * 0.06)[0]
        if nz.size >= 4:
            u_ink_min = u_poly_min + float(nz[0])
            u_ink_max = u_poly_min + float(nz[-1]) + 1.0
        else:
            u_ink_min, u_ink_max = u_poly_min, u_poly_max
    else:
        u_ink_min, u_ink_max = u_poly_min, u_poly_max

    raw_slots = _allocate_valley_snapped_slots(clean_text, rtl, u_ink_min, u_ink_max, ink_before_prof, u_poly_min)

    slots: list[CharSlot] = []
    for log_idx, ch, u0, u1 in raw_slots:
        b0 = max(0, int(np.floor(u0 - u_poly_min)))
        b1 = min(n_bins, max(b0 + 1, int(np.ceil(u1 - u_poly_min))))
        ib = float(ink_before_prof[b0:b1].sum())
        ia = float(ink_after_prof[b0:b1].sum())
        pb = float(pix_before_prof[b0:b1].sum())
        pa = float(pix_after_prof[b0:b1].sum())
        geom_surv = pa / max(1.0, pb)
        if ch == " " or ib < 0.25:
            surv = geom_surv
        else:
            surv = ia / max(1e-6, ib)
        cb = float(core_before_prof[b0:b1].sum())
        ca = float(core_after_prof[b0:b1].sum())
        # Core survival only meaningful when the glyph actually has ink in its core band
        core_surv = (ca / max(1e-6, cb)) if (ch != " " and cb >= max(0.25, 0.12 * ib)) else surv
        kept = bool(surv >= keep_partial_threshold)
        if use_zones and ch != " ":
            kept = kept and bool(core_surv >= core_keep_threshold)
        slots.append(
            CharSlot(
                logical_idx=log_idx,
                char=ch,
                u0=u0,
                u1=u1,
                ink_before=ib,
                ink_after=ia,
                survival=float(np.clip(surv, 0.0, 1.0)),
                kept=kept,
                core_survival=float(np.clip(core_surv, 0.0, 1.0)),
                top_before=float(top_before_prof[b0:b1].sum()),
                top_after=float(top_after_prof[b0:b1].sum()),
                bot_before=float(bot_before_prof[b0:b1].sum()),
                bot_after=float(bot_after_prof[b0:b1].sum()),
            )
        )

    audit.slots = slots

    # Group contiguous surviving runs in visual left-to-right order (handles both edge tears & interior wormhole splits!)
    # Note: a single dropped space surrounded by kept chars shouldn't split unless actual non-space ink was erased!
    for i in range(1, len(slots) - 1):
        if slots[i].char == " " and (not slots[i].kept) and slots[i - 1].kept and slots[i + 1].kept:
            # Check if the gap is wide (real hole) vs tiny 1-space nick
            if slots[i].survival > 0.15:
                slots[i].kept = True

    runs: list[list[CharSlot]] = []
    cur_run: list[CharSlot] = []
    dropped_runs: list[list[CharSlot]] = []
    cur_drop: list[CharSlot] = []

    for sl in slots:
        if sl.kept:
            if cur_drop:
                dropped_runs.append(cur_drop)
                cur_drop = []
            cur_run.append(sl)
        else:
            if cur_run:
                runs.append(cur_run)
                cur_run = []
            cur_drop.append(sl)
    if cur_run:
        runs.append(cur_run)
    if cur_drop:
        dropped_runs.append(cur_drop)

    # Record dropped polygons for visual QC highlighting
    for dr in dropped_runs:
        du0 = max(u_poly_min, dr[0].u0)
        du1 = min(u_poly_max, dr[-1].u1)
        if du1 > du0 + 1.0:
            audit.dropped_polys.append(_clip_polygon_to_u_band(poly, origin, eu, ev, du0, du1))

    # Build clean surviving segments (trimming leading/trailing whitespace & dropping tiny stubs)
    segments: list[SurvivingSegment] = []
    # In RTL, logical reading order runs right-to-left (reverse of visual left-to-right runs!)
    ordered_runs = list(reversed(runs)) if rtl else runs
    for seg_idx, run in enumerate(ordered_runs):
        # Strip leading/trailing spaces in visual order
        while run and run[0].char == " ":
            run = run[1:]
        while run and run[-1].char == " ":
            run = run[:-1]
        non_space = [s for s in run if s.char != " "]
        if len(non_space) < min_surviving_chars:
            continue

        # Reconstruct logical text of this surviving run
        ordered_chars = sorted(run, key=lambda s: s.logical_idx)
        seg_text = re.sub(r"\s+", " ", "".join(s.char for s in ordered_chars)).strip()
        if len(seg_text.replace(" ", "")) < min_surviving_chars:
            continue

        u_s = max(u_poly_min, run[0].u0 - pad_u_px)
        u_e = min(u_poly_max, run[-1].u1 + pad_u_px)
        seg_poly = _clip_polygon_to_u_band(poly, origin, eu, ev, u_s, u_e)
        seg_base = _clip_baseline_to_u_band(baseline, origin, eu, u_s, u_e)
        min_surv = min(s.survival for s in non_space)
        has_partial = any(s.survival < intact_threshold for s in non_space)
        tb = sum(s.top_before for s in non_space)
        ta = sum(s.top_after for s in non_space)
        bb = sum(s.bot_before for s in non_space)
        ba = sum(s.bot_after for s in non_space)
        top_s = ta / tb if tb > 0.5 else 1.0
        bot_s = ba / bb if bb > 0.5 else 1.0
        clip_zone = ""
        if top_s < 0.95 and bot_s < 0.95:
            clip_zone = "both"
        elif top_s < 0.95 and top_s < bot_s - 0.03:
            clip_zone = "top"
        elif bot_s < 0.95 and bot_s < top_s - 0.03:
            clip_zone = "bottom"
        seg_id = line_id if len(ordered_runs) == 1 else f"{line_id}_seg{seg_idx}"
        segments.append(
            SurvivingSegment(
                seg_id=seg_id,
                text=seg_text,
                polygon=seg_poly,
                baseline=seg_base,
                u_start=u_s,
                u_end=u_e,
                min_kept_survival=round(float(min_surv), 3),
                has_partial_glyph=has_partial,
                clip_zone=clip_zone,
            )
        )

    audit.segments = segments
    audit.n_chars_kept = sum(len(seg.text) for seg in segments)
    audit.n_chars_dropped = max(0, audit.n_chars_orig - audit.n_chars_kept)
    audit.n_partials_kept = sum(
        1 for sl in slots if sl.kept and sl.char != " " and sl.survival < intact_threshold
    )
    audit.was_modified = True
    return audit


def write_trimmed_xml(
    ann: ParsedAnnotation,
    out_xml_path: str | Path,
    *,
    out_image_filename: str,
    new_width: int,
    new_height: int,
    line_audits: list[TrimmedLineAudit],
) -> list[np.ndarray]:
    """Write PageXML or ALTO v4 replacing each `<TextLine>` with its 0, 1, or 2+ surviving trimmed segments."""
    root_copy = ET.fromstring(ET.tostring(ann.tree.getroot(), encoding="utf-8"))
    if ann.ns_uri:
        ET.register_namespace("", ann.ns_uri)
    ns_prefix = f"{{{ann.ns_uri}}}" if ann.ns_uri else ""

    audit_by_idx = list(line_audits)
    all_kept_polys: list[np.ndarray] = []

    def _clamp_pts(pts: np.ndarray) -> np.ndarray:
        out = np.asarray(pts, dtype=np.float32).copy()
        if out.size:
            out[:, 0] = np.clip(out[:, 0], 0.0, float(max(1, new_width - 1)))
            out[:, 1] = np.clip(out[:, 1], 0.0, float(max(1, new_height - 1)))
        return out

    def _bbox_attrs(pts: np.ndarray) -> tuple[int, int, int, int]:
        x0 = int(round(float(pts[:, 0].min())))
        y0 = int(round(float(pts[:, 1].min())))
        x1 = int(round(float(pts[:, 0].max())))
        y1 = int(round(float(pts[:, 1].max())))
        return x0, y0, max(1, x1 - x0), max(1, y1 - y0)

    line_cursor = 0

    if ann.fmt == "page":
        for el in root_copy.iter():
            lname = _local_tag(el.tag)
            if lname == "Page":
                el.attrib["imageFilename"] = out_image_filename
                el.attrib["imageWidth"] = str(int(new_width))
                el.attrib["imageHeight"] = str(int(new_height))
            elif lname == "TextRegion":
                new_children: list[ET.Element] = []
                for ch in list(el):
                    if _local_tag(ch.tag) != "TextLine":
                        new_children.append(ch)
                        continue
                    if line_cursor >= len(audit_by_idx):
                        new_children.append(ch)
                        continue
                    audit = audit_by_idx[line_cursor]
                    line_cursor += 1
                    for seg in audit.segments:
                        tl = ET.Element(f"{ns_prefix}TextLine", {"id": seg.seg_id})
                        p_cl = _clamp_pts(seg.polygon)
                        ET.SubElement(tl, f"{ns_prefix}Coords", {"points": _format_page_points(p_cl)})
                        if seg.baseline is not None and len(seg.baseline) >= 2:
                            b_cl = _clamp_pts(seg.baseline)
                            ET.SubElement(tl, f"{ns_prefix}Baseline", {"points": _format_page_points(b_cl)})
                        te = ET.SubElement(tl, f"{ns_prefix}TextEquiv")
                        uni = ET.SubElement(te, f"{ns_prefix}Unicode")
                        uni.text = seg.text
                        new_children.append(tl)
                        all_kept_polys.append(p_cl)
                el[:] = new_children
    else:  # alto
        for el in root_copy.iter():
            lname = _local_tag(el.tag)
            if lname == "fileName":
                el.text = out_image_filename
            elif lname == "Page":
                el.attrib["WIDTH"] = str(int(new_width))
                el.attrib["HEIGHT"] = str(int(new_height))
            elif lname == "PrintSpace":
                el.attrib["HPOS"] = "0"
                el.attrib["VPOS"] = "0"
                el.attrib["WIDTH"] = str(int(new_width))
                el.attrib["HEIGHT"] = str(int(new_height))
            elif lname == "TextBlock":
                new_children = []
                for ch in list(el):
                    if _local_tag(ch.tag) != "TextLine":
                        new_children.append(ch)
                        continue
                    if line_cursor >= len(audit_by_idx):
                        new_children.append(ch)
                        continue
                    audit = audit_by_idx[line_cursor]
                    line_cursor += 1
                    tagrefs = ch.attrib.get("TAGREFS", "")
                    basedir = ch.attrib.get("BASEDIRECTION", "")
                    for seg in audit.segments:
                        p_cl = _clamp_pts(seg.polygon)
                        hpos, vpos, bw, bh = _bbox_attrs(p_cl)
                        attrs = {
                            "ID": seg.seg_id,
                            "HPOS": str(hpos),
                            "VPOS": str(vpos),
                            "WIDTH": str(bw),
                            "HEIGHT": str(bh),
                        }
                        if seg.baseline is not None and len(seg.baseline) >= 2:
                            attrs["BASELINE"] = _format_alto_points(_clamp_pts(seg.baseline))
                        if tagrefs:
                            attrs["TAGREFS"] = tagrefs
                        if basedir:
                            attrs["BASEDIRECTION"] = basedir
                        tl = ET.Element(f"{ns_prefix}TextLine", attrs)
                        sh = ET.SubElement(tl, f"{ns_prefix}Shape")
                        ET.SubElement(sh, f"{ns_prefix}Polygon", {"POINTS": _format_alto_points(p_cl)})
                        ET.SubElement(
                            tl,
                            f"{ns_prefix}String",
                            {
                                "CONTENT": seg.text,
                                "HPOS": str(hpos),
                                "VPOS": str(vpos),
                                "WIDTH": str(bw),
                                "HEIGHT": str(bh),
                            },
                        )
                        new_children.append(tl)
                        all_kept_polys.append(p_cl)
                el[:] = new_children

    out_path = Path(out_xml_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root_copy).write(out_path, encoding="utf-8", xml_declaration=True)
    return all_kept_polys
