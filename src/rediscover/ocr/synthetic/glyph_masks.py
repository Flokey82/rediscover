"""Realistic glyph-level tear masks for MaskedGlyphNet training (Phase 5.3e).

PURE NUMPY on purpose: `scripts/wsl_train_partial_glyph_cnn.py` loads this file directly via
`importlib.util.spec_from_file_location` inside the WSL Kraken venv, without importing the heavy
`rediscover.ocr` package (no OpenCV / rediscover imports allowed here!).

Mask semantics match the legacy trainer: `(size, size)` float32 in `{0, 1}`, 1 = surviving
parchment. Torn masks live inside the inner `[2:size-2]` box (2 px border always 0); `full` = all 1.

Families:
  - `full`          intact glyph (all ones)
  - `rect_side`     legacy axis-aligned straight cut (matches `identify_partial_glyph` presets)
  - `jagged_side`   same side/fraction but with a fibrous jagged tear edge (0.5-2.5 px)
  - `slanted_side`  jagged edge rotated by up to +-25 degrees
  - `corner`        one corner torn away (jagged)
  - `diagonal`      diagonal half-plane loss keeping 40-75 % of the box
  - `hole`          1-2 jagged wormholes punched through the glyph
  - `split_band`    a jagged crack band (3-8 px) through the glyph
"""

from __future__ import annotations

import numpy as np

GLYPH_MASK_FAMILIES: tuple[str, ...] = (
    "full",
    "rect_side",
    "jagged_side",
    "slanted_side",
    "corner",
    "diagonal",
    "hole",
    "split_band",
)
DEFAULT_FAMILY_PROBS: dict[str, float] = {
    "full": 0.20,
    "rect_side": 0.24,
    "jagged_side": 0.20,
    "slanted_side": 0.12,
    "corner": 0.08,
    "diagonal": 0.06,
    "hole": 0.05,
    "split_band": 0.05,
}
_SIDE_PROBS = (("top", 0.35), ("bottom", 0.35), ("left", 0.15), ("right", 0.15))


def _jag_1d(n: int, rng: np.random.Generator, amp: float) -> np.ndarray:
    """Smooth-ish jagged 1D edge offset profile: low-freq cosines + per-sample fibre jitter."""
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    acc = np.zeros(n, dtype=np.float32)
    for k in range(3):
        f = float(rng.uniform(0.6, 3.0)) * (1.0 + k)
        acc += (1.0 / (1 + k)) * np.cos(2 * np.pi * f * t + float(rng.uniform(0, 2 * np.pi))).astype(np.float32)
    acc /= 1.83
    jitter = rng.normal(0.0, 0.45, size=n).astype(np.float32)
    return (amp * (0.7 * acc + 0.3 * jitter)).astype(np.float32)


def _pick_side(rng: np.random.Generator) -> str:
    names = [s for s, _ in _SIDE_PROBS]
    p = np.array([w for _, w in _SIDE_PROBS], dtype=np.float64)
    return str(rng.choice(names, p=p / p.sum()))


def _inner(size: int) -> np.ndarray:
    m = np.zeros((size, size), dtype=bool)
    m[2 : size - 2, 2 : size - 2] = True
    return m


def _side_keep(size: int, side: str, frac: float, rng: np.random.Generator, *, jag_amp: float, angle_deg: float) -> np.ndarray:
    """Keep region on `side` covering ~`frac` of the inner box, bounded by a jagged (slanted) edge."""
    inner = size - 4
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2.0
    k = max(6.0, inner * frac)
    # Signed coordinate measured INTO the glyph from the surviving side
    if side == "top":
        d, t = yy - 2.0, xx
    elif side == "bottom":
        d, t = (size - 3.0) - yy, xx
    elif side == "left":
        d, t = xx - 2.0, yy
    else:
        d, t = (size - 3.0) - xx, yy
    slope = float(np.tan(np.deg2rad(angle_deg)))
    edge = k + slope * (t - c)
    if jag_amp > 0:
        prof = _jag_1d(size, rng, jag_amp)
        edge = edge + prof[np.clip(t.astype(np.int32), 0, size - 1)]
    return d < edge


def _ellipse_jag(size: int, cx: float, cy: float, rx: float, ry: float, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    ang = np.arctan2(yy - cy, xx - cx)
    n = 64
    prof = 1.0 + 0.22 * _jag_1d(n, rng, 1.0)
    idx = np.clip(((ang + np.pi) / (2 * np.pi) * (n - 1)).astype(np.int32), 0, n - 1)
    r = np.sqrt(((xx - cx) / max(1.0, rx)) ** 2 + ((yy - cy) / max(1.0, ry)) ** 2)
    return r < prof[idx]


def _edge_attenuation(keep: np.ndarray, inner: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """1-2 px ink fade along the TEAR boundary (not the 2 px glyph box border)."""
    torn = inner & (~keep)
    att = np.ones(keep.shape, dtype=np.float32)
    if not torn.any():
        return att
    def _shift_any(m: np.ndarray) -> np.ndarray:
        out = np.zeros_like(m)
        out[1:, :] |= m[:-1, :]
        out[:-1, :] |= m[1:, :]
        out[:, 1:] |= m[:, :-1]
        out[:, :-1] |= m[:, 1:]
        return out
    ring1 = _shift_any(torn) & keep
    ring2 = _shift_any(torn | ring1) & keep & (~ring1)
    att[ring1] = float(rng.uniform(0.40, 0.75))
    att[ring2] = float(rng.uniform(0.85, 0.95))
    return att


def sample_glyph_tear_mask(
    rng: np.random.Generator,
    size: int = 32,
    *,
    family: str | None = None,
    side: str | None = None,
    frac: float | None = None,
    family_probs: dict[str, float] | None = None,
    min_survival: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Sample a realistic torn-glyph surviving mask.

    Returns `(mask_f32, edge_attenuation_f32, meta)`. `edge_attenuation` multiplies the ink channel
    (1.0 everywhere except a 1-2 px fade along jagged tear edges; always 1.0 for `full`/`rect_side`).
    """
    probs = family_probs or DEFAULT_FAMILY_PROBS
    if family is None:
        names = [f for f in GLYPH_MASK_FAMILIES if probs.get(f, 0.0) > 0]
        p = np.array([probs[f] for f in names], dtype=np.float64)
        family = str(rng.choice(names, p=p / p.sum()))
    if family not in GLYPH_MASK_FAMILIES:
        raise ValueError(f"Unknown glyph mask family `{family}`")

    inner = _inner(size)
    ones = np.ones((size, size), dtype=np.float32)
    if family == "full":
        return ones, ones.copy(), {"family": "full", "survival": 1.0}

    meta: dict = {"family": family}
    keep = inner.copy()
    for _attempt in range(8):
        if family in ("rect_side", "jagged_side", "slanted_side"):
            sd = side or _pick_side(rng)
            fr = float(frac if frac is not None else rng.uniform(0.42, 0.72))
            jag = 0.0 if family == "rect_side" else float(rng.uniform(0.5, 2.5))
            ang = float(rng.uniform(-25.0, 25.0)) if family == "slanted_side" else 0.0
            keep = inner & _side_keep(size, sd, fr, rng, jag_amp=jag, angle_deg=ang)
            meta.update({"side": sd, "frac": round(fr, 3), "jag_px": round(jag, 2), "angle_deg": round(ang, 1)})
        elif family == "corner":
            ci = int(rng.integers(0, 4))
            cx = 2.0 if ci in (0, 3) else size - 3.0
            cy = 2.0 if ci in (0, 1) else size - 3.0
            l1 = float(rng.uniform(0.35, 0.80)) * (size - 4)
            l2 = float(rng.uniform(0.35, 0.80)) * (size - 4)
            yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
            s = np.abs(xx - cx) / l1 + np.abs(yy - cy) / l2
            prof = _jag_1d(size, rng, float(rng.uniform(0.04, 0.10)))
            lost = s < 1.0 + prof[np.clip(xx.astype(np.int32), 0, size - 1)]
            keep = inner & (~lost)
            meta.update({"corner": ci, "legs": [round(l1, 1), round(l2, 1)]})
        elif family == "diagonal":
            keep_f = float(rng.uniform(0.40, 0.75))
            ang = float(rng.uniform(30.0, 60.0)) + 90.0 * int(rng.integers(0, 4))
            nx, ny = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
            yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
            c = (size - 1) / 2.0
            proj = (xx - c) * nx + (yy - c) * ny
            tcoord = -(xx - c) * ny + (yy - c) * nx
            vals = np.sort(proj[inner])
            thr = float(vals[int(np.clip(keep_f * (vals.size - 1), 0, vals.size - 1))])
            prof = _jag_1d(2 * size, rng, float(rng.uniform(0.5, 2.0)))
            jag = prof[np.clip((tcoord + size).astype(np.int32), 0, 2 * size - 1)]
            keep = inner & (proj + jag < thr)
            meta.update({"angle_deg": round(ang, 1), "keep_target": round(keep_f, 3)})
        elif family == "hole":
            lost = np.zeros((size, size), dtype=bool)
            n_h = int(rng.integers(1, 3))
            for _ in range(n_h):
                r = float(rng.uniform(0.10, 0.25)) * size
                lost |= _ellipse_jag(
                    size,
                    float(rng.uniform(0.25, 0.75)) * size,
                    float(rng.uniform(0.25, 0.75)) * size,
                    r,
                    r * float(rng.uniform(0.6, 1.4)),
                    rng,
                )
            keep = inner & (~lost)
            meta.update({"n_holes": n_h})
        else:  # split_band
            horiz = bool(rng.random() < 0.6)
            gap = float(rng.uniform(3.0, 8.0))
            pos = float(rng.uniform(0.3, 0.7)) * size
            yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
            along, across = (xx, yy) if horiz else (yy, xx)
            slope = float(np.tan(np.deg2rad(rng.uniform(-15.0, 15.0))))
            center = pos + slope * (along - size / 2.0) + _jag_1d(size, rng, 1.2)[np.clip(along.astype(np.int32), 0, size - 1)]
            lost = np.abs(across - center) < gap / 2.0
            keep = inner & (~lost)
            meta.update({"orient": "h" if horiz else "v", "gap_px": round(gap, 1)})

        surv = float(keep.sum()) / float(inner.sum())
        if surv >= min_survival and surv < 0.995:
            break
    else:
        # Fallback: legacy rectangle (always valid)
        family = "rect_side"
        sd = side or _pick_side(rng)
        keep = inner & _side_keep(size, sd, 0.55, rng, jag_amp=0.0, angle_deg=0.0)
        meta = {"family": "rect_side", "side": sd, "frac": 0.55, "fallback": True}

    mask = keep.astype(np.float32)
    meta["survival"] = round(float(keep.sum()) / float(inner.sum()), 4)
    if family == "rect_side" or rng.random() > 0.7:
        att = ones.copy()
    else:
        att = _edge_attenuation(keep, inner, rng)
    return mask, att, meta
