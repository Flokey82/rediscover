"""Fast deterministic procedural noise & spatial sampling utilities (pure NumPy + OpenCV)."""

from __future__ import annotations

import cv2
import numpy as np


def fbm2d(
    height: int,
    width: int,
    rng: np.random.Generator,
    *,
    base_grid: int = 4,
    octaves: int = 4,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
    anisotropy: tuple[float, float] = (1.0, 1.0),
) -> np.ndarray:
    """Generate smooth C^1 multi-octave 2D fractal Brownian motion normalized to [0, 1].

    Uses coarse random value lattices upsampled with bicubic interpolation so a
    1500x1200 field runs in a few milliseconds without external dependencies.
    `anisotropy=(ay, ax)` stretches correlation along y or x (e.g. horizontal fibers
    when `ax < ay` or directional abrasion swipes).
    """
    h = max(2, int(height))
    w = max(2, int(width))
    # Cap internal synthesis grid to <= 1200px max dim for blazing speed on 4K-5K archival scans
    scale = min(1.0, 1200.0 / float(max(h, w)))
    wh = max(2, int(round(h * scale))) if scale < 1.0 else h
    ww = max(2, int(round(w * scale))) if scale < 1.0 else w
    ay, ax = float(anisotropy[0]), float(anisotropy[1])
    aspect = ww / float(wh)

    acc = np.zeros((wh, ww), dtype=np.float32)
    amp = 1.0
    amp_sum = 0.0
    freq = float(max(2, base_grid))

    for _ in range(max(1, int(octaves))):
        gh = max(2, min(wh, int(round(freq * ay))))
        gw = max(2, min(ww, int(round(freq * aspect * ax))))
        grid = rng.random((gh + 2, gw + 2), dtype=np.float32)
        up = cv2.resize(grid, (ww + 4, wh + 4), interpolation=cv2.INTER_CUBIC)[2 : wh + 2, 2 : ww + 2]
        acc += amp * up
        amp_sum += amp
        amp *= persistence
        freq *= lacunarity

    acc /= max(amp_sum, 1e-6)
    lo = float(acc.min())
    hi = float(acc.max())
    if hi - lo < 1e-6:
        out = np.full((wh, ww), 0.5, dtype=np.float32)
    else:
        out = np.clip((acc - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    if scale < 1.0:
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    return out.astype(np.float32)


def smoothstep(x: np.ndarray, edge0: float, edge1: float) -> np.ndarray:
    """Hermite smoothstep transition from 0 (<= edge0) to 1 (>= edge1)."""
    denom = max(1e-6, float(edge1 - edge0))
    t = np.clip((x - float(edge0)) / denom, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def clustered_points(
    height: int,
    width: int,
    rng: np.random.Generator,
    *,
    n_clusters: int = 6,
    points_per_cluster: tuple[int, int] = (4, 16),
    spread_frac: float = 0.08,
) -> list[tuple[float, float]]:
    """Sample Poisson-cluster (Neyman-Scott) 2D points for realistic foxing & mold colonies."""
    pts: list[tuple[float, float]] = []
    min_dim = float(min(height, width))
    sigma = max(4.0, spread_frac * min_dim)
    lo, hi = points_per_cluster
    for _ in range(max(1, n_clusters)):
        cy = float(rng.uniform(0.0, height))
        cx = float(rng.uniform(0.0, width))
        k = int(rng.integers(lo, hi + 1))
        ys = np.clip(rng.normal(cy, sigma, size=k), 0.0, height - 1.0)
        xs = np.clip(rng.normal(cx, sigma, size=k), 0.0, width - 1.0)
        for y, x in zip(ys, xs):
            pts.append((float(x), float(y)))
    return pts


def fractal_polyline(
    p0: tuple[float, float],
    p1: tuple[float, float],
    rng: np.random.Generator,
    *,
    depth: int = 5,
    roughness: float = 0.16,
    decay: float = 0.58,
) -> np.ndarray:
    """Midpoint-displacement fractal jagged polyline between two points (for paper tears)."""
    pts = [np.array(p0, dtype=np.float32), np.array(p1, dtype=np.float32)]
    scale = roughness
    for _ in range(max(1, depth)):
        new_pts = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            mid = 0.5 * (a + b)
            vec = b - a
            seg_len = float(np.hypot(vec[0], vec[1]))
            if seg_len > 1e-3:
                normal = np.array([-vec[1], vec[0]], dtype=np.float32) / seg_len
                disp = float(rng.normal(0.0, scale * seg_len))
                mid = mid + normal * disp
            new_pts.append(mid)
            new_pts.append(b)
        pts = new_pts
        scale *= decay
    return np.stack(pts, axis=0)


def smooth_noise_1d(n: int, rng: np.random.Generator, *, n_waves: tuple[float, float] = (1.0, 6.0), n_terms: int = 4) -> np.ndarray:
    """Smooth zero-mean 1D noise in roughly [-1, 1] built from a few random-phase cosines."""
    t = np.linspace(0.0, 1.0, max(2, int(n)), dtype=np.float32)
    acc = np.zeros_like(t)
    amp_sum = 0.0
    for k in range(max(1, n_terms)):
        f = float(rng.uniform(*n_waves)) * (1.0 + 0.6 * k)
        a = 1.0 / (1.0 + k)
        acc += a * np.cos(2.0 * np.pi * f * t + float(rng.uniform(0.0, 2.0 * np.pi))).astype(np.float32)
        amp_sum += a
    return (acc / max(amp_sum, 1e-6)).astype(np.float32)


def tear_path(
    p0: tuple[float, float] | np.ndarray,
    p1: tuple[float, float] | np.ndarray,
    rng: np.random.Generator,
    *,
    meander_px: float | None = None,
    meander_waves: tuple[float, float] = (0.6, 2.4),
    rough_px: float | None = None,
    teeth_px: tuple[float, float] = (0.4, 2.2),
    straightness: float = 0.0,
    pin_ends: bool = True,
    max_seg_px: float = 3.0,
) -> np.ndarray:
    """Physically varied jagged tear polyline from `p0` to `p1` with three scales of variation.

    - Low-frequency **meander** (`meander_px`, absolute amplitude; default 4% of chord length):
      the tear wanders as paper fibres resist the pull.
    - Mid-frequency **jaggedness** via midpoint displacement (`rough_px`, default 1.5% of chord).
    - High-frequency **fibre teeth** (`teeth_px` sigma range, with sparse larger spikes).
    `straightness=1.0` collapses all three (knife / scissor cut).
    Returns a dense `(N, 2)` float32 polyline whose points are spaced <= ~`max_seg_px`.
    """
    a = np.asarray(p0, dtype=np.float32).reshape(2)
    b = np.asarray(p1, dtype=np.float32).reshape(2)
    vec = b - a
    length = float(np.hypot(vec[0], vec[1]))
    if length < 1.0:
        return np.stack([a, b], axis=0)
    tdir = vec / length
    nrm = np.array([-tdir[1], tdir[0]], dtype=np.float32)
    s = float(np.clip(1.0 - straightness, 0.0, 1.0))

    depth = int(np.clip(np.ceil(np.log2(max(2.0, length / max(0.5, max_seg_px)))), 2, 11))
    m_px = (0.04 * length) if meander_px is None else float(meander_px)
    r_px = (0.015 * length) if rough_px is None else float(rough_px)

    # Mid-frequency jaggedness (midpoint displacement expressed in absolute px)
    pts = fractal_polyline(tuple(a), tuple(b), rng, depth=depth, roughness=(r_px * s) / length, decay=0.62)
    t = np.clip(((pts - a) @ tdir) / length, 0.0, 1.0)

    # Low-frequency meander
    w1 = float(rng.uniform(*meander_waves))
    w2 = w1 * float(rng.uniform(1.8, 3.4))
    ph1, ph2 = float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(0, 2 * np.pi))
    mean = 0.72 * np.sin(2 * np.pi * w1 * t + ph1) + 0.28 * np.sin(2 * np.pi * w2 * t + ph2)
    if pin_ends:
        mean = mean * np.sqrt(np.clip(np.sin(np.pi * t), 0.0, 1.0))
    offs = mean.astype(np.float32) * m_px * s

    # High-frequency fibre teeth (+ ~4% sparse larger spikes)
    sig = float(rng.uniform(*teeth_px)) * s
    teeth = rng.normal(0.0, sig, size=len(pts)).astype(np.float32) if sig > 0 else np.zeros(len(pts), np.float32)
    if sig > 0:
        spikes = rng.random(len(pts)) < 0.04
        teeth[spikes] *= float(rng.uniform(1.8, 3.2))
    if pin_ends:
        teeth[0] = 0.0
        teeth[-1] = 0.0
    out = pts + nrm[None, :] * (offs + teeth)[:, None]
    return out.astype(np.float32)


def concat_paths(*paths: np.ndarray) -> np.ndarray:
    """Concatenate polylines, dropping duplicated junction points."""
    out: list[np.ndarray] = []
    for p in paths:
        arr = np.asarray(p, dtype=np.float32).reshape(-1, 2)
        if arr.size == 0:
            continue
        if out and float(np.hypot(*(out[-1][-1] - arr[0]))) < 0.5:
            arr = arr[1:]
        out.append(arr)
    return np.concatenate(out, axis=0) if out else np.zeros((0, 2), np.float32)
