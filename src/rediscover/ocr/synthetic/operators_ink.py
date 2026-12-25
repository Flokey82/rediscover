"""Tier-1 foreground and verso ink degradation operators operating in optical density space.

All operators preserve character existence and ground-truth alignment (zero hallucination risk):
  1. Local & global ink washout / abrasion (`apply_ink_washout`)
  2. Grayscale stroke-boundary erosion / flaking (`apply_ink_erosion_chardeg` — DocCreator)
  3. Iron-gall corrosion & moisture haloing (`apply_iron_gall_halo`)
  4. Selective rubrication / multi-color ink (`apply_rubrication`)
  5. Anisotropic verso bleed-through (`apply_verso_bleedthrough` — DocCreator PDE)
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from rediscover.ocr.synthetic.decompose import DocumentLayers
from rediscover.ocr.synthetic.noise import fbm2d, smoothstep


# Historical pigment optical absorption ratios in BGR channel order:
# High absorption in Blue & Green + low absorption in Red => vivid Red/Vermilion ink!
PIGMENT_ABSORPTION_BGR: dict[str, tuple[float, float, float]] = {
    "vermilion_red": (1.18, 1.02, 0.10),
    "cinnabar_red": (1.10, 0.90, 0.16),
    "faded_rubric_red": (0.78, 0.62, 0.12),
    "oxidized_iron_gall": (1.12, 0.86, 0.56),
    "lapis_blue": (0.14, 0.68, 1.15),
    "verdigris_green": (0.95, 0.32, 0.92),
}


def apply_ink_washout(
    layers: DocumentLayers,
    rng: np.random.Generator,
    *,
    global_retention: tuple[float, float] = (0.55, 1.0),
    local_min_retention: float = 0.22,
    local_strength: float = 0.7,
    directional_swipe: bool = False,
    washout_mode: str = "auto",  # "auto" | "half_page" | "blotches" | "directional_swipe" | "fbm"
) -> tuple[DocumentLayers, dict]:
    """Spatially varying + half-page + localized blotch + global ink fading / abrasion.

    Models real failure modes across domains:
      - `half_page`: one side/half/corner of the manuscript heavily faded (`syriac_vatsir111`, `fmb_cb_58`)
      - `blotches`: 2-5 localized faded blotches amid crisp ink (`pgp_12259`, `vat_copt_61`)
      - `directional_swipe`: elongated rubbing/abrasion streaks
      - `fbm`: smooth multi-scale global/patchy washout (`Bodl. b 12/11`, `u_17_0686_0`)
    """
    h, w = layers.ink_density.shape[:2]
    if washout_mode == "auto":
        if directional_swipe:
            mode = str(rng.choice(["directional_swipe", "half_page", "blotches"], p=[0.45, 0.35, 0.20]))
        else:
            mode = str(rng.choice(["half_page", "blotches", "fbm"], p=[0.35, 0.38, 0.27]))
    else:
        mode = washout_mode

    # For regional modes (half_page / blotches), keep the unaffected portion crisp!
    if mode in ("half_page", "blotches"):
        g_ret = float(rng.uniform(max(0.82, global_retention[0]), min(1.0, max(0.85, global_retention[1]))))
    else:
        g_ret = float(rng.uniform(*global_retention))

    if mode == "half_page":
        # Tilted linear half-plane perturbed by multi-octave fBm (top/bottom/left/right/diagonal half faded)
        sc = min(1.0, 640.0 / float(max(h, w)))
        sh, sw = max(32, int(round(h * sc))), max(32, int(round(w * sc)))
        yy = np.linspace(-1.0, 1.0, sh, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, sw, dtype=np.float32)[None, :]
        theta = float(rng.uniform(0.0, 2.0 * np.pi))
        offset = float(rng.uniform(-0.28, 0.28))
        signed = xx * float(np.cos(theta)) + yy * float(np.sin(theta)) - offset
        wiggle = (fbm2d(sh, sw, rng, base_grid=3, octaves=3) - 0.5) * float(rng.uniform(0.35, 0.70))
        trans = float(rng.uniform(0.18, 0.42))
        fade_sm = smoothstep(signed + wiggle, -trans, trans)
        # Add subtle internal variation inside the faded half so strokes vary organically
        fade_sm = fade_sm * (0.72 + 0.38 * fbm2d(sh, sw, rng, base_grid=5, octaves=3))
        fade_zone = cv2.resize(fade_sm, (w, h), interpolation=cv2.INTER_LINEAR) if (sh != h or sw != w) else fade_sm
        fade_zone = np.clip(fade_zone, 0.0, 1.0).astype(np.float32)
    elif mode == "blotches":
        # 2-5 distinct localized faded blotches amid dark crisp text
        sc = min(1.0, 640.0 / float(max(h, w)))
        sh, sw = max(32, int(round(h * sc))), max(32, int(round(w * sc)))
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        n_b = int(rng.integers(2, 6))
        fade_sm = np.zeros((sh, sw), dtype=np.float32)
        noise = (fbm2d(sh, sw, rng, base_grid=5, octaves=3) - 0.5) * 0.65
        for _ in range(n_b):
            cx = float(rng.uniform(0.08 * sw, 0.92 * sw))
            cy = float(rng.uniform(0.08 * sh, 0.92 * sh))
            rx = float(rng.uniform(0.12, 0.34) * sw)
            ry = float(rng.uniform(0.12, 0.34) * sh)
            dist = np.sqrt(((xx - cx) / max(8.0, rx)) ** 2 + ((yy - cy) / max(8.0, ry)) ** 2) + noise
            blob = 1.0 - smoothstep(dist, 0.45, 1.08)
            fade_sm = np.maximum(fade_sm, blob * float(rng.uniform(0.65, 1.0)))
        fade_zone = cv2.resize(fade_sm, (w, h), interpolation=cv2.INTER_LINEAR) if (sh != h or sw != w) else fade_sm
    elif mode == "directional_swipe":
        aniso = (2.6, 0.55) if rng.random() < 0.5 else (0.55, 2.6)
        field = fbm2d(h, w, rng, base_grid=int(rng.integers(2, 5)), octaves=4, anisotropy=aniso)
        fade_zone = smoothstep(field, 0.30, 0.78)
    else:
        field = fbm2d(h, w, rng, base_grid=int(rng.integers(2, 5)), octaves=4)
        fade_zone = smoothstep(field, 0.25, 0.78)

    local_ret = 1.0 - float(np.clip(local_strength, 0.0, 1.0)) * (1.0 - local_min_retention) * fade_zone
    retention = np.clip(g_ret * local_ret, max(0.14, local_min_retention * 0.75), 1.0).astype(np.float32)

    layers.ink_density = layers.ink_density * retention[:, :, None]
    # Slightly warm/oxidize severely faded strokes (iron-gall turns tan as it fades)
    fade_amt = np.clip(1.0 - retention, 0.0, 1.0)
    if float(fade_amt.mean()) > 0.10:
        ox = np.array([1.06, 0.94, 0.78], dtype=np.float32)[None, None, :]
        layers.ink_density = layers.ink_density * (1.0 + 0.35 * fade_amt[:, :, None] * (ox - 1.0))

    return layers, {
        "op": "ink_washout",
        "washout_mode": mode,
        "global_retention": round(g_ret, 3),
        "mean_retention": round(float(retention.mean()), 3),
        "min_retention": round(float(retention.min()), 3),
        "faded_area_frac": round(float((retention < 0.55).mean()), 3),
    }


def apply_ink_erosion_chardeg(
    layers: DocumentLayers,
    rng: np.random.Generator,
    *,
    strength: float = 0.45,
    speckle_prob: float = 0.25,
) -> tuple[DocumentLayers, dict]:
    """DocCreator-inspired grayscale stroke-boundary flaking & ink chipping."""
    h, w = layers.ink_alpha.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    grad = cv2.morphologyEx(layers.ink_alpha, cv2.MORPH_GRADIENT, k)
    grad_norm = grad / max(float(grad.max()), 1e-4)

    # High-frequency chipping noise along stroke boundaries
    chip_noise = fbm2d(h, w, rng, base_grid=max(16, min(h, w) // 18), octaves=3)
    chip_mask = smoothstep(chip_noise, 0.48, 0.78) * grad_norm
    keep = np.clip(1.0 - float(np.clip(strength, 0.0, 0.85)) * chip_mask, 0.20, 1.0).astype(np.float32)
    layers.ink_density = layers.ink_density * keep[:, :, None]

    added_specks = False
    if rng.random() < speckle_prob:
        # Tiny stray ink specks scattered strictly near existing strokes (dilated halo)
        halo = cv2.dilate((layers.ink_alpha > 0.25).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        halo_ring = (halo > 0) & (layers.ink_alpha < 0.15)
        speck_field = rng.random((h, w), dtype=np.float32)
        specks = (speck_field > 0.9965) & halo_ring
        if int(specks.sum()) > 0:
            speck_map = cv2.GaussianBlur(specks.astype(np.float32), (3, 3), sigmaX=0.7)
            ink_color = np.array([0.85, 0.72, 0.58], dtype=np.float32)
            layers.extra_density += speck_map[:, :, None] * ink_color[None, None, :] * 0.65
            added_specks = True

    return layers, {
        "op": "ink_erosion_chardeg",
        "strength": round(float(strength), 3),
        "added_specks": added_specks,
    }


def apply_iron_gall_halo(
    layers: DocumentLayers,
    rng: np.random.Generator,
    *,
    moisture_mask: np.ndarray | None = None,
    halo_strength: float = 0.35,
    radius_px: float = 2.2,
) -> tuple[DocumentLayers, dict]:
    """Acidic iron-gall ink migration / moisture feathering creating warm-brown halos around strokes."""
    h, w = layers.ink_density.shape[:2]
    scalar_ink = layers.ink_density.mean(axis=2)
    sigma_x = float(max(0.8, radius_px * rng.uniform(0.85, 1.35)))
    sigma_y = float(max(0.8, radius_px * rng.uniform(0.75, 1.15)))
    diffused = cv2.GaussianBlur(scalar_ink, (0, 0), sigmaX=sigma_x, sigmaY=sigma_y)

    if moisture_mask is not None and moisture_mask.shape == (h, w):
        gate = np.clip(0.25 + 0.95 * moisture_mask, 0.0, 1.0).astype(np.float32)
    else:
        gate = smoothstep(fbm2d(h, w, rng, base_grid=3, octaves=3), 0.35, 0.75)

    ox_bgr = np.array(PIGMENT_ABSORPTION_BGR["oxidized_iron_gall"], dtype=np.float32)
    halo = np.maximum(0.0, diffused - 0.55 * scalar_ink) * gate * float(halo_strength)
    layers.extra_density += halo[:, :, None] * ox_bgr[None, None, :]

    return layers, {
        "op": "iron_gall_halo",
        "halo_strength": round(float(halo_strength), 3),
        "sigma": [round(sigma_x, 2), round(sigma_y, 2)],
    }


def apply_rubrication(
    layers: DocumentLayers,
    rng: np.random.Generator,
    *,
    line_polygons: Sequence[np.ndarray] | None = None,
    n_lines_range: tuple[int, int] = (1, 3),
    pigment: str | None = None,
    partial_line_prob: float = 0.45,
    fade_factor: tuple[float, float] = (0.55, 1.05),
) -> tuple[DocumentLayers, dict]:
    """Recolor occasional headings, initials, or phrases into cinnabar/vermilion red (or blue/green).

    Directly addresses OCR_ROADMAP.md §5.3d #2: prevents red rubricated headings from vanishing
    under red-channel / luminance enhancement (`csg_751_p160`, `wellcome_ms_ar_*`, `vat_slav_5`).
    """
    h, w = layers.ink_density.shape[:2]
    pig_name = pigment or str(
        rng.choice(
            ["vermilion_red", "cinnabar_red", "faded_rubric_red", "lapis_blue"],
            p=[0.42, 0.30, 0.20, 0.08],
        )
    )
    abs_bgr = np.array(PIGMENT_ABSORPTION_BGR.get(pig_name, PIGMENT_ABSORPTION_BGR["vermilion_red"]), dtype=np.float32)

    region_mask = np.zeros((h, w), dtype=np.float32)
    selected_count = 0

    if line_polygons and len(line_polygons) > 0:
        lo, hi = n_lines_range
        k = min(len(line_polygons), int(rng.integers(lo, hi + 1)))
        # Prefer shorter lines (headings/rubrics/titles) over long mid-page prose lines
        widths = np.array(
            [float(np.asarray(p)[:, 0].max() - np.asarray(p)[:, 0].min()) if len(p) >= 3 else 1e6 for p in line_polygons],
            dtype=np.float32,
        )
        inv_w = 1.0 / np.maximum(widths, 20.0)
        probs = inv_w / float(inv_w.sum())
        idxs = rng.choice(len(line_polygons), size=k, replace=False, p=probs)
        for idx in idxs:
            poly = np.asarray(line_polygons[int(idx)], dtype=np.int32)
            if poly.ndim != 2 or len(poly) < 3:
                continue
            tmp = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(tmp, [poly], 255)
            # Only apply leading-word partial rubrication on long lines when partial_line_prob triggers
            if rng.random() < min(partial_line_prob, 0.25):
                xs = poly[:, 0]
                x0, x1 = int(xs.min()), int(xs.max())
                span = max(8, x1 - x0)
                frac = float(rng.uniform(0.16, 0.34))
                if rng.random() < 0.5:
                    tmp[:, int(x0 + span * frac) :] = 0
                else:
                    tmp[:, : int(x1 - span * frac)] = 0
            region_mask = np.maximum(region_mask, (tmp > 0).astype(np.float32))
            selected_count += 1
    else:
        # Line-crop or polygon-less fallback: recolor 1 horizontal band or full line crop
        if h <= 160:
            region_mask[:, :] = 1.0
            selected_count = 1
        else:
            band_h = max(24, int(h * rng.uniform(0.06, 0.14)))
            y0 = int(rng.integers(0, max(1, h - band_h)))
            region_mask[y0 : y0 + band_h, :] = 1.0
            selected_count = 1

    if float(region_mask.max()) < 0.1:
        return layers, {"op": "rubrication", "skipped": True}

    region_mask = cv2.GaussianBlur(region_mask, (5, 5), sigmaX=1.2)
    fade = float(rng.uniform(*fade_factor))
    # Preserve per-pixel stroke density profile while shifting its spectral absorption to the pigment
    scalar_d = layers.ink_density.mean(axis=2, keepdims=True)
    # Boost slightly if original ink was weak, then apply chosen rubric fade
    target_d = scalar_d * abs_bgr[None, None, :] * fade
    m3 = region_mask[:, :, None]
    layers.ink_density = (1.0 - m3) * layers.ink_density + m3 * target_d

    return layers, {
        "op": "rubrication",
        "pigment": pig_name,
        "selected_regions": selected_count,
        "fade": round(fade, 3),
    }


def _anisotropic_diffuse_2d(
    img: np.ndarray,
    *,
    iterations: int = 6,
    lam: float = 0.20,
    kappa: float = 0.18,
    horiz_bias: float = 1.4,
) -> np.ndarray:
    """DocCreator-style Perona-Malik / fiber-anisotropic diffusion of verso ink density."""
    u = img.astype(np.float32, copy=True)
    inv_k2 = 1.0 / max(1e-5, kappa * kappa)
    for _ in range(max(1, int(iterations))):
        # Directional differences (N, S, E, W)
        d_n = np.roll(u, 1, axis=0) - u
        d_s = np.roll(u, -1, axis=0) - u
        d_e = np.roll(u, -1, axis=1) - u
        d_w = np.roll(u, 1, axis=1) - u
        d_n[0, :] = 0.0
        d_s[-1, :] = 0.0
        d_e[:, -1] = 0.0
        d_w[:, 0] = 0.0

        c_n = np.exp(-(d_n * d_n) * inv_k2)
        c_s = np.exp(-(d_s * d_s) * inv_k2)
        c_e = np.exp(-(d_e * d_e) * inv_k2) * horiz_bias
        c_w = np.exp(-(d_w * d_w) * inv_k2) * horiz_bias

        u += lam * (c_n * d_n + c_s * d_s + c_e * d_e + c_w * d_w)
    return np.clip(u, 0.0, None)


def apply_verso_bleedthrough(
    layers: DocumentLayers,
    rng: np.random.Generator,
    *,
    donor_ink_density: np.ndarray | None = None,
    opacity_range: tuple[float, float] = (0.10, 0.28),
    diffusion_iters: tuple[int, int] = (4, 10),
    tint: str | None = None,
    sharp_core_weight: float = 0.0,
    verso_density_multiplier: float = 1.0,
    cross_writing_prob: float = 0.0,
    ink_pooling_gamma: float = 1.0,
) -> tuple[DocumentLayers, dict]:
    """Composite anisotropically diffused verso ink behind foreground strokes.

    Matches warm iron-gall bleed-through (`wellcome_gr_354`, `29_01079`), cool blue-grey
    parchment show-through (`syriac_onb_syr1/0258`), and heavy thin-rag-paper Biedermeier /
    notebook bleed-through (`wbr_biedermeier_3965511`, `wellcome_eng_recipes_b19287355`):
      - `sharp_core_weight` (> 0): dual-component iron-gall bleed with sharp dark quill-pool
        stroke cores plus wider oxidized fiber-diffused halo.
      - `verso_density_multiplier` (> 1.0): composites offset/interleaved verso passes so even
        sparse recto letters receive realistic dense reverse-side writing in interline gaps.
      - `cross_writing_prob`: optional 90-deg cross-written verso pass (classic 19c Kreuzbrief).
      - `ink_pooling_gamma` (> 1.0): concentrates soak-through in heavier downstroke pools.
    """
    h, w = layers.ink_density.shape[:2]

    if donor_ink_density is not None:
        src = donor_ink_density.mean(axis=2) if donor_ink_density.ndim == 3 else donor_ink_density.astype(np.float32)
        if src.shape != (h, w):
            src = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
    else:
        src = layers.ink_density.mean(axis=2)

    # Mirror horizontally (physical verso of a translucent leaf!) + optional vertical flip & realistic offset
    verso = cv2.flip(src, 1)
    if rng.random() < 0.25:
        verso = cv2.flip(verso, 0)
    dx = int(rng.integers(-max(6, w // 35), max(7, w // 35)))
    dy = int(rng.integers(-max(6, h // 35), max(7, h // 35)))
    mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    verso = cv2.warpAffine(verso, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    # Higher-density verso synthesis: interleave shifted/scaled passes so sparse pages get dense verso lines
    density_mult = max(1.0, float(verso_density_multiplier))
    extra_passes = 0
    if density_mult > 1.05:
        n_extra = int(round(density_mult)) - 1
        if density_mult - int(density_mult) > 0.15 and rng.random() < (density_mult - int(density_mult)):
            n_extra = max(1, n_extra + 1)
        n_extra = min(3, max(1, n_extra))
        base_v = verso.copy()
        for pi in range(n_extra):
            # Shift vertically by ~3-11% of page height (interleaves between recto/verso baselines)
            s_dy = int(rng.choice([-1, 1]) * rng.uniform(0.035, 0.115) * h)
            s_dx = int(rng.integers(-max(8, w // 14), max(9, w // 14)))
            cand = cv2.flip(base_v, 0) if (pi % 2 == 1 and rng.random() < 0.5) else base_v
            m_sh = np.float32([[1.0, 0.0, s_dx], [0.0, 1.0, s_dy]])
            shifted = cv2.warpAffine(cand, m_sh, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            # Attenuate slightly so stacked passes look natural rather than clipping
            verso = np.maximum(verso, shifted * float(rng.uniform(0.78, 0.98)))
            extra_passes += 1

    # Optional 90-degree cross-writing ("Kreuzbrief") verso pass common in 19c correspondence
    did_cross_write = False
    if cross_writing_prob > 0.0 and rng.random() < float(cross_writing_prob):
        rot_k = 1 if rng.random() < 0.5 else 3
        rot_v = cv2.resize(np.rot90(src, rot_k), (w, h), interpolation=cv2.INTER_LINEAR)
        verso = np.maximum(verso, rot_v * float(rng.uniform(0.55, 0.85)))
        did_cross_write = True

    if ink_pooling_gamma > 1.01:
        vmax = max(1e-4, float(np.percentile(verso, 99.5)))
        verso = np.power(np.clip(verso / vmax, 0.0, 1.5), float(ink_pooling_gamma)) * vmax

    iters = int(rng.integers(diffusion_iters[0], diffusion_iters[1] + 1))
    horiz_bias = float(rng.uniform(1.1, 1.7)) if rng.random() < 0.7 else float(rng.uniform(0.65, 0.95))
    # Run diffusion at <= 960px for fast execution (~10 ms) then upsample smoothly
    sc = min(1.0, 960.0 / float(max(h, w)))
    if sc < 1.0:
        v_sm = cv2.resize(verso, (max(32, int(w * sc)), max(32, int(h * sc))), interpolation=cv2.INTER_AREA)
        v_sm = _anisotropic_diffuse_2d(v_sm, iterations=iters, horiz_bias=horiz_bias)
        verso_diff = cv2.resize(v_sm, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        verso_diff = _anisotropic_diffuse_2d(verso, iterations=iters, horiz_bias=horiz_bias)

    # Extra optical fiber-scattering blur so donor ink reads as true translucent show-through
    soft_sigma = float(rng.uniform(1.1, 2.2)) * (min(h, w) / 900.0)
    verso_halo = cv2.GaussianBlur(verso_diff, (0, 0), sigmaX=max(0.8, soft_sigma))

    # Dual-component physics: blend crisp iron-gall soak-through stroke core + wider halo
    core_w = float(np.clip(sharp_core_weight, 0.0, 0.85))
    if core_w > 0.01:
        core_sigma = max(0.4, 0.55 * (min(h, w) / 900.0))
        verso_core = cv2.GaussianBlur(verso, (0, 0), sigmaX=core_sigma)
        # Emphasize denser quill-pool strokes in the sharp core
        c_max = max(1e-4, float(np.percentile(verso_core, 99.5)))
        verso_core = np.power(np.clip(verso_core / c_max, 0.0, 1.3), 1.18) * c_max
        verso_combined = (1.0 - core_w) * verso_halo + core_w * verso_core
    else:
        verso_combined = verso_halo

    # Spatially vary bleed intensity & keep strictly inside the document leaf (never on museum mats!)
    porosity = 0.55 + 0.65 * fbm2d(h, w, rng, base_grid=3, octaves=3)
    opacity = float(rng.uniform(*opacity_range))
    ek = max(5, int(min(h, w) * 0.012) | 1)
    inner_doc = cv2.erode(layers.parchment_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ek, ek)))
    doc_gate = cv2.GaussianBlur((inner_doc > 0).astype(np.float32), (9, 9), sigmaX=2.5)
    verso_map = verso_combined * porosity * opacity * doc_gate

    tint_name = tint or str(rng.choice(["warm_brown", "blue_grey", "neutral_grey"], p=[0.55, 0.25, 0.20]))
    if tint_name == "blue_grey":
        tint_bgr = np.array([0.78, 0.88, 1.05], dtype=np.float32)  # absorbs red slightly -> cool blue-grey
    elif tint_name == "warm_brown":
        tint_bgr = np.array([1.15, 0.88, 0.62], dtype=np.float32)  # absorbs blue -> warm brownish
    else:
        tint_bgr = np.array([0.92, 0.92, 0.92], dtype=np.float32)

    layers.extra_density += verso_map[:, :, None] * tint_bgr[None, None, :]

    return layers, {
        "op": "verso_bleedthrough",
        "opacity": round(opacity, 3),
        "diffusion_iters": iters,
        "tint": tint_name,
        "sharp_core_weight": round(core_w, 3),
        "verso_density_multiplier": round(density_mult, 2),
        "extra_verso_passes": extra_passes,
        "cross_written": did_cross_write,
        "used_external_donor": donor_ink_density is not None,
    }
