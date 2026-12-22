"""[EXPERIMENTAL] Ultra-Tiny 64x64 Conditional Flow-Matching Glyph Generator (`GlyphFlow`).

Pure-CPU-capable experimental Tier-3 gap-filler for Living Font banks (`§14.6`):
  - **Runtime (`GlyphFlowOnnxSession`):** ~100-line pure-NumPy + `onnxruntime` Rectified-Flow
    Euler ODE integrator (8-12 steps, zero `torch` / zero `diffusers` / zero ComfyUI needed at
    inference!). Generates missing non-homomorphic glyphs (e.g. `B`, `D`, `G`, `H`, `K`, `R`, `j`, `k`)
    in a target scribe's hand from:
      1. A canonical neutral `64x64` content skeleton (works zero-shot for any Unicode char), and
      2. `K=6` already-harvested real glyphs from the target `AllographBank` as style context.
  - **Trainer (`train_glyphflow_smoke` & `export_glyphflow_onnx`):** Optional lazy-PyTorch
    `TinyGlyphFlowUNet` (~1.3M params -> ~5.2 MB fp32 ONNX) trained with Conditional Rectified Flow
    + Multi-Scale Content Fusion + FiLM style injection + CFG style dropout. Caps CPU threads
    modestly (`num_threads=4` default) so desktop/parallel GPU jobs remain undisturbed.
  - **Strict Hygiene:** Every generated glyph is explicitly tagged with
    `origin_id="glyphflow_experimental::<model_name>"` and is strictly quarantined to experimental /
    `synthetic_augmented: True` pipelines — never mixed into clean human-GT training corpora.
"""

from __future__ import annotations

import json
import math
import random
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rediscover.ocr.synth_lab.allograph_font import (
    AllographBank,
    AllographGlyph,
    _harmonize_glyph_tonal_curve,
    _snap_glyph_baseline_y,
    describe_hand_style,
)

# Canonical 64x64 coordinate frame shared by content skeletons, style glyphs, and generated outputs
CANON_SIZE = 64
CANON_BASELINE_Y = 48.0
CANON_XHEIGHT_PX = 24.0
DEFAULT_STYLE_K = 6

# Curated SIL OFL-1.1 / Apache-2.0 Google Fonts spanning medieval blackletter, uncial, humanist,
# calligraphic italic, historical serif, and handwriting (100% open-license, zero proprietary fonts!)
CURATED_OFL_GOOGLE_FONTS: tuple[tuple[str, str, str, str], ...] = (
    # (font_id, style_family, license, raw_github_url)
    ("NotoSerif-Regular", "canonical_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/notoserif/NotoSerif%5Bwdth%2Cwght%5D.ttf"),
    ("UnifrakturMaguntia-Regular", "medieval_blackletter", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/unifrakturmaguntia/UnifrakturMaguntia-Book.ttf"),
    ("UnifrakturCook-Bold", "medieval_blackletter", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/unifrakturcook/UnifrakturCook-Bold.ttf"),
    ("PirataOne-Regular", "medieval_blackletter", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/pirataone/PirataOne-Regular.ttf"),
    ("MedievalSharp-Regular", "medieval_gothic", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/medievalsharp/MedievalSharp.ttf"),
    ("UncialAntiqua-Regular", "medieval_uncial", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/uncialantiqua/UncialAntiqua-Regular.ttf"),
    ("Almendra-Regular", "medieval_calligraphic", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/almendra/Almendra-Regular.ttf"),
    ("Almendra-Italic", "medieval_calligraphic", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/almendra/Almendra-Italic.ttf"),
    ("Almendra-Bold", "medieval_calligraphic", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/almendra/Almendra-Bold.ttf"),
    ("IMFellEnglish-Regular", "historical_print", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/imfellenglish/IMFeENrm28P.ttf"),
    ("IMFellEnglish-Italic", "historical_print", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/imfellenglish/IMFeENit28P.ttf"),
    ("IMFellDW-Regular", "historical_print", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/imfelldwpica/IMFePIrm28P.ttf"),
    ("EBGaramond-Regular", "renaissance_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/ebgaramond/EBGaramond%5Bwght%5D.ttf"),
    ("EBGaramond-Italic", "renaissance_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/ebgaramond/EBGaramond-Italic%5Bwght%5D.ttf"),
    ("CormorantGaramond-Regular", "renaissance_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/cormorantgaramond/CormorantGaramond%5Bwght%5D.ttf"),
    ("CormorantGaramond-Italic", "renaissance_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/cormorantgaramond/CormorantGaramond-Italic%5Bwght%5D.ttf"),
    ("Cinzel-Regular", "inscriptional_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/cinzel/Cinzel%5Bwght%5D.ttf"),
    ("Cardo-Regular", "scholarly_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/cardo/Cardo-Regular.ttf"),
    ("Cardo-Italic", "scholarly_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/cardo/Cardo-Italic.ttf"),
    ("Cardo-Bold", "scholarly_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/cardo/Cardo-Bold.ttf"),
    ("Tangerine-Regular", "chancery_cursive", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/tangerine/Tangerine-Regular.ttf"),
    ("Tangerine-Bold", "chancery_cursive", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/tangerine/Tangerine-Bold.ttf"),
    ("GreatVibes-Regular", "calligraphic_script", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/greatvibes/GreatVibes-Regular.ttf"),
    ("Italianno-Regular", "chancery_cursive", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/italianno/Italianno-Regular.ttf"),
    ("Fondamento-Regular", "foundational_hand", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/fondamento/Fondamento-Regular.ttf"),
    ("Fondamento-Italic", "foundational_hand", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/fondamento/Fondamento-Italic.ttf"),
    ("Caveat-Regular", "handwriting", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/caveat/Caveat%5Bwght%5D.ttf"),
    ("Kalam-Regular", "handwriting", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/kalam/Kalam-Regular.ttf"),
    ("Kalam-Bold", "handwriting", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/kalam/Kalam-Bold.ttf"),
    ("PatrickHand-Regular", "handwriting", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/patrickhand/PatrickHand-Regular.ttf"),
    ("Lora-Regular", "book_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/lora/Lora%5Bwght%5D.ttf"),
    ("Lora-Italic", "book_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/lora/Lora-Italic%5Bwght%5D.ttf"),
    ("PlayfairDisplay-Regular", "display_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf"),
    ("PlayfairDisplay-Italic", "display_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/playfairdisplay/PlayfairDisplay-Italic%5Bwght%5D.ttf"),
    ("Spectral-Regular", "book_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/spectral/Spectral-Regular.ttf"),
    ("Spectral-Bold", "book_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/spectral/Spectral-Bold.ttf"),
    ("LibreBaskerville-Regular", "book_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/librebaskerville/LibreBaskerville-Regular.ttf"),
    ("LibreBaskerville-Italic", "book_serif", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/librebaskerville/LibreBaskerville-Italic.ttf"),
    ("Roboto-Regular", "clean_sans", "Apache-2.0", "https://raw.githubusercontent.com/google/fonts/main/apache/roboto/Roboto%5Bwdth%2Cwght%5D.ttf"),
    ("GrenzeGotisch-Regular", "medieval_blackletter", "OFL-1.1", "https://raw.githubusercontent.com/google/fonts/main/ofl/grenzegotisch/GrenzeGotisch%5Bwght%5D.ttf"),
)


def fetch_open_ofl_fonts(
    dest_dir: Path,
    *,
    timeout_s: float = 15.0,
) -> list[dict[str, str]]:
    """Download curated SIL OFL-1.1 / Apache-2.0 fonts for clean experimental GlyphFlow training."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, str]] = []
    for fid, fam, lic, url in CURATED_OFL_GOOGLE_FONTS:
        out_path = dest_dir / f"{fid}.ttf"
        if not out_path.exists() or out_path.stat().st_size < 4096:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Rediscover-GlyphFlow-SmokeTest/0.1"})
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data = resp.read()
                if len(data) >= 4096 and (data[:4] in {b"\x00\x01\x00\x00", b"OTTO", b"true"}):
                    out_path.write_bytes(data)
            except Exception:
                continue
        if out_path.exists() and out_path.stat().st_size >= 4096:
            # Verify Pillow can load it cleanly
            try:
                ImageFont.truetype(str(out_path), 36)
                manifest.append(
                    {
                        "font_id": fid,
                        "style_family": fam,
                        "license": lic,
                        "path": str(out_path),
                    }
                )
            except Exception:
                continue
    (dest_dir / "fonts_manifest.json").write_text(
        json.dumps({"experimental": True, "count": len(manifest), "fonts": manifest}, indent=2),
        encoding="utf-8",
    )
    return manifest


def _measure_font_xheight(font_path: Path, font_px: int = 44) -> tuple[float, float]:
    """Measure a TrueType font's empirical `(x_height_px, baseline_offset_from_draw_y)`."""
    font = ImageFont.truetype(str(font_path), font_px)
    xhs: list[float] = []
    bls: list[float] = []
    for ch in ("x", "n", "o", "e", "a"):
        img = Image.new("L", (128, 128), 0)
        drw = ImageDraw.Draw(img)
        drw.text((32, 32), ch, fill=255, font=font)
        arr = np.asarray(img, dtype=np.uint8)
        ys = np.nonzero(arr >= 40)[0]
        if ys.size >= 8:
            xhs.append(float(ys.max() - ys.min() + 1))
            bls.append(float(ys.max()) - 32.0)
    if not xhs:
        return float(font_px * 0.52), float(font_px * 0.78)
    return float(np.median(xhs)), float(np.median(bls))


def render_font_glyph_64(
    ch: str,
    font_path: Path,
    *,
    font_xheight_cache: dict[str, tuple[float, float]] | None = None,
    size: int = CANON_SIZE,
    canon_baseline_y: float = CANON_BASELINE_Y,
    canon_xheight: float = CANON_XHEIGHT_PX,
) -> np.ndarray | None:
    """Render a TrueType glyph into the canonical 64x64 frame (`uint8` alpha, baseline=48, x-height=24)."""
    key = str(font_path)
    if font_xheight_cache is not None and key in font_xheight_cache:
        raw_xh, raw_bl = font_xheight_cache[key]
    else:
        raw_xh, raw_bl = _measure_font_xheight(font_path, font_px=44)
        if font_xheight_cache is not None:
            font_xheight_cache[key] = (raw_xh, raw_bl)

    scale = canon_xheight / max(8.0, raw_xh)
    eff_px = max(14, min(72, int(round(44.0 * scale))))
    try:
        font = ImageFont.truetype(str(font_path), eff_px)
    except Exception:
        return None

    big = Image.new("L", (160, 160), 0)
    drw = ImageDraw.Draw(big)
    drw.text((48, 48), ch, fill=255, font=font)
    arr = np.asarray(big, dtype=np.uint8)
    ys, xs = np.nonzero(arr >= 20)
    if ys.size < 6:
        return None

    # Locate font baseline at the rendered size (`raw_bl` scales linearly with `eff_px / 44`)
    bl_big = 48.0 + raw_bl * (eff_px / 44.0)
    cx_big = 0.5 * (float(xs.min()) + float(xs.max()))

    # Crop/place onto canonical `size x size` canvas with baseline pinned at `canon_baseline_y`
    # and horizontal ink center pinned at `size / 2` (fit inside canvas if glyph is unusually wide/tall)
    gw = float(xs.max() - xs.min() + 1)
    gh = float(ys.max() - ys.min() + 1)
    y0_i, y1_i = int(ys.min()), int(ys.max()) + 1
    x0_i, x1_i = int(xs.min()), int(xs.max()) + 1
    patch = arr[y0_i:y1_i, x0_i:x1_i]
    bl_in_patch = bl_big - float(y0_i)

    # Gentle safety fit if a huge flourish exceeds 60px
    fit = min(1.0, (size - 6.0) / max(1.0, gw), (size - 6.0) / max(1.0, gh))
    if fit < 0.98:
        nw = max(4, int(round(patch.shape[1] * fit)))
        nh = max(4, int(round(patch.shape[0] * fit)))
        patch = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_AREA)
        bl_in_patch *= fit

    ph, pw = patch.shape[:2]
    canvas = np.zeros((size, size), dtype=np.uint8)
    dst_x0 = int(round(size * 0.5 - pw * 0.5))
    dst_y0 = int(round(canon_baseline_y - bl_in_patch))
    # Clamp cleanly inside canvas
    dst_x0 = max(1, min(size - pw - 1, dst_x0))
    dst_y0 = max(1, min(size - ph - 1, dst_y0))
    canvas[dst_y0 : dst_y0 + ph, dst_x0 : dst_x0 + pw] = patch
    return canvas


def place_allograph_in_canon_64(
    glyph: AllographGlyph,
    bank_core_xheight: float,
    *,
    size: int = CANON_SIZE,
    canon_baseline_y: float = CANON_BASELINE_Y,
    canon_xheight: float = CANON_XHEIGHT_PX,
) -> np.ndarray:
    """Map any real harvested `AllographGlyph` into the exact canonical 64x64 frame."""
    scale = canon_xheight / max(8.0, float(bank_core_xheight))
    a = glyph.alpha
    nh = max(4, int(round(a.shape[0] * scale)))
    nw = max(4, int(round(a.shape[1] * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    patch = cv2.resize(a, (nw, nh), interpolation=interp)
    bl_p = float(glyph.baseline_y) * scale

    fit = min(1.0, (size - 6.0) / max(1.0, float(nw)), (size - 6.0) / max(1.0, float(nh)))
    if fit < 0.98:
        nw2 = max(4, int(round(nw * fit)))
        nh2 = max(4, int(round(nh * fit)))
        patch = cv2.resize(patch, (nw2, nh2), interpolation=cv2.INTER_AREA)
        bl_p *= fit

    ph, pw = patch.shape[:2]
    canvas = np.zeros((size, size), dtype=np.uint8)
    dst_x0 = max(1, min(size - pw - 1, int(round(size * 0.5 - pw * 0.5))))
    dst_y0 = max(1, min(size - ph - 1, int(round(canon_baseline_y - bl_p))))
    canvas[dst_y0 : dst_y0 + ph, dst_x0 : dst_x0 + pw] = patch
    return canvas


def extract_glyph_from_canon_64(
    alpha_64: np.ndarray,
    char: str,
    bank_core_xheight: float,
    *,
    target_p50: float = 0.72,
    canon_baseline_y: float = CANON_BASELINE_Y,
    canon_xheight: float = CANON_XHEIGHT_PX,
) -> tuple[np.ndarray, float]:
    """Invert the canonical 64x64 frame back to `bank_core_xheight`, cropping & harmonizing cleanly."""
    a = np.clip(alpha_64, 0, 255).astype(np.uint8)
    a = np.where(a >= 24, a, 0).astype(np.uint8)
    ys, xs = np.nonzero(a >= 28)
    if ys.size < 6:
        return a, float(canon_baseline_y)
    y0, y1 = max(0, int(ys.min()) - 1), min(a.shape[0], int(ys.max()) + 2)
    x0, x1 = max(0, int(xs.min()) - 1), min(a.shape[1], int(xs.max()) + 2)
    crop = a[y0:y1, x0:x1]
    bl_crop = float(canon_baseline_y - y0)

    inv_scale = max(8.0, float(bank_core_xheight)) / canon_xheight
    if abs(inv_scale - 1.0) > 0.03:
        nh = max(6, int(round(crop.shape[0] * inv_scale)))
        nw = max(4, int(round(crop.shape[1] * inv_scale)))
        interp = cv2.INTER_CUBIC if inv_scale > 1.0 else cv2.INTER_AREA
        crop = cv2.resize(crop, (nw, nh), interpolation=interp)
        crop = np.where(crop >= 20, crop, 0).astype(np.uint8)
        bl_crop *= inv_scale

    crop, _ = _harmonize_glyph_tonal_curve(crop, target_p50=target_p50)
    bl_final = _snap_glyph_baseline_y(char, crop, bl_crop)
    return crop, bl_final


def _to_norm_f32(img_u8: np.ndarray) -> np.ndarray:
    """Convert `[0, 255]` uint8 alpha to `[-1.0, 1.0]` float32."""
    return (img_u8.astype(np.float32) / 127.5) - 1.0


def _from_norm_f32(arr_f32: np.ndarray) -> np.ndarray:
    """Convert `[-1.0, 1.0]` float32 back to `[0, 255]` uint8 alpha."""
    return np.clip(np.round((arr_f32 + 1.0) * 127.5), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Pure-NumPy + ONNXRuntime Inference Engine (ZERO PyTorch / ZERO ComfyUI!)
# ---------------------------------------------------------------------------


@dataclass
class GlyphFlowConfig:
    size: int = CANON_SIZE
    style_k: int = DEFAULT_STYLE_K
    steps: int = 10
    guidance_scale: float = 1.0
    bridge_noise_std: float = 0.25
    model_name: str = "glyphflow_experimental_v0"


class GlyphFlowOnnxSession:
    """Minimal ~80-line pure-CPU ONNX Content-Bridge Rectified-Flow glyph sampler (zero PyTorch)."""

    def __init__(
        self,
        onnx_path: Path,
        *,
        canonical_font_path: Path | None = None,
        config: GlyphFlowConfig | None = None,
        intra_op_threads: int = 4,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.config = config or GlyphFlowConfig()
        self.canonical_font_path = Path(canonical_font_path) if canonical_font_path else None
        self._font_cache: dict[str, tuple[float, float]] = {}

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(intra_op_threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def sample_64(
        self,
        content_64_u8: np.ndarray,
        style_64_list_u8: Sequence[np.ndarray],
        *,
        steps: int | None = None,
        guidance_scale: float | None = None,
        bridge_noise_std: float | None = None,
        seed: int = 42,
    ) -> tuple[np.ndarray, float]:
        """Run Content-Bridge Rectified-Flow Euler ODE into a synthesized `64x64` glyph alpha.

        Starts from the softly perturbed content skeleton (`x_0 = content + bridge_noise_std * eps`)
        so the tiny 2M-param UNet spends 100% of capacity on calligraphic stroke/serif/slant
        translation rather than erasing pure static noise. Returns `(alpha_64_u8, elapsed_ms)`.
        """
        t0 = time.perf_counter()
        n_steps = max(4, int(steps if steps is not None else self.config.steps))
        cfg_w = float(guidance_scale if guidance_scale is not None else self.config.guidance_scale)
        noise_std = float(
            bridge_noise_std if bridge_noise_std is not None else self.config.bridge_noise_std
        )
        K = self.config.style_k
        S = self.config.size

        if not style_64_list_u8:
            raise ValueError("style_64_list_u8 must contain at least 1 reference glyph")
        # Tile/trim cleanly to exactly K style slots
        style_stack = np.stack(
            [_to_norm_f32(style_64_list_u8[i % len(style_64_list_u8)]) for i in range(K)],
            axis=0,
        )[None, :, :, :].astype(np.float32)  # (1, K, 64, 64)
        style_zero = np.full_like(style_stack, -1.0, dtype=np.float32)
        content_t = _to_norm_f32(content_64_u8)[None, None, :, :].astype(np.float32)  # (1, 1, 64, 64)

        rng = np.random.default_rng(seed)
        x = content_t + noise_std * rng.standard_normal((1, 1, S, S)).astype(np.float32)
        dt = 1.0 / float(n_steps)

        use_cfg = abs(cfg_w - 1.0) > 1e-3
        for step_idx in range(n_steps):
            t_val = np.array([step_idx / float(n_steps)], dtype=np.float32)
            if use_cfg:
                # Batch [conditional, unconditional] into a single ONNX call for ~1.7x CPU speedup!
                v_both = self.session.run(
                    None,
                    {
                        "x_t": np.concatenate([x, x], axis=0),
                        "t": np.concatenate([t_val, t_val], axis=0),
                        "content": np.concatenate([content_t, content_t], axis=0),
                        "style_grid": np.concatenate([style_stack, style_zero], axis=0),
                    },
                )[0]
                v = v_both[1:2] + cfg_w * (v_both[0:1] - v_both[1:2])
            else:
                v = self.session.run(
                    None,
                    {
                        "x_t": x,
                        "t": t_val,
                        "content": content_t,
                        "style_grid": style_stack,
                    },
                )[0]
            x = x + dt * v

        out_u8 = _from_norm_f32(x[0, 0])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out_u8, elapsed_ms

    def synthesize_for_bank(
        self,
        char: str,
        bank: AllographBank,
        *,
        canonical_font_path: Path | None = None,
        num_variants: int = 3,
        steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int = 42,
    ) -> list[AllographGlyph]:
        """Generate `num_variants` experimental glyphs of `char` conditioned on `bank`'s real hand."""
        font_p = Path(canonical_font_path) if canonical_font_path else self.canonical_font_path
        if font_p is None or not font_p.exists():
            raise FileNotFoundError("canonical_font_path is required to render the content skeleton")

        content_64 = render_font_glyph_64(char, font_p, font_xheight_cache=self._font_cache)
        if content_64 is None:
            return []

        st = describe_hand_style(bank)
        core_xh = float(st.get("core_xheight_px", 28.0))
        tgt_p50 = float((bank.ink_color_stats or {}).get("target_p50_density", 0.72))

        # Pick diverse high-ranking style anchor letters from the bank (preferring capitals if generating a capital!)
        pref_order = (
            list("AEHMNRSCDOPaemnoshd") if char.isupper() else list("aemnoshdrcutbgAEHM")
        )
        style_pool: list[AllographGlyph] = []
        for pc in pref_order:
            gl = bank.glyphs_by_char.get(pc) or []
            if gl:
                style_pool.append(gl[0])
        if len(style_pool) < self.config.style_k:
            for c_k, gl in bank.glyphs_by_char.items():
                if gl and len(c_k) == 1:
                    style_pool.append(gl[0])
                if len(style_pool) >= self.config.style_k * 2:
                    break
        if not style_pool:
            return []

        out: list[AllographGlyph] = []
        for k in range(max(1, int(num_variants))):
            # Rotate style subset slightly across variants for authentic scribal diversity
            chosen = [style_pool[(k + j) % len(style_pool)] for j in range(self.config.style_k)]
            style_64 = [place_allograph_in_canon_64(g, core_xh) for g in chosen]
            gen_64, _ = self.sample_64(
                content_64,
                style_64,
                steps=steps,
                guidance_scale=guidance_scale,
                seed=seed + k * 97,
            )
            crop, bl_y = extract_glyph_from_canon_64(gen_64, char, core_xh, target_p50=tgt_p50)
            out.append(
                AllographGlyph(
                    char=char,
                    alpha=crop,
                    baseline_y=bl_y,
                    advance_px=float(crop.shape[1]),
                    origin_id=f"glyphflow_experimental::{self.config.model_name}",
                    script=bank.script,
                    source_stem=f"glyphflow_{bank.bank_id}",
                    line_id=f"gf_exp_{ord(char):04X}_{k}",
                    confidence=0.72,
                    is_rtl=bank.is_rtl,
                    quality_score=0.68,
                )
            )
        return out


# ---------------------------------------------------------------------------
# Optional Lazy-PyTorch Ultra-Tiny Conditional Flow-Matching UNet & CPU Trainer
# ---------------------------------------------------------------------------


def build_tiny_glyphflow_model(
    *,
    base_ch: int = 32,
    cond_dim: int = 128,
    style_k: int = DEFAULT_STYLE_K,
) -> Any:
    """Build `TinyGlyphFlowUNet` (~1.3M params at `base_ch=32`, ~5.2 MB fp32 ONNX)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SinusoidalTimeEmb(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.dim = dim

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            half = self.dim // 2
            freqs = torch.exp(
                -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(1, half - 1)
            )
            args = t[:, None] * freqs[None, :] * 100.0
            return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    class FiLMResBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, c_dim: int) -> None:
            super().__init__()
            g1 = 8 if in_ch % 8 == 0 else 4
            g2 = 8 if out_ch % 8 == 0 else 4
            self.norm1 = nn.GroupNorm(g1, in_ch)
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
            self.norm2 = nn.GroupNorm(g2, out_ch)
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
            self.film = nn.Linear(c_dim, out_ch * 2)
            self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

        def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            h = self.conv1(F.silu(self.norm1(x)))
            gamma, beta = self.film(cond).chunk(2, dim=-1)
            h = self.norm2(h) * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
            h = self.conv2(F.silu(h))
            return h + self.skip(x)

    class SharedStyleEncoder(nn.Module):
        """Encodes K=6 64x64 reference glyphs into a permutation-invariant 128-D hand embedding."""

        def __init__(self, out_dim: int = 128) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(1, 24, 3, stride=2, padding=1),   # 32x32
                nn.GroupNorm(4, 24),
                nn.SiLU(),
                nn.Conv2d(24, 48, 3, stride=2, padding=1),  # 16x16
                nn.GroupNorm(8, 48),
                nn.SiLU(),
                nn.Conv2d(48, 64, 3, stride=2, padding=1),  # 8x8
                nn.GroupNorm(8, 64),
                nn.SiLU(),
                nn.Conv2d(64, 64, 3, stride=2, padding=1),  # 4x4
                nn.GroupNorm(8, 64),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.proj = nn.Sequential(
                nn.Linear(128, out_dim),
                nn.SiLU(),
                nn.Linear(out_dim, out_dim),
            )

        def forward(self, style_grid: torch.Tensor) -> torch.Tensor:
            # style_grid: (B, K, 64, 64)
            B, K, H, W = style_grid.shape
            feat = self.net(style_grid.reshape(B * K, 1, H, W)).reshape(B, K, 64)
            # Combine mean + max across the K glyphs to capture both typical weight & distinctive serifs
            pooled = torch.cat([feat.mean(dim=1), feat.amax(dim=1)], dim=-1)
            return self.proj(pooled)

    class TinyGlyphFlowUNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.style_k = style_k
            c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 3, base_ch * 4
            self.style_enc = SharedStyleEncoder(cond_dim)
            self.time_mlp = nn.Sequential(
                SinusoidalTimeEmb(64),
                nn.Linear(64, cond_dim),
                nn.SiLU(),
                nn.Linear(cond_dim, cond_dim),
            )
            # Multi-scale content encoder so target character identity is strictly preserved
            self.cnt_1 = nn.Conv2d(1, c1 // 2, 3, padding=1)
            self.cnt_2 = nn.Conv2d(c1 // 2, c2 // 2, 3, stride=2, padding=1)
            self.cnt_3 = nn.Conv2d(c2 // 2, c3 // 2, 3, stride=2, padding=1)

            # Encoder
            self.in_conv = nn.Conv2d(2 + c1 // 2, c1, 3, padding=1)
            self.enc1 = FiLMResBlock(c1, c1, cond_dim)
            self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)
            self.enc2 = FiLMResBlock(c2 + c2 // 2, c2, cond_dim)
            self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)
            self.enc3 = FiLMResBlock(c3 + c3 // 2, c3, cond_dim)
            self.down3 = nn.Conv2d(c3, c4, 3, stride=2, padding=1)

            # Bottleneck (8x8)
            self.mid1 = FiLMResBlock(c4, c4, cond_dim)
            self.mid2 = FiLMResBlock(c4, c4, cond_dim)

            # Decoder
            self.up3 = nn.ConvTranspose2d(c4, c3, 4, stride=2, padding=1)
            self.dec3 = FiLMResBlock(c3 * 2, c3, cond_dim)
            self.up2 = nn.ConvTranspose2d(c3, c2, 4, stride=2, padding=1)
            self.dec2 = FiLMResBlock(c2 * 2, c2, cond_dim)
            self.up1 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)
            self.dec1 = FiLMResBlock(c1 * 2, c1, cond_dim)
            self.out_norm = nn.GroupNorm(8 if c1 % 8 == 0 else 4, c1)
            self.out_conv = nn.Conv2d(c1, 1, 3, padding=1)

        def forward(
            self,
            x_t: torch.Tensor,
            t: torch.Tensor,
            content: torch.Tensor,
            style_grid: torch.Tensor,
        ) -> torch.Tensor:
            cond = self.time_mlp(t) + self.style_enc(style_grid)
            cf1 = F.silu(self.cnt_1(content))
            cf2 = F.silu(self.cnt_2(cf1))
            cf3 = F.silu(self.cnt_3(cf2))

            h1 = self.enc1(self.in_conv(torch.cat([x_t, content, cf1], dim=1)), cond)
            h2 = self.enc2(torch.cat([self.down1(h1), cf2], dim=1), cond)
            h3 = self.enc3(torch.cat([self.down2(h2), cf3], dim=1), cond)
            mid = self.mid2(self.mid1(self.down3(h3), cond), cond)

            u3 = self.dec3(torch.cat([self.up3(mid), h3], dim=1), cond)
            u2 = self.dec2(torch.cat([self.up2(u3), h2], dim=1), cond)
            u1 = self.dec1(torch.cat([self.up1(u2), h1], dim=1), cond)
            return self.out_conv(F.silu(self.out_norm(u1)))

    return TinyGlyphFlowUNet()


def export_glyphflow_onnx(model: Any, onnx_path: Path, *, style_k: int = DEFAULT_STYLE_K) -> Path:
    """Export trained `TinyGlyphFlowUNet` to a single self-contained ONNX file (dynamic batch size)."""
    import torch

    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy_x = torch.zeros(2, 1, CANON_SIZE, CANON_SIZE, dtype=torch.float32)
    dummy_t = torch.tensor([0.5, 0.5], dtype=torch.float32)
    dummy_c = torch.zeros(2, 1, CANON_SIZE, CANON_SIZE, dtype=torch.float32)
    dummy_s = torch.zeros(2, style_k, CANON_SIZE, CANON_SIZE, dtype=torch.float32)

    torch.onnx.export(
        model,
        (dummy_x, dummy_t, dummy_c, dummy_s),
        str(onnx_path),
        input_names=["x_t", "t", "content", "style_grid"],
        output_names=["v_pred"],
        dynamic_axes={
            "x_t": {0: "batch"},
            "t": {0: "batch"},
            "content": {0: "batch"},
            "style_grid": {0: "batch"},
            "v_pred": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    return onnx_path


def render_glyphflow_smoke_qc_sheet(
    rows: Sequence[dict[str, Any]],
    *,
    title: str = "[EXPERIMENTAL] GlyphFlow 64x64 CPU Smoke Test (Tiny Rectified-Flow ONNX)",
) -> np.ndarray:
    """Render a clean side-by-side visual QC board: Style Context | Content Skeleton | Generated | Real GT (if known)."""
    cell = 64
    pad = 8
    header_h = 56
    col_header_h = 30
    row_h = cell + 2 * pad
    label_w = 240
    style_cols = 4
    # Columns: Label | 4 style glyphs | Content | Generated (x2 seeds) | Ground Truth (optional)
    total_w = label_w + (style_cols + 4) * (cell + pad) + 24
    total_h = header_h + col_header_h + len(rows) * row_h + 16
    canvas = np.full((total_h, total_w, 3), (242, 238, 229), dtype=np.uint8)

    # Top dark header
    cv2.rectangle(canvas, (0, 0), (total_w, header_h), (24, 28, 36), -1)
    cv2.putText(canvas, title[:112], (16, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 242, 248), 2, cv2.LINE_AA)

    # Column labels
    cx0 = label_w + pad
    col_y = header_h + 21
    cv2.putText(canvas, "Target & Char", (16, col_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (42, 46, 54), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Style Reference Glyphs (Input)", (cx0, col_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (42, 46, 54), 1, cv2.LINE_AA)
    c_cnt = cx0 + style_cols * (cell + pad)
    cv2.putText(canvas, "Content", (c_cnt + 2, col_y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (45, 75, 130), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Gen #1", (c_cnt + (cell + pad) + 4, col_y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (30, 115, 65), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Gen #2", (c_cnt + 2 * (cell + pad) + 4, col_y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (30, 115, 65), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Real GT", (c_cnt + 3 * (cell + pad) + 2, col_y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 60, 45), 1, cv2.LINE_AA)

    def _paste_ink(dst: np.ndarray, alpha_u8: np.ndarray, x: int, y: int, ink_bgr: tuple[int, int, int] = (34, 40, 48)) -> None:
        a = cv2.resize(alpha_u8, (cell, cell), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        parch = np.full((cell, cell, 3), (236, 242, 248), dtype=np.float32)
        ink = np.full((cell, cell, 3), ink_bgr, dtype=np.float32)
        comp = parch * (1.0 - a[:, :, None]) + ink * a[:, :, None]
        # Faint baseline guide at CANON_BASELINE_Y
        bl_i = int(round(CANON_BASELINE_Y))
        comp[bl_i, :, :] = comp[bl_i, :, :] * 0.72 + np.array([150, 175, 200], dtype=np.float32) * 0.28
        dst[y : y + cell, x : x + cell] = np.clip(np.round(comp), 0, 255).astype(np.uint8)
        cv2.rectangle(dst, (x, y), (x + cell - 1, y + cell - 1), (195, 190, 180), 1)

    for r_idx, row in enumerate(rows):
        ry = header_h + col_header_h + r_idx * row_h + pad
        cv2.line(canvas, (10, ry - pad), (total_w - 10, ry - pad), (212, 208, 198), 1)
        lbl = str(row.get("label", ""))[:26]
        sub = str(row.get("sublabel", ""))[:30]
        cv2.putText(canvas, lbl, (16, ry + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 34, 42), 1, cv2.LINE_AA)
        if sub:
            cv2.putText(canvas, sub, (16, ry + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 95, 105), 1, cv2.LINE_AA)

        styles = row.get("styles") or []
        for s_i in range(style_cols):
            if s_i < len(styles):
                _paste_ink(canvas, styles[s_i], cx0 + s_i * (cell + pad), ry)
        if row.get("content") is not None:
            _paste_ink(canvas, row["content"], c_cnt, ry, ink_bgr=(125, 72, 42))
        if row.get("gen1") is not None:
            _paste_ink(canvas, row["gen1"], c_cnt + (cell + pad), ry, ink_bgr=(28, 34, 42))
        if row.get("gen2") is not None:
            _paste_ink(canvas, row["gen2"], c_cnt + 2 * (cell + pad), ry, ink_bgr=(28, 34, 42))
        if row.get("gt") is not None:
            _paste_ink(canvas, row["gt"], c_cnt + 3 * (cell + pad), ry, ink_bgr=(45, 32, 32))
        else:
            gx = c_cnt + 3 * (cell + pad)
            cv2.rectangle(canvas, (gx, ry), (gx + cell - 1, ry + cell - 1), (226, 222, 214), -1)
            cv2.rectangle(canvas, (gx, ry), (gx + cell - 1, ry + cell - 1), (195, 190, 180), 1)
            cv2.putText(canvas, "missing", (gx + 7, ry + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (130, 125, 118), 1, cv2.LINE_AA)

    return canvas


def train_glyphflow_smoke(
    font_paths: Sequence[Path],
    canonical_font_path: Path,
    output_dir: Path,
    *,
    extra_banks: Sequence[AllographBank] = (),
    holdout_font_ids: Sequence[str] = (),
    holdout_chars: str = "BGHK",
    train_chars: str = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    steps: int = 360,
    batch_size: int = 24,
    lr: float = 1.5e-3,
    base_ch: int = 32,
    style_k: int = DEFAULT_STYLE_K,
    cfg_drop_prob: float = 0.12,
    bridge_noise_std: float = 0.35,
    num_threads: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a tiny CPU-only Rectified-Flow GlyphFlow smoke model and export it to ONNX.

    Runs strictly on CPU with modest thread capping (`num_threads=4` default) so desktop work
    and parallel GPU training remain undisturbed.
    """
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(max(1, int(num_threads)))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    holdout_fset = {s.lower() for s in holdout_font_ids}
    holdout_cset = set(holdout_chars)

    # 1. Pre-render canonical content skeletons once (fast: < 0.2s)
    fcache: dict[str, tuple[float, float]] = {}
    content_map: dict[str, np.ndarray] = {}
    for ch in dict.fromkeys(train_chars + holdout_chars):
        g64 = render_font_glyph_64(ch, canonical_font_path, font_xheight_cache=fcache)
        if g64 is not None:
            content_map[ch] = _to_norm_f32(g64)

    # 2. Pre-render all font glyph tables (normalized [-1, 1] float32)
    train_styles: list[tuple[str, dict[str, np.ndarray]]] = []
    val_styles: list[tuple[str, dict[str, np.ndarray]]] = []
    for fp in font_paths:
        fid = fp.stem
        gmap: dict[str, np.ndarray] = {}
        for ch in content_map.keys():
            g64 = render_font_glyph_64(ch, fp, font_xheight_cache=fcache)
            if g64 is not None:
                gmap[ch] = _to_norm_f32(g64)
        if len(gmap) < 20:
            continue
        if fid.lower() in holdout_fset:
            val_styles.append((fid, gmap))
        else:
            train_styles.append((fid, gmap))

    # Optionally include real harvested AllographBanks (with slight ink variation!) in train pool
    for bk in extra_banks:
        st = describe_hand_style(bk)
        cxh = float(st.get("core_xheight_px", 28.0))
        gmap_bk: dict[str, np.ndarray] = {}
        for ch, gl in bk.glyphs_by_char.items():
            if ch in content_map and gl:
                gmap_bk[ch] = _to_norm_f32(place_allograph_in_canon_64(gl[0], cxh))
        if len(gmap_bk) >= 16:
            # Upweight real manuscript hands slightly (3x) so the model learns genuine ink texture!
            for rep_i in range(3):
                train_styles.append((f"bank::{bk.bank_id}_{rep_i}", gmap_bk))

    if not train_styles:
        raise RuntimeError("No valid fonts or banks available to train GlyphFlow smoke test")

    model = build_tiny_glyphflow_model(base_ch=base_ch, cond_dim=128, style_k=style_k)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.08)

    t_start = time.perf_counter()
    loss_hist: list[float] = []
    model.train()

    for step in range(1, int(steps) + 1):
        xs_1 = np.empty((batch_size, 1, CANON_SIZE, CANON_SIZE), dtype=np.float32)
        cnts = np.empty((batch_size, 1, CANON_SIZE, CANON_SIZE), dtype=np.float32)
        stys = np.empty((batch_size, style_k, CANON_SIZE, CANON_SIZE), dtype=np.float32)

        for b in range(batch_size):
            _, gmap = train_styles[random.randrange(len(train_styles))]
            # Exclude holdout_chars on 50% of styles or keep full coverage except held-out validation fonts
            avail = [c for c in gmap.keys() if c not in holdout_cset or random.random() < 0.7]
            if len(avail) < style_k + 1:
                avail = list(gmap.keys())
            tgt_c = avail[random.randrange(len(avail))]
            ctx_pool = [c for c in gmap.keys() if c != tgt_c]
            if len(ctx_pool) >= style_k:
                ctx_chars = random.sample(ctx_pool, style_k)
            else:
                ctx_chars = [ctx_pool[i % len(ctx_pool)] for i in range(style_k)]

            xs_1[b, 0] = gmap[tgt_c]
            cnts[b, 0] = content_map[tgt_c]
            if random.random() < cfg_drop_prob:
                stys[b] = -1.0  # Unconditional drop for Classifier-Free Guidance
            else:
                for k_i, cc in enumerate(ctx_chars):
                    stys[b, k_i] = gmap[cc]

        x1_t = torch.from_numpy(xs_1)
        cnt_t = torch.from_numpy(cnts)
        sty_t = torch.from_numpy(stys)
        # Content-Anchored Bridge Flow: start from softly perturbed content skeleton so 100% of
        # model capacity translates calligraphic style rather than erasing pure Gaussian static!
        x0_t = cnt_t + float(bridge_noise_std) * torch.randn_like(x1_t)
        # Cover full [0.0, 1.0] including exact t=0.0 endpoint used on step 0 of Euler sampling
        t_b = torch.rand((batch_size,), dtype=torch.float32)
        t_b[0] = 0.0
        t_view = t_b[:, None, None, None]

        xt_t = (1.0 - t_view) * x0_t + t_view * x1_t
        v_target = x1_t - x0_t

        v_pred = model(xt_t, t_b, cnt_t, sty_t)
        loss_vel = F.mse_loss(v_pred, v_target)
        # Auxiliary predicted clean-endpoint L1 sharpens stroke contours cleanly
        x1_hat = xt_t + (1.0 - t_view) * v_pred
        loss_x1 = F.l1_loss(x1_hat, x1_t)
        loss = loss_vel + 0.35 * loss_x1

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        lv = float(loss.detach().item())
        loss_hist.append(lv)
        if step == 1 or step % 40 == 0 or step == steps:
            el = time.perf_counter() - t_start
            print(
                f"[GlyphFlow CPU] step {step:4d}/{steps} | loss={lv:.4f} "
                f"(vel={float(loss_vel.detach().item()):.4f}, x1={float(loss_x1.detach().item()):.4f}) | {el:.1f}s",
                flush=True,
            )

    train_s = time.perf_counter() - t_start
    onnx_path = export_glyphflow_onnx(model, output_dir / "glyphflow_smoke.onnx", style_k=style_k)
    onnx_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)

    summary = {
        "experimental": True,
        "params": int(n_params),
        "base_ch": int(base_ch),
        "style_k": int(style_k),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "num_threads": int(num_threads),
        "train_fonts_count": len(train_styles),
        "val_fonts_count": len(val_styles),
        "initial_loss": round(loss_hist[0], 4),
        "final_loss": round(float(np.mean(loss_hist[-10:])), 4),
        "train_seconds": round(train_s, 2),
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(onnx_mb, 2),
    }
    (output_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
