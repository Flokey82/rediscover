"""Phase 5.3: Same-Scroll Scribe-Adapted Partial / Torn-Glyph Identification Prototype.

When a character is sliced in half along a torn parchment edge or wormhole, generic classifiers struggle
because medieval hands vary wildly across scribes. This module adapts directly to the *same scroll*:
  1. `extract_same_scroll_glyph_bank(bgr, ocr_page)` harvests normalized `32x32` ink-darkness &
     oriented stroke-gradient prototypes for every character attested in high-confidence words on
     that exact scroll (weighted by relative character advance widths, RTL- and LTR-aware).
  2. `identify_partial_glyph(torn_crop, bank, surviving_side=...)` matches ONLY the surviving
     unmasked region (`top`, `bottom`, `left`, `right`, or explicit binary mask) against every
     same-scroll character prototype with small `±2px` translational alignment tolerance, returning
     ranked candidate letters PLUS a ready-to-use Hangman bracket class (e.g. `"[מכב]"`) that plugs
     straight into `rediscover.core.hangman.solve_hangman_pattern()`!
"""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rediscover.core.hangman import char_relative_width
from rediscover.ocr.layout import compute_ink_darkness
from rediscover.ocr.schema import OcrPage

_TEMPLATE_SZ = 32
_Y_RAMP = np.linspace(-1.0, 1.0, _TEMPLATE_SZ, dtype=np.float32)[:, None] * np.ones((1, _TEMPLATE_SZ), dtype=np.float32)
_DEFAULT_ONNX_PATH = Path(__file__).resolve().parents[3] / "data" / "models" / "partial_glyph" / "masked_glyph_cnn_v1.onnx"


class MaskedGlyphOnnxEncoder:
    """Thread-safe native CPU ONNX wrapper for Phase 5.3b Masked-Glyph Metric CNN (~1.1 MB, ~4ms/bank)."""

    def __init__(self, onnx_path: Path, *, intra_threads: int = 2) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(intra_threads))
        opts.inter_op_num_threads = 1
        self.onnx_path = Path(onnx_path)
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def embed_masked_batch(self, glyphs_f32: list[np.ndarray], mask_f32: np.ndarray) -> np.ndarray:
        """Embed a batch of `(32, 32)` float32 ink patches under a shared `(32, 32)` surviving `mask`."""
        n = len(glyphs_f32)
        if n == 0:
            return np.zeros((0, 64), dtype=np.float32)
        m = (mask_f32 > 0.5).astype(np.float32)
        ym = _Y_RAMP * m
        batch = np.empty((n, 3, _TEMPLATE_SZ, _TEMPLATE_SZ), dtype=np.float32)
        for i, g in enumerate(glyphs_f32):
            batch[i, 0] = g * m
            batch[i, 1] = m
            batch[i, 2] = ym
        out = self.session.run(None, {self.input_name: batch})[0]
        norms = np.maximum(1e-6, np.linalg.norm(out, axis=1, keepdims=True))
        return (out / norms).astype(np.float32)


_ENCODER_LOCK = threading.Lock()
_CACHED_ENCODER: MaskedGlyphOnnxEncoder | None = None
_CACHED_ENCODER_PATH: Path | None = None


def load_masked_glyph_encoder(onnx_path: Path | None = None) -> MaskedGlyphOnnxEncoder | None:
    """Lazy-load the Phase 5.3b Masked-Glyph ONNX encoder if installed; return None gracefully if absent."""
    global _CACHED_ENCODER, _CACHED_ENCODER_PATH
    target = Path(onnx_path) if onnx_path is not None else _DEFAULT_ONNX_PATH
    if not target.exists():
        return None
    with _ENCODER_LOCK:
        if _CACHED_ENCODER is not None and _CACHED_ENCODER_PATH == target:
            return _CACHED_ENCODER
        try:
            _CACHED_ENCODER = MaskedGlyphOnnxEncoder(target)
            _CACHED_ENCODER_PATH = target
            return _CACHED_ENCODER
        except Exception:
            return None


@dataclass
class ScrollGlyphBank:
    """Per-character ink & stroke-gradient prototypes + sharp exemplars harvested from legible lines of one scroll."""

    rtl: bool = True
    templates: dict[str, list[np.ndarray]] = field(default_factory=dict)
    prototypes: dict[str, np.ndarray] = field(default_factory=dict)
    grad_prototypes: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    exemplars: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = field(default_factory=dict)
    total_glyphs: int = 0

    def build_prototypes(self, max_exemplars: int = 5) -> None:
        self.prototypes.clear()
        self.grad_prototypes.clear()
        self.exemplars.clear()
        for ch, mats in self.templates.items():
            if not mats:
                continue
            stack = np.stack(mats, axis=0).astype(np.float32)
            # Align each template slightly toward the initial median before computing final median prototype
            med0 = np.median(stack, axis=0).astype(np.float32)
            aligned: list[np.ndarray] = []
            for m in mats:
                # 1px jitter alignment against med0 sharpens median strokes dramatically
                best_m = m
                best_dot = float(np.sum(m * med0))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        ms = _shift_2d(m, dy, dx)
                        d = float(np.sum(ms * med0))
                        if d > best_dot:
                            best_dot = d
                            best_m = ms
                aligned.append(best_m)
            med = np.median(np.stack(aligned, axis=0), axis=0).astype(np.float32)
            med_sm = cv2.GaussianBlur(med, (3, 3), 0.75)
            self.prototypes[ch] = med_sm
            gx = cv2.Sobel(med_sm, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(med_sm, cv2.CV_32F, 0, 1, ksize=3)
            self.grad_prototypes[ch] = (gx, gy)

            # Pick up to `max_exemplars` diverse sharp exemplars (furthest-first) to capture allographs!
            if len(aligned) <= max_exemplars:
                chosen = aligned
            else:
                # Start with the exemplar closest to median, then pick furthest ones
                flat = np.stack([a.ravel() for a in aligned], axis=0)
                norms = np.maximum(1e-6, np.linalg.norm(flat, axis=1, keepdims=True))
                unit = flat / norms
                med_u = med.ravel() / max(1e-6, float(np.linalg.norm(med)))
                sims_med = unit @ med_u
                sel_idx = [int(np.argmax(sims_med))]
                while len(sel_idx) < max_exemplars:
                    # Pick exemplar with minimum max-similarity to already selected exemplars (covers distinct allographs)
                    cur_sims = unit @ unit[sel_idx].T
                    max_sim = cur_sims.max(axis=1)
                    for si in sel_idx:
                        max_sim[si] = 2.0
                    nxt = int(np.argmin(max_sim))
                    if max_sim[nxt] >= 0.96:
                        break
                    sel_idx.append(nxt)
                chosen = [aligned[i] for i in sel_idx]

            ex_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for ex in chosen:
                ex_sm = cv2.GaussianBlur(ex, (3, 3), 0.75)
                ex_gx = cv2.Sobel(ex_sm, cv2.CV_32F, 1, 0, ksize=3)
                ex_gy = cv2.Sobel(ex_sm, cv2.CV_32F, 0, 1, ksize=3)
                ex_list.append((ex_sm, ex_gx, ex_gy))
            self.exemplars[ch] = ex_list


def _normalize_glyph_patch(ink_patch: np.ndarray, size: int = _TEMPLATE_SZ, keep_vertical_pos: bool = True) -> np.ndarray | None:
    """Normalize an ink-darkness crop onto a clean `size x size` float32 canvas in [0, 1].

    When `keep_vertical_pos=True` (default for word-line crops), trims ONLY horizontal left/right ink
    margins while preserving vertical ascender/baseline/descender position inside the line box!
    """
    if ink_patch is None or ink_patch.size == 0 or min(ink_patch.shape[:2]) < 4:
        return None
    p = ink_patch.astype(np.float32)
    p95 = float(np.percentile(p, 95))
    if p95 < 0.05:
        return None
    p = np.clip(p / max(p95, 1e-4), 0.0, 1.0)
    ys, xs = np.nonzero(p > 0.22)
    if ys.size >= 6:
        if keep_vertical_pos:
            p = p[:, int(xs.min()) : int(xs.max()) + 1]
        else:
            p = p[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    h, w = p.shape[:2]
    if h < 3 or w < 2:
        return None
    inner = size - 4
    if keep_vertical_pos:
        # Preserve exact vertical scale across the line box; clamp width cleanly into inner box
        nh = inner
        nw = max(4, min(inner, int(round(w * (inner / float(h))))))
    else:
        sc = min(inner / float(h), inner / float(w))
        nh, nw = max(2, int(round(h * sc))), max(2, int(round(w * sc)))
    rs = cv2.resize(p, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), dtype=np.float32)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = rs
    return canvas


def extract_same_scroll_glyph_bank(
    bgr: np.ndarray,
    page: OcrPage,
    *,
    rtl: bool = True,
    min_word_conf: float = 0.72,
    max_per_char: int = 24,
) -> ScrollGlyphBank:
    """Harvest normalized character prototypes directly from high-confidence ALTO-XML words on this scroll."""
    H, W = bgr.shape[:2]
    ink = compute_ink_darkness(bgr)
    bank = ScrollGlyphBank(rtl=rtl)

    for ln in page.lines:
        for wd in ln.words:
            if wd.confidence < min_word_conf or not wd.bbox or len(wd.bbox) != 4:
                continue
            clean = re.sub(r"[\s\u0591-\u05C7\u064B-\u065F\u0670\u0640\u0700-\u070F\u0730-\u074A.,;:!?\"'()\[\]]", "", wd.text or "")
            if not clean:
                continue
            x0, y0, x1, y1 = [int(v) for v in wd.bbox]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W, x1), min(H, y1)
            if (x1 - x0) < 6 or (y1 - y0) < 6:
                continue

            # Allocate proportional horizontal character slices across the word box (RTL or LTR!)
            # and snap internal cut positions to local vertical ink-projection valleys so cursive
            # glyphs are sliced cleanly between letters instead of straight through strokes!
            chars = list(clean)
            weights = [char_relative_width(ch) for ch in chars]
            w_sum = sum(weights) or 1.0
            total_w = float(x1 - x0)
            vis_order = list(reversed(list(zip(chars, weights)))) if rtl else list(zip(chars, weights))
            word_ink = ink[y0:y1, x0:x1]
            col_proj = cv2.GaussianBlur(word_ink.mean(axis=0).astype(np.float32).reshape(1, -1), (1, 5), 0).ravel()

            cuts: list[int] = [0]
            cur_x = 0.0
            for idx_c, (_, wt) in enumerate(vis_order[:-1]):
                cw = total_w * (wt / w_sum)
                cur_x += cw
                nom = int(round(cur_x))
                rad = max(1, int(round(cw * 0.28)))
                lo_c = max(cuts[-1] + 2, nom - rad)
                hi_c = min((x1 - x0) - 2, nom + rad)
                if hi_c > lo_c:
                    # Mild quadratic penalty toward nominal cut so blank margins don't steal widths
                    seg = col_proj[lo_c : hi_c + 1]
                    offs = np.arange(lo_c, hi_c + 1, dtype=np.float32) - nom
                    pen = seg + 0.015 * ((offs / max(1.0, float(rad))) ** 2)
                    snapped = lo_c + int(np.argmin(pen))
                else:
                    snapped = max(cuts[-1] + 1, min((x1 - x0) - 1, nom))
                cuts.append(snapped)
            cuts.append(x1 - x0)

            for (ch, _), c_left, c_right in zip(vis_order, cuts[:-1], cuts[1:]):
                cx0 = max(x0, x0 + c_left - 1)
                cx1 = min(x1, x0 + c_right + 1)
                if (cx1 - cx0) < 2 or len(bank.templates.get(ch, [])) >= max_per_char:
                    continue
                tmpl = _normalize_glyph_patch(ink[y0:y1, cx0:cx1])
                if tmpl is not None:
                    bank.templates.setdefault(ch, []).append(tmpl)
                    bank.total_glyphs += 1

    bank.build_prototypes()
    return bank


def _masked_similarity(
    query: np.ndarray,
    proto: np.ndarray,
    q_gx: np.ndarray,
    q_gy: np.ndarray,
    p_gx: np.ndarray,
    p_gy: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Compute combined masked ink-NCC + oriented stroke-gradient cosine similarity over `mask > 0`."""
    m = mask > 0.5
    if int(m.sum()) < 24:
        return 0.0
    qv = query[m]
    pv = proto[m]
    q_c = qv - qv.mean()
    p_c = pv - pv.mean()
    denom = float(np.linalg.norm(q_c) * np.linalg.norm(p_c))
    ncc = float(np.dot(q_c, p_c) / denom) if denom > 1e-6 else 0.0

    # Oriented stroke-gradient cosine similarity (robust to ink fading/thickness shifts!)
    qg = np.concatenate([q_gx[m], q_gy[m]])
    pg = np.concatenate([p_gx[m], p_gy[m]])
    g_den = float(np.linalg.norm(qg) * np.linalg.norm(pg))
    g_sim = float(np.dot(qg, pg) / g_den) if g_den > 1e-6 else 0.0
    return 0.58 * ncc + 0.42 * g_sim


def _shift_2d(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(arr)
    H, W = arr.shape
    y_src0, y_src1 = max(0, -dy), min(H, H - dy)
    x_src0, x_src1 = max(0, -dx), min(W, W - dx)
    y_dst0, y_dst1 = max(0, dy), min(H, H + dy)
    x_dst0, x_dst1 = max(0, dx), min(W, W + dx)
    if y_src1 > y_src0 and x_src1 > x_src0:
        out[y_dst0:y_dst1, x_dst0:x_dst1] = arr[y_src0:y_src1, x_src0:x_src1]
    return out


def identify_partial_glyph(
    torn_crop: np.ndarray,
    bank: ScrollGlyphBank,
    *,
    surviving_side: str = "full",  # full | top | bottom | left | right
    keep_frac: float = 0.55,
    surviving_mask: np.ndarray | None = None,
    top_k: int = 5,
    is_ink_map: bool = False,
    use_neural: bool = True,
    encoder: MaskedGlyphOnnxEncoder | None = None,
) -> dict[str, Any]:
    """Identify top candidate letters for a torn/edge-clipped character using same-scroll prototypes!

    If `surviving_side` is e.g. `"top"` with `keep_frac=0.55`, places the torn fragment into the top
    55% of the `32x32` character box and evaluates similarity ONLY across that unmasked surviving zone
    (with `±2px` alignment search so tear-edge jitter never penalizes the true letter).
    """
    if not bank.prototypes:
        return {"status": "abstained", "reason": "Empty scroll glyph bank.", "candidates": [], "hangman_class": ""}

    ink = torn_crop.astype(np.float32) if is_ink_map else compute_ink_darkness(torn_crop)
    side = (surviving_side or "full").strip().lower()
    frac = float(np.clip(keep_frac, 0.25, 1.0))

    # Build normalized 32x32 query placed in the surviving portion of the character slot + corresponding mask
    sz = _TEMPLATE_SZ
    query = np.zeros((sz, sz), dtype=np.float32)
    mask = np.zeros((sz, sz), dtype=np.float32)

    if surviving_mask is not None and surviving_mask.shape[:2] == ink.shape[:2]:
        q_full = _normalize_glyph_patch(ink, size=sz)
        if q_full is None:
            return {"status": "abstained", "reason": "No ink signal in torn crop.", "candidates": [], "hangman_class": ""}
        query = q_full
        mask = cv2.resize((surviving_mask > 0).astype(np.float32), (sz, sz), interpolation=cv2.INTER_NEAREST)
    elif side == "full":
        q_full = _normalize_glyph_patch(ink, size=sz)
        if q_full is None:
            return {"status": "abstained", "reason": "No ink signal in crop.", "candidates": [], "hangman_class": ""}
        query = q_full
        mask[:, :] = 1.0
    else:
        p = ink.astype(np.float32)
        p95 = float(np.percentile(p, 95))
        if p95 < 0.05:
            return {"status": "abstained", "reason": "No ink signal in torn crop.", "candidates": [], "hangman_class": ""}
        p = np.clip(p / max(p95, 1e-4), 0.0, 1.0)
        inner = sz - 4
        if side in {"top", "bottom"}:
            # Trim horizontal whitespace cleanly & match prototype aspect scaling!
            ys_q, xs_q = np.nonzero(p > 0.22)
            if xs_q.size >= 4:
                p = p[:, int(xs_q.min()) : int(xs_q.max()) + 1]
            kh = max(6, int(round(inner * frac)))
            full_h_est = max(1.0, p.shape[0] / frac)
            nw = max(4, min(inner, int(round(p.shape[1] * (inner / full_h_est)))))
            rs = cv2.resize(p, (nw, kh), interpolation=cv2.INTER_AREA)
            y0 = 2 if side == "top" else (sz - 2 - kh)
            x0 = (sz - nw) // 2
            query[y0 : y0 + kh, x0 : x0 + nw] = rs
            mask[y0 : y0 + kh, 2 : 2 + inner] = 1.0
        else:
            kw = max(6, int(round(inner * frac)))
            rs = cv2.resize(p, (kw, inner), interpolation=cv2.INTER_AREA)
            x0 = 2 if side == "left" else (sz - 2 - kw)
            query[2 : 2 + inner, x0 : x0 + kw] = rs
            mask[2 : 2 + inner, x0 : x0 + kw] = 1.0

    query_sm = cv2.GaussianBlur(query, (3, 3), 0.75)
    q_gx = cv2.Sobel(query_sm, cv2.CV_32F, 1, 0, ksize=3)
    q_gy = cv2.Sobel(query_sm, cv2.CV_32F, 0, 1, ksize=3)

    # Optional Phase 5.3b Masked-Glyph Siamese ONNX Metric CNN batched across all prototypes + exemplars (~4ms!)
    active_enc = encoder if encoder is not None else (load_masked_glyph_encoder() if use_neural else None)
    neural_scores: dict[str, float] = {}
    if active_enc is not None:
        q_shifts = [
            query,
            _shift_2d(query, -1, 0),
            _shift_2d(query, 1, 0),
            _shift_2d(query, 0, -1),
            _shift_2d(query, 0, 1),
        ]
        batch_imgs: list[np.ndarray] = list(q_shifts)
        char_slices: list[tuple[str, int, int, int]] = []  # (ch, proto_idx, ex_start, ex_end)
        for ch, proto in bank.prototypes.items():
            p_idx = len(batch_imgs)
            batch_imgs.append(proto)
            ex_s = len(batch_imgs)
            for ex_img, _, _ in (bank.exemplars.get(ch) or []):
                batch_imgs.append(ex_img)
            char_slices.append((ch, p_idx, ex_s, len(batch_imgs)))
        all_embs = active_enc.embed_masked_batch(batch_imgs, mask)
        q_embs = all_embs[: len(q_shifts)]  # (5, 64)
        for ch, p_idx, ex_s, ex_e in char_slices:
            p_sim = float(np.max(q_embs @ all_embs[p_idx]))
            if ex_e > ex_s:
                ex_m = q_embs @ all_embs[ex_s:ex_e].T  # (5, E)
                per_ex = np.sort(ex_m.max(axis=0))[::-1]
                ex_sim = float(np.mean(per_ex[:2])) if len(per_ex) >= 2 else float(per_ex[0])
                neural_scores[ch] = 0.50 * p_sim + 0.50 * ex_sim
            else:
                neural_scores[ch] = p_sim

    scored: list[dict[str, Any]] = []
    for ch, proto in bank.prototypes.items():
        p_gx, p_gy = bank.grad_prototypes[ch]
        best_med = -1.0
        best_dy, best_dx = 0, 0
        # Coarse 2px alignment search
        for dy in (-4, -2, 0, 2, 4):
            for dx in (-2, 0, 2):
                pr_s = _shift_2d(proto, dy, dx) if (dy or dx) else proto
                pgx_s = _shift_2d(p_gx, dy, dx) if (dy or dx) else p_gx
                pgy_s = _shift_2d(p_gy, dy, dx) if (dy or dx) else p_gy
                sim = _masked_similarity(query_sm, pr_s, q_gx, q_gy, pgx_s, pgy_s, mask)
                if sim > best_med:
                    best_med = sim
                    best_dy, best_dx = dy, dx
        # Fine 1px refinement around best coarse shift
        for dy in (best_dy - 1, best_dy, best_dy + 1):
            for dx in (best_dx - 1, best_dx, best_dx + 1):
                if dy == best_dy and dx == best_dx:
                    continue
                pr_s = _shift_2d(proto, dy, dx)
                pgx_s = _shift_2d(p_gx, dy, dx)
                pgy_s = _shift_2d(p_gy, dy, dx)
                sim = _masked_similarity(query_sm, pr_s, q_gx, q_gy, pgx_s, pgy_s, mask)
                if sim > best_med:
                    best_med = sim
                    best_dy, best_dx = dy, dx

        # Multi-exemplar allograph matching at the refined alignment (+ ±1px jitter)
        ex_list = bank.exemplars.get(ch) or []
        best_ex = best_med
        if ex_list:
            ex_sims: list[float] = []
            for ex_img, ex_gx, ex_gy in ex_list:
                e_best = -1.0
                for dy in (best_dy - 1, best_dy, best_dy + 1):
                    for dx in (best_dx - 1, best_dx, best_dx + 1):
                        es = _masked_similarity(
                            query_sm,
                            _shift_2d(ex_img, dy, dx),
                            q_gx,
                            q_gy,
                            _shift_2d(ex_gx, dy, dx),
                            _shift_2d(ex_gy, dy, dx),
                            mask,
                        )
                        if es > e_best:
                            e_best = es
                ex_sims.append(e_best)
            ex_sims.sort(reverse=True)
            best_ex = float(np.mean(ex_sims[:2])) if len(ex_sims) >= 2 else ex_sims[0]

        n_samp = len(bank.templates.get(ch, []))
        if ch in neural_scores:
            # Phase 5.3b hybrid fusion: Masked-Glyph ONNX Siamese metric + pixel/gradient alignment
            combined = 0.55 * neural_scores[ch] + 0.25 * best_med + 0.20 * best_ex + 0.010 * min(3.0, float(np.log1p(n_samp)))
        else:
            # Pure handcrafted fallback when ONNX encoder is disabled or absent
            combined = 0.55 * best_med + 0.45 * best_ex + 0.012 * min(3.0, float(np.log1p(n_samp)))
        scored.append(
            {
                "char": ch,
                "score": round(float(combined), 4),
                "samples_in_scroll": n_samp,
            }
        )

    scored.sort(key=lambda c: (-c["score"], -c["samples_in_scroll"]))
    top = scored[:top_k]
    # Keep top candidates within 0.18 of leader for Hangman bracket class (max 4 chars)
    if not top or top[0]["score"] < 0.25:
        return {"status": "abstained", "reason": "No clear match in same-scroll glyph bank.", "candidates": top, "hangman_class": ""}
    lead = top[0]["score"]
    bracket_chars = "".join(c["char"] for c in top[:4] if c["score"] >= lead - 0.18)
    return {
        "status": "matched",
        "backend": "masked_glyph_onnx_hybrid" if neural_scores else "pixel_ncc_sobel",
        "surviving_side": side,
        "keep_frac": round(frac, 2),
        "bank_chars": len(bank.prototypes),
        "candidates": top,
        "hangman_class": f"[{bracket_chars}]" if len(bracket_chars) > 1 else bracket_chars,
    }
