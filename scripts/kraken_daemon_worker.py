#!/usr/bin/env python3
"""Persistent Warm WSL2 Kraken HTR + CTC Beam Search + Lattice Ensemble Daemon.

Runs inside WSL2 `~/kraken-venv/bin/python` as a long-lived JSONL worker
(stdin -> stdout, all diagnostic logs redirected to stderr). Keeps `blla.mlmodel`, active
`TorchSeqRecognizer` models, and `HistoricalLanguageModel` (unigrams + word bigrams) warm in RAM,
eliminating the ~12-15s cold PyTorch/Kraken startup tax on every escalation pass!

Protocol (one compact JSON object per line):
  Request:
    {
      "cmd": "ocr" | "ping" | "quit",
      "image_path": "/mnt/c/...",
      "model_path": "~/kraken-models/hebrew_genizah_ft.mlmodel",
      "ensemble_model_path": "",          # optional 2nd Kraken model for CTC log-prob averaging!
      "script": "hebrew",
      "rtl": true,
      "legacy_segment": false,
      "decode_mode": "greedy" | "beam",
      "lexicon_json": "/mnt/c/...",
      "bigrams_json": "/mnt/c/...",
      "beam_width": 16,
      "alpha_word": 0.50,
      "gamma_char": 0.13,
      "beta_space": 1.10,
      "alpha_bigram": 0.45
    }
  Response:
    {
      "ok": true,
      "text": "...",
      "greedy_text": "...",
      "mean_conf": 0.84,
      "line_count": 20,
      "changed_lines": 14,
      "total_uncertain_chars": 95,
      "sec": 2.41,
      "lines": [{"text": "...", "greedy": "...", "conf": 0.85, "bbox": [x0,y0,x1,y1], "uncertain_chars": [...]}]
    }
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import sys
import time
import traceback
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Redirect any stray library stdout prints to stderr so stdout stays 100% pure JSONL!
_REAL_STDOUT = sys.stdout
sys.stdout = sys.stderr

import numpy as np
import torch
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
from PIL import Image
from kraken import binarization, blla, pageseg, rpred
from kraken.containers import BaselineLine, Segmentation
from kraken.lib import models, vgsl


def _segment_devanagari_pothi(im: Image.Image, image_path: str) -> Segmentation | None:
    """Horizontal ink-band baseline segmenter for Devanagari pothi & palm-leaf manuscripts.

    Stock Kraken `blla` (trained on bottom-baseline European/Semitic hands) fragments Devanagari
    lines along their continuous top headline (shirorekha) and returns 0 lines on narrow palm leaves.
    """
    arr = np.asarray(im.convert("L"), dtype=np.float32)
    h, w = arr.shape
    if h < 40 or w < 120:
        return None
    # Smooth local background subtraction via separable box/Gaussian approximation in NumPy
    # (pure NumPy/PIL — no cv2 dependency required inside WSL kraken-venv!)
    from PIL import ImageFilter

    bg = np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(radius=max(12, min(28, h // 20)))), dtype=np.float32)
    diff = bg - arr
    # Trim narrow outer scanner margin (3% left/right, 5% bottom if tall pothi)
    x_l = int(w * 0.03)
    x_r = max(x_l + 40, int(w * 0.97))
    y_b = int(h * 0.94) if (h / float(max(1, w))) > 0.30 else h
    roi = diff[:y_b, x_l:x_r]
    ink = (roi > 22.0).astype(np.float32)
    proj = ink.mean(axis=1)
    win = max(3, int(h * 0.008) | 1)
    kernel = np.ones(win, dtype=np.float32) / float(win)
    proj_s = np.convolve(proj, kernel, mode="same")
    peak = float(proj_s.max()) if proj_s.size else 0.0
    if peak < 0.015:
        return None
    thresh = max(0.010, peak * 0.16)
    in_band = proj_s > thresh
    min_h = max(14, int(h * 0.018))
    bands: list[tuple[int, int]] = []
    start = None
    for y, val in enumerate(in_band):
        if val and start is None:
            start = y
        elif not val and start is not None:
            if y - start >= min_h:
                bands.append((start, y))
            start = None
    if start is not None and len(in_band) - start >= min_h:
        bands.append((start, len(in_band)))

    lines: list[BaselineLine] = []
    for li, (y0, y1) in enumerate(bands):
        col_ink = ink[y0:y1, :].mean(axis=0) > 0.035
        xs = np.where(col_ink)[0]
        if xs.size == 0:
            continue
        span = float(xs[-1] - xs[0]) / float(max(1, roi.shape[1]))
        if span < 0.22:
            continue
        pad_y = max(6, int((y1 - y0) * 0.16))
        pad_x = 16
        cy0 = max(0, y0 - pad_y)
        cy1 = min(h - 1, y1 + pad_y)
        cx0 = max(0, int(xs[0]) + x_l - pad_x)
        cx1 = min(w - 1, int(xs[-1]) + x_l + pad_x)
        yb = int(round(cy0 + 0.72 * (cy1 - cy0)))
        lines.append(
            BaselineLine(
                id=f"pothi_{li:03d}",
                baseline=[[cx0, yb], [cx1, yb]],
                boundary=[[cx0, cy0], [cx1, cy0], [cx1, cy1], [cx0, cy1]],
            )
        )
    if not lines:
        return None
    return Segmentation(
        type="baselines",
        imagename=image_path,
        text_direction="horizontal-lr",
        script_detection=False,
        lines=lines,
    )

# Load ctc_beam directly without triggering rediscover.ocr.__init__
_CTC_BEAM_PATH = Path(__file__).resolve().parents[1] / "src" / "rediscover" / "ocr" / "ctc_beam.py"
_spec = importlib.util.spec_from_file_location("ctc_beam", str(_CTC_BEAM_PATH))
assert _spec and _spec.loader
_ctc_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ctc_mod)
HistoricalLanguageModel = _ctc_mod.HistoricalLanguageModel
ctc_prefix_beam_decode = _ctc_mod.ctc_prefix_beam_decode


def _build_id_to_char(codec: Any) -> dict[int, str]:
    out: dict[int, str] = {}
    for k, v in getattr(codec, "l2c", {}).items():
        if isinstance(k, tuple) and len(k) == 1:
            out[int(k[0])] = str(v)
        elif isinstance(k, int):
            out[int(k)] = str(v)
    return out


def _detect_rtl_reverse(mat: np.ndarray, id_to_char: dict[int, str], kraken_pred: str) -> bool:
    if not kraken_pred or mat.shape[1] == 0:
        return False
    g_fwd = ctc_prefix_beam_decode(mat, id_to_char, lm=None, rtl_reverse=False, beam_width=2)["greedy_text"]
    g_rev = ctc_prefix_beam_decode(mat, id_to_char, lm=None, rtl_reverse=True, beam_width=2)["greedy_text"]
    kp = kraken_pred.strip()
    if g_rev.strip() == kp and g_fwd.strip() != kp:
        return True
    if g_fwd.strip() == kp and g_rev.strip() != kp:
        return False
    s_fwd = sum(a == b for a, b in zip(g_fwd.strip(), kp))
    s_rev = sum(a == b for a, b in zip(g_rev.strip(), kp))
    return s_rev > s_fwd


def _line_bbox_from_rec(rec: Any) -> list[int] | None:
    """Extract `[x0, y0, x1, y1]` pixel bounding box from a Kraken `ocr_record`."""
    try:
        line_obj = getattr(rec, "line", None)
        pts = None
        if line_obj is not None:
            pts = getattr(line_obj, "boundary", None) or getattr(line_obj, "baseline", None)
        if not pts:
            pts = getattr(rec, "cuts", None)
        if pts and len(pts) > 0:
            xs, ys = [], []
            for pt in pts:
                if isinstance(pt, (list, tuple)) and len(pt) == 2 and isinstance(pt[0], (int, float)):
                    xs.append(int(pt[0]))
                    ys.append(int(pt[1]))
                elif isinstance(pt, (list, tuple)):
                    for sub in pt:
                        if isinstance(sub, (list, tuple)) and len(sub) == 2:
                            xs.append(int(sub[0]))
                            ys.append(int(sub[1]))
            if xs and ys:
                return [min(xs), min(ys), max(xs), max(ys)]
    except Exception:
        pass
    return None


def _cut_to_bbox(cut: Any) -> tuple[int, int, int, int] | None:
    """Convert a single Kraken `rec.cuts[i]` entry (polygon or 4-tuple) to `(x0, y0, x1, y1)`."""
    if not cut:
        return None
    try:
        if (
            isinstance(cut, (list, tuple))
            and len(cut) == 4
            and all(isinstance(v, (int, float)) for v in cut)
        ):
            x0, y0, x1, y1 = [int(round(float(v))) for v in cut]
            return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        xs: list[float] = []
        ys: list[float] = []
        for pt in cut:
            if isinstance(pt, (list, tuple)) and len(pt) == 2 and isinstance(pt[0], (int, float)):
                xs.append(float(pt[0]))
                ys.append(float(pt[1]))
        if xs and ys:
            return (int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys))))
    except Exception:
        return None
    return None


def _extract_char_and_word_boxes(
    rec: Any,
    line_bbox: list[int] | None,
    img_w: int,
    img_h: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Phase 5.3c: Derive exact character & word pixel bboxes from Kraken's CTC `rec.cuts`.

    Kraken CTC recognizers emit spiky 1-5 px peak polygons centered on each predicted character in
    logical reading order (LTR or RTL). Sorting cuts by visual X center lets us expand each CTC
    peak cleanly to midpoint boundaries between adjacent glyphs (capped at ~0.72 * median advance
    so spaces/margins never inflate edge characters) while preserving exact baseline-aligned Y spans.
    """
    pred = str(getattr(rec, "prediction", "") or "")
    cuts = getattr(rec, "cuts", None) or []
    confs = getattr(rec, "confidences", None) or []
    n = min(len(pred), len(cuts))
    if n <= 0:
        return [], []

    default_conf = float(np.mean(confs)) if len(confs) > 0 else 0.0
    raw_items: list[tuple[int, str, float, tuple[int, int, int, int], float]] = []
    for i in range(n):
        ch = pred[i]
        bb = _cut_to_bbox(cuts[i])
        if bb is None:
            continue
        cf = float(confs[i]) if i < len(confs) else default_conf
        cx = 0.5 * (bb[0] + bb[2])
        raw_items.append((i, ch, cf, bb, cx))
    if not raw_items:
        return [], []

    # Visual left-to-right order (handles LTR, RTL, and mixed-bidi identically!)
    vis = sorted(raw_items, key=lambda it: it[4])
    adj_gaps: list[float] = []
    all_gaps: list[float] = []
    for k in range(len(vis) - 1):
        g = vis[k + 1][4] - vis[k][4]
        if g >= 2.0:
            all_gaps.append(g)
            if abs(vis[k + 1][0] - vis[k][0]) == 1 and (not vis[k][1].isspace()) and (not vis[k + 1][1].isspace()):
                adj_gaps.append(g)
    if adj_gaps:
        med_adv = float(np.median(adj_gaps))
    elif all_gaps:
        med_adv = float(np.median(all_gaps))
    elif line_bbox and (line_bbox[2] - line_bbox[0]) > 4:
        med_adv = float(line_bbox[2] - line_bbox[0]) / max(1.0, float(n))
    else:
        med_adv = 12.0
    med_adv = float(np.clip(med_adv, 4.0, 96.0))
    max_half = 0.72 * med_adv
    edge_half = 0.54 * med_adv

    char_box_by_idx: dict[int, tuple[str, float, list[int]]] = {}
    for k, (idx_l, ch, cf, (cx0, cy0, cx1, cy1), cx) in enumerate(vis):
        if k > 0:
            mid_l = 0.5 * (vis[k - 1][4] + cx)
            bx0 = max(mid_l, cx - max_half)
        else:
            bx0 = cx - edge_half
        bx0 = min(bx0, float(cx0))

        if k < len(vis) - 1:
            mid_r = 0.5 * (cx + vis[k + 1][4])
            bx1 = min(mid_r, cx + max_half)
        else:
            bx1 = cx + edge_half
        bx1 = max(bx1, float(cx1))

        x0 = max(0, min(img_w - 1, int(round(bx0))))
        x1 = max(x0 + 3, min(img_w, int(round(bx1))))
        if (cy1 - cy0) >= 6:
            y0, y1 = max(0, cy0), min(img_h, cy1)
        elif line_bbox is not None and len(line_bbox) == 4:
            y0, y1 = max(0, int(line_bbox[1])), min(img_h, int(line_bbox[3]))
        else:
            y0, y1 = max(0, cy0), min(img_h, max(cy0 + 6, cy1))
        char_box_by_idx[idx_l] = (ch, cf, [x0, y0, x1, y1])

    chars_out: list[dict[str, Any]] = []
    words_out: list[dict[str, Any]] = []
    cur_chars: list[str] = []
    cur_confs: list[float] = []
    cur_boxes: list[list[int]] = []

    def _flush_word() -> None:
        if not cur_chars:
            return
        w_txt = "".join(cur_chars)
        w_conf = round(float(np.mean(cur_confs)), 4) if cur_confs else round(default_conf, 4)
        if cur_boxes:
            wb = [
                min(b[0] for b in cur_boxes),
                min(b[1] for b in cur_boxes),
                max(b[2] for b in cur_boxes),
                max(b[3] for b in cur_boxes),
            ]
        else:
            wb = line_bbox
        words_out.append({"text": w_txt, "conf": w_conf, "bbox": wb})
        cur_chars.clear()
        cur_confs.clear()
        cur_boxes.clear()

    for i in range(n):
        ch = pred[i]
        if ch.isspace():
            _flush_word()
            continue
        item = char_box_by_idx.get(i)
        if item is not None:
            _, cf, bb = item
            chars_out.append({"c": ch, "conf": round(cf, 3), "bbox": bb})
            cur_chars.append(ch)
            cur_confs.append(cf)
            cur_boxes.append(bb)
        else:
            cur_chars.append(ch)
            cur_confs.append(float(confs[i]) if i < len(confs) else default_conf)
    _flush_word()
    return chars_out, words_out


def _align_mat_to_codec(mat: np.ndarray, id_to_char: dict[int, str]) -> np.ndarray:
    if mat.ndim == 3:
        mat = mat[0]
    expected_c = len(id_to_char) + 1
    if mat.shape[0] != expected_c and mat.shape[1] == expected_c:
        mat = mat.T
    return mat


def _logits_to_probs(raw_out: Any, id_to_char: dict[int, str]) -> np.ndarray | None:
    """Convert raw Kraken CTC outputs (either probabilities or unnormalized logits) to `(C, T)` probs."""
    if raw_out is None:
        return None
    if hasattr(raw_out, "detach"):
        arr = raw_out.detach().float().cpu().numpy()
    else:
        arr = np.asarray(raw_out, dtype=np.float32)
    if arr.size == 0:
        return None
    mat = _align_mat_to_codec(arr.astype(np.float32, copy=False), id_to_char)
    if mat.ndim != 2 or mat.shape[1] == 0:
        return None
    # Unnormalized logits (as emitted by Kraken 7 PPOCRv6Model return_logits=True) have negatives or >1 values
    if float(mat.min()) < -1e-4 or float(mat.max()) > 1.05:
        shifted = mat - mat.max(axis=0, keepdims=True)
        probs = np.exp(shifted)
        probs /= np.clip(probs.sum(axis=0, keepdims=True), 1e-8, None)
        return probs.astype(np.float32, copy=False)
    return mat


def _project_probs_to_target_vocab(
    probs_src: np.ndarray,
    src_i2c: dict[int, str],
    dst_i2c: dict[int, str],
    target_t: int,
) -> np.ndarray:
    """Project a secondary model's `(C_src, T_src)` softmax matrix onto `(C_dst, target_t)` for log-prob ensembling."""
    c_dst = len(dst_i2c) + 1
    dst_c2i = {ch: idx for idx, ch in dst_i2c.items()}

    # Linearly resample time axis if widths differ slightly (rare; usually identical on same line crop)
    if probs_src.shape[1] != target_t and probs_src.shape[1] > 0 and target_t > 0:
        x_old = np.linspace(0.0, 1.0, probs_src.shape[1], dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, target_t, dtype=np.float32)
        resampled = np.empty((probs_src.shape[0], target_t), dtype=np.float32)
        for ci in range(probs_src.shape[0]):
            resampled[ci] = np.interp(x_new, x_old, probs_src[ci])
        probs_src = resampled

    out = np.full((c_dst, target_t), 1e-6, dtype=np.float32)
    out[0] = np.clip(probs_src[0], 1e-6, 1.0)
    for src_id, ch in src_i2c.items():
        if src_id >= probs_src.shape[0]:
            continue
        dst_id = dst_c2i.get(ch)
        if dst_id is not None:
            out[dst_id] += probs_src[src_id]
    col_sums = out.sum(axis=0, keepdims=True)
    out /= np.clip(col_sums, 1e-8, None)
    return out


def _compute_file_provenance(path_str: str) -> dict[str, Any]:
    """Compute compact cryptographic + timestamp provenance for a Kraken checkpoint file."""
    p = Path(path_str)
    if not path_str or not p.exists():
        return {"filename": p.name if path_str else "", "exists": False}
    st = p.stat()
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return {
        "filename": p.name,
        "resolved_path": str(p.resolve()),
        "sha256_12": h.hexdigest()[:12],
        "size_bytes": int(st.st_size),
        "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
        "exists": True,
    }


def _resolve_seg_device(requested: str) -> tuple[str, str]:
    """Resolve optional BLLA segmentation device.

    CRITICAL: When `requested` is `"cpu"` (the default), this NEVER touches `torch.cuda`,
    guaranteeing 0% GPU/ROCm driver contact when the GPU is busy with other workloads.
    """
    norm = (requested or "cpu").strip().lower()
    if norm in {"rocm", "gpu", "cuda"}:
        norm = "cuda:0"
    if not norm.startswith("cuda"):
        return "cpu", ""
    try:
        if torch.cuda.is_available():
            return norm, ""
        return "cpu", "torch.cuda.is_available() is False"
    except Exception as exc:
        return "cpu", f"cuda check error: {exc}"


class WarmKrakenServer:
    def __init__(self, max_models: int = 4, threads: int = 8) -> None:
        self.max_models = max_models
        self.threads = max(1, int(threads))
        self.models_cache: OrderedDict[str, tuple[Any, dict[int, str], bool]] = OrderedDict()
        self.seg_models_cache: dict[str, Any] = {}
        self.lm_cache: dict[tuple[str, str, str], HistoricalLanguageModel] = {}
        self.rtl_rev_cache: dict[str, bool] = {}
        self.file_prov_cache: dict[str, dict[str, Any]] = {}
        try:
            self.kraken_version = importlib.metadata.version("kraken")
        except Exception:
            self.kraken_version = "unknown"

    def get_file_provenance(self, path_str: str) -> dict[str, Any]:
        if not path_str:
            return {}
        if path_str not in self.file_prov_cache:
            self.file_prov_cache[path_str] = _compute_file_provenance(path_str)
        return dict(self.file_prov_cache[path_str])

    def get_seg_model(self, seg_path: str) -> Any | None:
        if not seg_path or not Path(seg_path).exists():
            return None
        if seg_path in self.seg_models_cache:
            return self.seg_models_cache[seg_path]
        seg_net = vgsl.TorchVGSLModel.load_model(seg_path)
        self.seg_models_cache[seg_path] = seg_net
        return seg_net

    def get_model(self, model_path: str, rec_device: str = "cpu") -> tuple[Any, dict[int, str], bool, str, str]:
        is_v7 = model_path.lower().endswith(".safetensors")
        eff_rec_dev, rec_dev_fb = _resolve_seg_device(rec_device) if is_v7 else ("cpu", "")
        cache_key = f"{model_path}@@{eff_rec_dev}"
        if cache_key in self.models_cache:
            self.models_cache.move_to_end(cache_key)
            net, i2c, v7_flag = self.models_cache[cache_key]
            return net, i2c, v7_flag, eff_rec_dev, rec_dev_fb
        if is_v7:
            from kraken.configs import RecognitionInferenceConfig
            from kraken.models import load_models

            nets = load_models(model_path, tasks=["recognition"])
            if not nets:
                raise RuntimeError(f"No recognition model found in {model_path}")
            net = nets[0]
            use_gpu = eff_rec_dev.startswith("cuda")
            net.prepare_for_inference(
                RecognitionInferenceConfig(
                    accelerator="gpu" if use_gpu else "cpu",
                    device=1 if use_gpu else "auto",
                    precision="32-true",
                    num_threads=self.threads,
                    num_line_workers=0,
                    batch_size=16 if use_gpu else 8,
                    return_logits=True,
                )
            )
            i2c = _build_id_to_char(getattr(net, "codec", None))
        else:
            net = models.load_any(model_path)
            i2c = _build_id_to_char(net.codec)
        self.models_cache[cache_key] = (net, i2c, is_v7)
        while len(self.models_cache) > self.max_models:
            self.models_cache.popitem(last=False)
        return net, i2c, is_v7, eff_rec_dev, rec_dev_fb

    def get_lm(self, script: str, lex_json: str, bg_json: str) -> HistoricalLanguageModel | None:
        if not lex_json or not Path(lex_json).exists():
            return None
        key = (script, lex_json, bg_json or "")
        if key in self.lm_cache:
            return self.lm_cache[key]
        raw_lex = json.loads(Path(lex_json).read_text(encoding="utf-8"))
        wf = raw_lex.get("word_freqs") if isinstance(raw_lex, dict) and "word_freqs" in raw_lex else raw_lex
        bgs = raw_lex.get("bigram_freqs") if isinstance(raw_lex, dict) else None
        if bg_json and Path(bg_json).exists():
            bgs = json.loads(Path(bg_json).read_text(encoding="utf-8"))
        lm = HistoricalLanguageModel(wf, script=script, bigram_freqs=bgs)
        self.lm_cache[key] = lm
        return lm

    def handle_ocr(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        img_path = Path(os.path.expanduser(str(req["image_path"])))
        model_path = os.path.expanduser(str(req["model_path"]))
        seg_model_path = os.path.expanduser(str(req.get("seg_model_path") or "").strip())
        ens_path = os.path.expanduser(str(req.get("ensemble_model_path") or "").strip())
        ens_weight = float(req.get("ensemble_weight", 0.45))
        script = str(req.get("script") or "hebrew").strip().lower()
        rtl = bool(req.get("rtl", True))
        legacy_seg = bool(req.get("legacy_segment", False))
        decode_mode = str(req.get("decode_mode") or "greedy").strip().lower()
        beam_width = int(req.get("beam_width", 16))
        alpha_word = float(req.get("alpha_word", 0.50))
        gamma_char = float(req.get("gamma_char", 0.13))
        beta_space = float(req.get("beta_space", 1.10))
        alpha_bigram = float(req.get("alpha_bigram", 0.45))

        req_rec_dev = str(req.get("rec_device") or "cpu").strip().lower()
        rec_model, id_to_char, is_v7, eff_rec_dev, rec_dev_fallback = self.get_model(model_path, rec_device=req_rec_dev)
        if ens_path and Path(ens_path).exists():
            ens_model, ens_i2c, ens_is_v7, _, _ = self.get_model(ens_path, rec_device=req_rec_dev)
        else:
            ens_model, ens_i2c, ens_is_v7 = None, None, False
        lm = (
            self.get_lm(script, str(req.get("lexicon_json") or ""), str(req.get("bigrams_json") or ""))
            if (decode_mode == "beam" and id_to_char)
            else None
        )

        im = Image.open(img_path).convert("RGB")
        seg_dir = "horizontal-rl" if rtl else "horizontal-lr"
        bdir = "R" if rtl else "L"
        req_seg_dev = str(req.get("seg_device") or "cpu").strip().lower()
        eff_seg_dev, seg_dev_fallback = _resolve_seg_device(req_seg_dev)

        if legacy_seg:
            bw = binarization.nlbin(im)
            seg = pageseg.segment(bw, text_direction=seg_dir)
            rec_im = bw
            eff_seg_dev = "cpu"
        elif script in {"sanskrit", "devanagari"}:
            pothi_seg = _segment_devanagari_pothi(im, str(img_path))
            if pothi_seg is not None:
                seg = pothi_seg
                eff_seg_dev = "cpu"
            else:
                seg = blla.segment(im, text_direction=seg_dir, device=eff_seg_dev)
            rec_im = im
        else:
            seg_net = self.get_seg_model(seg_model_path) if seg_model_path else None
            if seg_net is not None:
                seg = blla.segment(im, model=seg_net, text_direction=seg_dir, device=eff_seg_dev)
            else:
                seg = blla.segment(im, text_direction=seg_dir, device=eff_seg_dev)
            rec_im = im

        # Extract BLLA region polygons for downstream multi-stream / catena layout awareness
        regions_out: list[dict[str, Any]] = []
        raw_regions = getattr(seg, "regions", None) or {}
        if isinstance(raw_regions, dict):
            for rtype, rlist in raw_regions.items():
                for reg_obj in (rlist or []):
                    bpts = getattr(reg_obj, "boundary", None) or []
                    if bpts and len(bpts) >= 3:
                        xs_r = [int(p[0]) for p in bpts]
                        ys_r = [int(p[1]) for p in bpts]
                        regions_out.append({
                            "id": str(getattr(reg_obj, "id", "") or ""),
                            "type": str(rtype),
                            "bbox": [min(xs_r), min(ys_r), max(xs_r), max(ys_r)],
                            "boundary": [[int(p[0]), int(p[1])] for p in bpts],
                        })

        def _line_region_id(rec: Any) -> str:
            line_obj = getattr(rec, "line", None)
            regs = getattr(line_obj, "regions", None) if line_obj is not None else None
            if regs and isinstance(regs, (list, tuple)):
                return str(regs[0] or "")
            return ""

        # Run primary recognizer and collect raw CTC lattices + exact per-char/word boxes (Phase 5.3c / Wave 6)
        img_w, img_h = im.size
        prim_records: list[tuple[str, float, list[int] | None, np.ndarray | None, list[dict[str, Any]], list[dict[str, Any]], str]] = []
        if is_v7:
            if hasattr(rec_model, "_inf_config") and rec_model._inf_config is not None:
                rec_model._inf_config.bidi_reordering = bdir
                rec_model._inf_config.return_logits = True
            for rec in rec_model.predict(rec_im, seg):
                k_pred = str(rec.prediction or "").strip()
                k_conf = float(np.mean(rec.confidences)) if getattr(rec, "confidences", None) else 0.0
                bbox = _line_bbox_from_rec(rec)
                c_boxes, w_boxes = _extract_char_and_word_boxes(rec, bbox, img_w, img_h)
                raw_logits = getattr(rec, "logits", None)
                mat = _logits_to_probs(raw_logits, id_to_char) if (raw_logits is not None and id_to_char) else None
                prim_records.append((k_pred, k_conf, bbox, mat, c_boxes, w_boxes, _line_region_id(rec)))
        else:
            for rec in rpred.rpred(rec_model, rec_im, seg, bidi_reordering=bdir):
                k_pred = str(rec.prediction or "").strip()
                k_conf = float(np.mean(rec.confidences)) if getattr(rec, "confidences", None) else 0.0
                bbox = _line_bbox_from_rec(rec)
                c_boxes, w_boxes = _extract_char_and_word_boxes(rec, bbox, img_w, img_h)
                raw_out = getattr(rec_model, "outputs", None)
                mat = _logits_to_probs(raw_out, id_to_char) if raw_out is not None else None
                prim_records.append((k_pred, k_conf, bbox, mat, c_boxes, w_boxes, _line_region_id(rec)))

        # Optional 2nd-model CTC log-probability ensembling on the exact same segmentation lines!
        ens_mats: list[np.ndarray | None] = [None] * len(prim_records)
        if ens_model is not None and ens_i2c is not None and prim_records:
            if ens_is_v7:
                if hasattr(ens_model, "_inf_config") and ens_model._inf_config is not None:
                    ens_model._inf_config.bidi_reordering = bdir
                    ens_model._inf_config.return_logits = True
                for idx, rec2 in enumerate(ens_model.predict(rec_im, seg)):
                    if idx >= len(ens_mats):
                        break
                    raw2 = getattr(rec2, "logits", None)
                    if raw2 is not None:
                        ens_mats[idx] = _logits_to_probs(raw2, ens_i2c)
            else:
                for idx, rec2 in enumerate(rpred.rpred(ens_model, rec_im, seg, bidi_reordering=bdir)):
                    if idx >= len(ens_mats):
                        break
                    raw2 = getattr(ens_model, "outputs", None)
                    if raw2 is not None:
                        ens_mats[idx] = _logits_to_probs(raw2, ens_i2c)

        rtl_rev = self.rtl_rev_cache.get(model_path)
        lines_out: list[dict[str, Any]] = []
        final_lines: list[str] = []
        greedy_lines: list[str] = []
        confs: list[float] = []
        changed_lines = 0
        total_uncertain = 0
        entropies: list[float] = []
        norm_entropies: list[float] = []

        for idx, (k_pred, k_conf, bbox, mat, c_boxes, w_boxes, reg_id) in enumerate(prim_records):
            if mat is None or (decode_mode != "beam" and ens_mats[idx] is None):
                if mat is not None:
                    e_cur = _ctc_mod.compute_ctc_entropy(mat)
                    if e_cur["active_frames"] > 0:
                        entropies.append(e_cur["mean_entropy"])
                        norm_entropies.append(e_cur["norm_entropy"])
                if k_pred:
                    final_lines.append(k_pred)
                    greedy_lines.append(k_pred)
                    confs.append(k_conf)
                    lines_out.append({
                        "text": k_pred,
                        "greedy": k_pred,
                        "conf": round(k_conf, 4),
                        "bbox": bbox,
                        "region_id": reg_id,
                        "words": w_boxes,
                        "chars": c_boxes,
                        "changed": False,
                        "uncertain_chars": [],
                    })
                continue

            if rtl_rev is None and len(k_pred) >= 4:
                rtl_rev = _detect_rtl_reverse(mat, id_to_char, k_pred)
                self.rtl_rev_cache[model_path] = rtl_rev
            use_rev = bool(rtl_rev) if rtl_rev is not None else rtl

            work_mat = mat
            # Fuse 2nd model via geometric-mean (log-prob) averaging if present!
            mat2 = ens_mats[idx]
            if mat2 is not None and ens_i2c is not None and mat.shape[1] > 0:
                proj2 = _project_probs_to_target_vocab(mat2, ens_i2c, id_to_char, mat.shape[1])
                w1 = max(0.05, min(0.95, 1.0 - ens_weight))
                w2 = 1.0 - w1
                log_fused = w1 * np.log(np.clip(mat, 1e-7, 1.0)) + w2 * np.log(np.clip(proj2, 1e-7, 1.0))
                log_fused -= log_fused.max(axis=0, keepdims=True)
                fused = np.exp(log_fused)
                fused /= np.clip(fused.sum(axis=0, keepdims=True), 1e-8, None)
                work_mat = fused.astype(np.float32)

            if decode_mode == "beam":
                dec = ctc_prefix_beam_decode(
                    work_mat,
                    id_to_char,
                    lm=lm,
                    rtl_reverse=use_rev,
                    beam_width=beam_width,
                    alpha_word=alpha_word,
                    gamma_char=gamma_char,
                    beta_space=beta_space,
                    alpha_bigram=alpha_bigram,
                )
            else:
                # Greedy decode on fused lattice
                dec = ctc_prefix_beam_decode(
                    work_mat,
                    id_to_char,
                    lm=None,
                    rtl_reverse=use_rev,
                    beam_width=1,
                )

            g_txt = dec["greedy_text"].strip()
            b_txt = (dec["text"] if decode_mode == "beam" else dec["greedy_text"]).strip()
            # Keep Kraken's native calibrated character confidence (avoids space-frame deflation!)
            conf = float(k_conf) if k_conf > 0.0 else float(dec["greedy_conf"] or 0.0)
            if b_txt != g_txt:
                changed_lines += 1
            total_uncertain += len(dec["uncertain_chars"])
            if float(dec.get("ctc_entropy") or 0.0) > 0.0:
                entropies.append(float(dec["ctc_entropy"]))
                norm_entropies.append(float(dec.get("ctc_norm_entropy") or 0.0))
            if b_txt:
                final_lines.append(b_txt)
            if g_txt:
                greedy_lines.append(g_txt)
            if b_txt or g_txt:
                confs.append(conf)
                # Preserve exact word bboxes when word count matches, even after 1-char beam edits!
                out_words = w_boxes
                b_toks = [w for w in b_txt.split() if w]
                if b_toks and w_boxes and len(b_toks) == len(w_boxes):
                    out_words = [
                        {"text": tok, "conf": wb.get("conf", round(conf, 4)), "bbox": wb.get("bbox", bbox)}
                        for tok, wb in zip(b_toks, w_boxes)
                    ]
                elif b_toks and (not w_boxes or b_txt != k_pred):
                    out_words = [{"text": tok, "conf": round(conf, 4), "bbox": bbox} for tok in b_toks]
                lines_out.append({
                    "text": b_txt,
                    "greedy": g_txt,
                    "conf": round(conf, 4),
                    "ctc_entropy": float(dec.get("ctc_entropy") or 0.0),
                    "ctc_norm_entropy": float(dec.get("ctc_norm_entropy") or 0.0),
                    "bbox": bbox,
                    "region_id": reg_id,
                    "words": out_words,
                    "chars": c_boxes,
                    "changed": b_txt != g_txt,
                    "uncertain_chars": dec["uncertain_chars"][:12],
                })

        provenance: dict[str, Any] = {
            "kraken_version": self.kraken_version,
            "torch_version": torch.__version__,
            "seg_device_requested": req_seg_dev,
            "seg_device_used": eff_seg_dev,
            "seg_device_fallback": seg_dev_fallback,
            "rec_device_requested": req_rec_dev,
            "rec_device_used": eff_rec_dev,
            "rec_device_fallback": rec_dev_fallback,
            "rec_model": self.get_file_provenance(model_path),
            "ensemble_model": self.get_file_provenance(ens_path) if ens_path else None,
            "seg_model": (
                self.get_file_provenance(seg_model_path)
                if seg_model_path
                else {"filename": "blla.mlmodel (stock)", "sha256_12": "", "exists": True}
            ),
            "decode_mode": decode_mode,
            "ocr_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

        return {
            "ok": True,
            "text": "\n".join(final_lines),
            "greedy_text": "\n".join(greedy_lines),
            "mean_conf": round(float(np.mean(confs)) if confs else 0.0, 4),
            "mean_ctc_entropy": round(float(np.mean(entropies)) if entropies else 0.0, 4),
            "mean_ctc_norm_entropy": round(float(np.mean(norm_entropies)) if norm_entropies else 0.0, 4),
            "line_count": len(lines_out),
            "changed_lines": changed_lines,
            "total_uncertain_chars": total_uncertain,
            "rtl_reverse": rtl_rev,
            "sec": round(time.perf_counter() - t0, 3),
            "page_size": [img_w, img_h],
            "regions": regions_out,
            "lines": lines_out,
            "provenance": provenance,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(max(1, args.threads))

    srv = WarmKrakenServer(max_models=4, threads=args.threads)
    # Signal ready on stdout (0 GPU calls at startup so busy GPUs stay untouched!)
    _REAL_STDOUT.write(
        json.dumps(
            {
                "ok": True,
                "ready": True,
                "pid": os.getpid(),
                "kraken_version": srv.kraken_version,
                "torch_version": torch.__version__,
            }
        )
        + "\n"
    )
    _REAL_STDOUT.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd", "ocr")
            if cmd == "quit":
                _REAL_STDOUT.write(json.dumps({"ok": True, "bye": True}) + "\n")
                _REAL_STDOUT.flush()
                break
            if cmd == "ping":
                _REAL_STDOUT.write(json.dumps({"ok": True, "pong": True, "models": list(srv.models_cache.keys())}) + "\n")
                _REAL_STDOUT.flush()
                continue
            resp = srv.handle_ocr(req)
        except Exception as exc:
            resp = {"ok": False, "error": str(exc), "trace": traceback.format_exc()[-600:]}
        _REAL_STDOUT.write(json.dumps(resp, ensure_ascii=False) + "\n")
        _REAL_STDOUT.flush()


if __name__ == "__main__":
    main()
