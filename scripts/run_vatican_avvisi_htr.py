#!/usr/bin/env python3
"""Vatican Apostolic Library (DigiVatLib) *Avvisi di Roma / Urbino* (`Urb.lat.1038–1113`, 1554–1648).

Production Layer 1 Diplomatic HTR pipeline supporting both single-volume pilot inspection
and dual-GPU (`--gpu 0` + `--gpu 1`) parallel batch processing across all 75 volumes.

Empirical safeguards baked in from Phase 0 + 16-page Volume 1 pilot QC:
  1. Ephemeral in-memory DigiVatLib circular watermark suppression (`VaticanWatermarkSuppressor V3`)
     + bottom copyright footer crop (`4.5%`), with immediate post-volume temp cleanup so
     watermark-suppressed archival scans NEVER persist on disk (`OCR_ONLY_WATERMARK_NOTICE`).
  2. Spine-anchored `ArchivalPageMasker v3` (`archival_page_masker_v3.onnx`) line filtering with
     zero-crossing safety guard — surgically eliminates facing-page gutter bleed-in stubs while
     preserving 100% of primary-page lines (even when thick-book fore-edges sit opposite the spine).
  3. Non-text DigiVatLib capture skip (`piatto.*`, `dorso`, `taglio.*`, `colorchecker`,
     `scala.millimetrica`) while preserving flyleaves (`risguardia.*`, `controguardia.*`, `Ir..IVv`).
  4. Automatic landscape double-page spread splitter (`W > H * 1.15`, e.g. the 10 B&W microfilm
     volumes `Urb.lat.1055, 1067–1070, 1086, 1093, 1100, 1109, 1113`) into ordered `L` then `R` halves.
  5. Automatic ±90° sideways postal-docket rescue for sparse wrapper endorsements (`<= 6` lines,
     low confidence or near-vertical baselines).
  6. Strict Layer 1 provenance (`human_verified: false`, `cache_only_no_image_redistribution: true`,
     exact IIIF canvas URI, DigiVatLib viewer URL, model SHA-256, and per-page QC metrics).

Usage:
  # Volume 1 single-volume run & inspection:
  .venv\\Scripts\\python.exe scripts/run_vatican_avvisi_htr.py --volumes MSS_Urb.lat.1038.pt.A --gpu 0

  # Dual-GPU parallel run across all downloaded volumes (shard 0/2 on GPU 0, shard 1/2 on GPU 1):
  .venv\\Scripts\\python.exe scripts/run_vatican_avvisi_htr.py --all-downloaded --gpu 0 --shard 0/2
  .venv\\Scripts\\python.exe scripts/run_vatican_avvisi_htr.py --all-downloaded --gpu 1 --shard 1/2
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.ocr.page_masker import ArchivalPageMasker, PageMaskPrediction
from rediscover.ocr.vatican_watermark import (
    VaticanWatermarkSuppressor,
    is_vatican_watermark_text,
)

CORPUS_ROOT = ROOT / "data/corpora_htr/vatican_avvisi_urblat"
EXPORT_ROOT = ROOT / "data/exports/vatican_avvisi_urblat"
TMP_ROOT = ROOT / "data/eval/_tmp_vatican_htr_ephemeral"
CATALOG_FP = CORPUS_ROOT / "catalog_avvisi_urblat.json"

DEFAULT_SEG_MODEL = "~/kraken-models/blla_wave10_commercial.mlmodel"
DEFAULT_REC_MODEL = "~/kraken-models/european_vernacular_em_ppocrv6_ft.safetensors"

SKIP_LABEL_PREFIXES = (
    "piatto.",
    "dorso",
    "taglio.",
    "colorchecker",
    "scala.millimetrica",
)


def win_to_wsl(p: Path | str) -> str:
    s = str(Path(p).resolve())
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"
    return s.replace("\\", "/")


def is_binding_or_calibration_label(label: str) -> bool:
    low = (label or "").strip().lower()
    return any(low.startswith(pref) for pref in SKIP_LABEL_PREFIXES)


def _extract_manifest_canvases(mf: dict[str, Any]) -> list[dict[str, Any]]:
    seqs = mf.get("sequences") or []
    raw_canvases = (seqs[0].get("canvases") or []) if seqs else (mf.get("items") or [])
    out: list[dict[str, Any]] = []
    for idx, c in enumerate(raw_canvases):
        label = str(c.get("label") or f"{idx + 1}")
        cid = str(c.get("@id") or c.get("id") or "")
        svc = ""
        imgs = c.get("images") or []
        if imgs:
            res = imgs[0].get("resource") or {}
            sv = res.get("service")
            if isinstance(sv, list) and sv:
                sv = sv[0]
            if isinstance(sv, dict):
                svc = str(sv.get("@id") or sv.get("id") or "")
        out.append({
            "canvas_idx": idx,
            "canvas_label": label,
            "canvas_id": cid,
            "service_id": svc,
            "width": int(c.get("width") or 0),
            "height": int(c.get("height") or 0),
        })
    return out


def _detect_landscape_spread_gutter(gray: np.ndarray) -> int:
    """Find the vertical gutter x-coordinate in the central 35%..65% band of a landscape spread."""
    h, w = gray.shape[:2]
    x0, x1 = int(w * 0.38), int(w * 0.62)
    band = gray[int(h * 0.08) : int(h * 0.92), x0:x1]
    # Dark gutter line in microfilm or white margin valley: pick column with lowest edge activity
    col_mean = band.mean(axis=0)
    # Smooth over 15px window
    k = np.ones(15, dtype=np.float32) / 15.0
    sm = np.convolve(col_mean, k, mode="same")
    # Dark spine crease has minimum intensity; if microfilm is mostly uniform, stick near center
    if float(sm.max() - sm.min()) > 18.0:
        return x0 + int(np.argmin(sm))
    return w // 2


def _prep_volume_pages(
    shelf_id: str,
    canvases: list[dict[str, Any]],
    todo_indices: set[int],
    tmp_dir: Path,
    *,
    prep_workers: int = 4,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    """CPU-side watermark suppression + PageMasker v3 + spread split for all todo canvases."""
    img_dir = CORPUS_ROOT / shelf_id / "images"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    masker = ArchivalPageMasker()
    wm = VaticanWatermarkSuppressor()

    work_items: list[dict[str, Any]] = []
    skipped_meta: dict[int, dict[str, Any]] = {}
    t0 = time.time()

    # Load images + watermark suppress + mask sequentially or lightly threaded (ONNX/cv2 already multithreaded)
    todo_list = [c for c in canvases if c["canvas_idx"] in todo_indices]
    for k, c in enumerate(todo_list, 1):
        cidx = c["canvas_idx"]
        lbl = c["canvas_label"]
        img_fp = img_dir / f"p{cidx:04d}.jpg"
        if is_binding_or_calibration_label(lbl):
            skipped_meta[cidx] = {
                **c,
                "skipped_reason": "binding_or_calibration_scan",
            }
            continue
        if not img_fp.exists():
            skipped_meta[cidx] = {
                **c,
                "skipped_reason": "missing_image",
            }
            continue

        bgr = cv2.imread(str(img_fp))
        if bgr is None or bgr.size == 0:
            skipped_meta[cidx] = {**c, "skipped_reason": "corrupt_image"}
            continue
        oh, ow = bgr.shape[:2]

        # Narrow DigiVatLib binding guard strip (e.g. 397x5000)
        if min(ow, oh) / float(max(ow, oh)) < 0.25:
            skipped_meta[cidx] = {
                **c,
                "orig_size": [ow, oh],
                "skipped_reason": "narrow_binding_stub",
            }
            continue

        is_landscape_spread = ow > int(oh * 1.15)
        pil_raw = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        if is_landscape_spread:
            # 10 B&W microfilm double-page volumes: crop 4.5% bottom footer, split cleanly L then R
            crop_y = int(oh * 0.955)
            bgr_c = bgr[:crop_y, :, :]
            gray_c = cv2.cvtColor(bgr_c, cv2.COLOR_BGR2GRAY)
            gx = _detect_landscape_spread_gutter(gray_c)
            pad = min(24, int(ow * 0.015))
            halves = [
                ("L", bgr_c[:, : min(ow, gx + pad)]),
                ("R", bgr_c[:, max(0, gx - pad) :]),
            ]
            sub_entries = []
            for side_tag, sub_bgr in halves:
                sub_pil = Image.fromarray(cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2RGB))
                # Watermark suppressor safely skips 1-bit B&W via min_gain/min_corr
                clean_im, wm_meta = wm.suppress(sub_pil, crop_footer=False)
                clean_fp = tmp_dir / f"p{cidx:04d}_{side_tag}.jpg"
                clean_im.save(clean_fp, quality=93)
                sub_entries.append({
                    "half": side_tag,
                    "clean_path": str(clean_fp),
                    "clean_path_wsl": win_to_wsl(clean_fp),
                    "clean_size": [clean_im.width, clean_im.height],
                    "wm_applied": wm_meta.applied,
                    "wm_gain": wm_meta.gain,
                    "wm_corr": wm_meta.corr,
                })
            work_items.append({
                **c,
                "orig_size": [ow, oh],
                "is_double_spread": True,
                "gutter_x": int(gx),
                "halves": sub_entries,
            })
        else:
            # Standard portrait color folio: PageMasker v3 + WatermarkSuppressor V3
            pred = masker.predict(bgr)
            clean_im, wm_meta = wm.suppress(pil_raw, crop_footer=True)
            clean_fp = tmp_dir / f"p{cidx:04d}.jpg"
            clean_im.save(clean_fp, quality=93)
            # Save lightweight float16 probs for exact post-HTR spine-anchored line filtering
            mask_fp = tmp_dir / f"p{cidx:04d}_mask.npz"
            np.savez_compressed(
                mask_fp,
                probs=pred.probs.astype(np.float16),
                class_map=pred.class_map.astype(np.uint8),
            )
            work_items.append({
                **c,
                "orig_size": [ow, oh],
                "is_double_spread": False,
                "clean_path": str(clean_fp),
                "clean_path_wsl": win_to_wsl(clean_fp),
                "clean_size": [clean_im.width, clean_im.height],
                "mask_npz": str(mask_fp),
                "mask_meta": {
                    "layout_type": pred.layout_type,
                    "primary_bbox": list(pred.primary_bbox),
                    "class_fractions": pred.class_fractions,
                    "has_artifact": pred.has_artifact,
                    "has_bleed": pred.has_bleed,
                    "safe_to_strip_bleed": pred.safe_to_strip_bleed,
                    "spine_x_norm": pred.spine_x_norm,
                    "bleed_side": pred.bleed_side,
                },
                "wm_meta": {
                    "applied": wm_meta.applied,
                    "gain": wm_meta.gain,
                    "corr": wm_meta.corr,
                    "dx": wm_meta.dx,
                    "dy": wm_meta.dy,
                    "banner_crop_y": wm_meta.banner_crop_y,
                    "skipped_reason": wm_meta.skipped_reason,
                },
            })

        if k % 100 == 0 or k == len(todo_list):
            el = time.time() - t0
            print(
                f"  [PREP {shelf_id}] {k}/{len(todo_list)} ({k / max(el, 0.1):.1f} pp/s) | "
                f"active={len(work_items)} skipped={len(skipped_meta)}",
                flush=True,
            )

    return work_items, skipped_meta


WSL_WORKER_CODE = r'''#!/usr/bin/env python3
"""Warm single-GPU Kraken 7 BLLA + PP-OCRv6 worker for Vatican Avvisi."""
import hashlib, json, math, os, sys, time, unicodedata
from pathlib import Path
from PIL import Image
import torch
from kraken import blla
from kraken.configs import RecognitionInferenceConfig
from kraken.containers import Segmentation
from kraken.lib import vgsl
from kraken.models import load_models

SPEC_PATH = Path(sys.argv[1])
spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
raw_jsonl = Path(spec["raw_jsonl_wsl"])

done_ids = set()
if raw_jsonl.exists():
    for ln in raw_jsonl.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                done_ids.add(int(json.loads(ln)["canvas_idx"]))
            except Exception:
                pass

items = [it for it in spec["items"] if int(it["canvas_idx"]) not in done_ids]
print(f"[WSL GPU={spec['gpu']} | {spec['shelf_id']}] total={len(spec['items'])} done={len(done_ids)} todo={len(items)}", flush=True)
if not items:
    raise SystemExit(0)

seg_path = os.path.expanduser(spec["seg_model"])
rec_path = os.path.expanduser(spec["rec_model"])
rec_sha = hashlib.sha256(Path(rec_path).read_bytes()).hexdigest()[:12]
seg_sha = hashlib.sha256(Path(seg_path).read_bytes()).hexdigest()[:12]

seg_net = vgsl.TorchVGSLModel.load_model(seg_path)
rec_net = load_models(rec_path, tasks=["recognition"])[0]
rec_net.prepare_for_inference(
    RecognitionInferenceConfig(accelerator="cuda", device=1, precision="32-true", batch_size=12)
)


def _decode_seg_chunk(im: Image.Image, seg):
    lines = []
    for idx, rec in enumerate(rec_net.predict(im, seg)):
        bl = seg.lines[idx].baseline if idx < len(seg.lines) else (rec.baseline or [])
        bnd = seg.lines[idx].boundary if idx < len(seg.lines) else []
        xs = [pt[0] for pt in (bnd or bl)]
        ys = [pt[1] for pt in (bnd or bl)]
        bbox = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))] if xs and ys else [0, 0, 0, 0]
        confs = list(rec.confidences) if rec.confidences is not None else []
        mean_c = float(sum(confs) / len(confs)) if confs else 0.0
        txt = unicodedata.normalize("NFC", (rec.prediction or "").strip())
        lines.append({
            "text": txt,
            "conf": round(mean_c, 4),
            "bbox": bbox,
            "baseline": [[int(x), int(y)] for x, y in bl],
        })
    return lines


def _recognize_pil(im: Image.Image):
    try:
        seg = blla.segment(im, model=seg_net, device="cuda:0")
        if not seg.lines:
            return []
        return _decode_seg_chunk(im, seg)
    except Exception as exc:
        if "out of memory" not in str(exc).lower():
            raise
        torch.cuda.empty_cache()
        # OOM-safe fallback: downscale huge scan if needed and decode in small 4-line chunks
        w, h = im.size
        im_safe = im.resize((int(w * 0.75), int(h * 0.75)), Image.Resampling.LANCZOS) if max(w, h) > 1600 else im
        seg = blla.segment(im_safe, model=seg_net, device="cuda:0")
        if not seg.lines:
            return []
        out_lines = []
        for s0 in range(0, len(seg.lines), 4):
            sub_seg = Segmentation(
                type=seg.type,
                imagename=seg.imagename,
                text_direction=seg.text_direction,
                script_detection=seg.script_detection,
                lines=seg.lines[s0 : s0 + 4],
                regions=seg.regions,
                line_orders=None,
            )
            try:
                out_lines.extend(_decode_seg_chunk(im_safe, sub_seg))
            except Exception:
                torch.cuda.empty_cache()
                continue
        torch.cuda.empty_cache()
        return out_lines


def _is_vertical_docket_candidate(lines):
    non_empty = [l for l in lines if l["text"].strip()]
    if not (1 <= len(non_empty) <= 15):
        return False
    confs = sorted(l["conf"] for l in non_empty)
    med = confs[len(confs) // 2]
    lens = sorted(len(l["text"].strip()) for l in non_empty)
    med_len = lens[len(lens) // 2]
    vert_cnt = 0
    for l in non_empty:
        bl = l["baseline"]
        if len(bl) >= 2:
            dx = abs(bl[-1][0] - bl[0][0])
            dy = abs(bl[-1][1] - bl[0][1])
            if dy > 1.35 * max(dx, 1):
                vert_cnt += 1
    return ((med < 0.72 and med_len <= 16) or (vert_cnt >= max(1, len(non_empty) // 2)))


def _has_real_italian_words(lines, min_words: int = 2) -> bool:
    n = 0
    for l in lines:
        for tok in (l.get("text") or "").split():
            alpha = "".join(ch for ch in tok if ch.isalpha())
            if len(alpha) >= 4:
                n += 1
                if n >= min_words:
                    return True
    return False


t0 = time.time()
with raw_jsonl.open("a", encoding="utf-8") as fh:
    for i, it in enumerate(items, 1):
        cidx = int(it["canvas_idx"])
        rotated_deg = 0
        if it.get("is_double_spread"):
            all_lines = []
            for h_ent in it["halves"]:
                im_h = Image.open(h_ent["clean_path_wsl"]).convert("RGB")
                h_lines = _recognize_pil(im_h)
                for ln in h_lines:
                    ln["half"] = h_ent["half"]
                all_lines.extend(h_lines)
        else:
            im = Image.open(it["clean_path_wsl"]).convert("RGB")
            all_lines = _recognize_pil(im)
            # Automatic +-90 deg rescue for sideways postal wrapper dockets (e.g. p0025),
            # strictly requiring >=2 real alphabetic words (len>=4) so punctuation dots never trigger!
            if _is_vertical_docket_candidate(all_lines):
                base_confs = sorted(l["conf"] for l in all_lines if l["text"].strip())
                base_med = base_confs[len(base_confs) // 2] if base_confs else 0.0
                best_lines, best_med, best_deg = all_lines, base_med, 0
                for deg in (90, 270):
                    im_r = im.rotate(deg, expand=True)
                    r_lines = _recognize_pil(im_r)
                    r_non = [l for l in r_lines if len(l["text"].strip()) >= 3]
                    if r_non and _has_real_italian_words(r_non, min_words=2):
                        r_med = sorted(l["conf"] for l in r_non)[len(r_non) // 2]
                        if r_med >= 0.80 and r_med > best_med + 0.12:
                            best_lines, best_med, best_deg = r_lines, r_med, deg
                if best_deg != 0:
                    all_lines = best_lines
                    rotated_deg = best_deg

        rec_out = {
            "canvas_idx": cidx,
            "rotated_deg": rotated_deg,
            "model_provenance": {
                "seg_model": Path(seg_path).name,
                "seg_sha": seg_sha,
                "rec_model": Path(rec_path).name,
                "rec_sha": rec_sha,
            },
            "lines": all_lines,
        }
        fh.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
        if i % 25 == 0 or i == len(items):
            fh.flush()
            torch.cuda.empty_cache()
            el = time.time() - t0
            rate = i / max(el, 0.1) * 3600.0
            eta_m = (len(items) - i) / max(i / max(el, 0.1), 1e-6) / 60.0
            print(f"  [GPU {spec['gpu']} | {spec['shelf_id']}] {i}/{len(items)} ({rate:.0f} pp/h, ETA {eta_m:.1f}m)", flush=True)

print(f"[WSL DONE {spec['shelf_id']}] {len(items)} pages in {(time.time() - t0)/60.0:.2f}m", flush=True)
'''


def _measure_line_contrast(gray: np.ndarray | None, bbox: list[int] | None) -> float | None:
    if gray is None or not bbox or len(bbox) != 4:
        return None
    h, w = gray.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in bbox]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, max(x0 + 1, x1)), min(h, max(y0 + 1, y1))
    patch = gray[y0:y1, x0:x1]
    if patch.size < 16:
        return None
    return float(np.percentile(patch, 85) - np.percentile(patch, 5))


def _is_showthrough_ghost(gray: np.ndarray | None, bbox: list[int] | None, text: str, conf: float) -> tuple[bool, float | None]:
    """Detect mirrored iron-gall bleed-through on blank versos via dual contrast+confidence check.

    Calibrated empirically on Urb.lat.1038.pt.A (real ink: contrast 78-129, conf 0.94-0.995;
    mirrored verso show-through: contrast 16-52, conf 0.35-0.82).
    """
    contrast = _measure_line_contrast(gray, bbox)
    if contrast is None:
        return False, None
    if contrast < 55.0 and conf < 0.86:
        return True, contrast
    alpha_cnt = sum(1 for ch in text if ch.isalpha())
    if contrast < 45.0 and alpha_cnt < 4:
        return True, contrast
    return False, contrast


def _finalize_volume(
    shelf_id: str,
    vol_meta: dict[str, Any],
    canvases: list[dict[str, Any]],
    work_items: list[dict[str, Any]],
    skipped_meta: dict[int, dict[str, Any]],
    raw_jsonl: Path,
    out_dir: Path,
    *,
    masker: ArchivalPageMasker,
) -> dict[str, Any]:
    """Apply spine-anchored PageMasker.filter_lines, show-through ghost filter & watermark safety filter."""
    work_by_idx = {int(w["canvas_idx"]): w for w in work_items}
    raw_by_idx: dict[int, dict[str, Any]] = {}
    if raw_jsonl.exists():
        for ln in raw_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                raw_by_idx[int(obj["canvas_idx"])] = obj

    final_jsonl = out_dir / "pages_ocr.jsonl"
    existing_final: dict[int, dict[str, Any]] = {}
    if final_jsonl.exists():
        for ln in final_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                existing_final[int(obj["canvas_idx"])] = obj

    img_dir = CORPUS_ROOT / shelf_id / "images"
    records_ordered: list[dict[str, Any]] = []
    total_words = 0
    total_lines_kept = 0
    total_drop_mask = 0
    total_drop_wm = 0
    total_drop_showthrough = 0
    total_rotated = 0
    all_line_confs: list[float] = []
    page_med_confs: list[float] = []

    for c in canvases:
        cidx = int(c["canvas_idx"])
        if cidx in existing_final and cidx not in work_by_idx and cidx not in skipped_meta:
            rec = existing_final[cidx]
            records_ordered.append(rec)
            for l in rec.get("lines") or []:
                if l.get("text", "").strip():
                    all_line_confs.append(float(l["conf"]))
            if rec.get("med_conf", 0.0) > 0:
                page_med_confs.append(float(rec["med_conf"]))
            total_words += int(rec.get("word_count") or 0)
            total_lines_kept += len(rec.get("lines") or [])
            total_drop_mask += int(rec.get("dropped_mask_lines") or 0)
            total_drop_wm += int(rec.get("dropped_wm_lines") or 0)
            total_drop_showthrough += int(rec.get("dropped_showthrough_lines") or 0)
            if rec.get("rotated_deg", 0) != 0:
                total_rotated += 1
            continue

        if cidx in skipped_meta:
            sm = skipped_meta[cidx]
            rec = {
                "shelf_id": shelf_id,
                "canvas_idx": cidx,
                "canvas_label": c["canvas_label"],
                "canvas_id": c["canvas_id"],
                "service_id": c["service_id"],
                "viewer_url": f"https://digi.vatlib.it/view/{shelf_id}/{cidx + 1:04d}",
                "license": vol_meta.get("license", "BAV-DigiVatLib-Institutional"),
                "cache_only_no_image_redistribution": True,
                "human_verified": False,
                "skipped_reason": sm["skipped_reason"],
                "lines": [],
                "full_text": "",
                "word_count": 0,
                "med_conf": 0.0,
                "p10_conf": 0.0,
                "dropped_mask_lines": 0,
                "dropped_wm_lines": 0,
                "dropped_showthrough_lines": 0,
                "rotated_deg": 0,
            }
            records_ordered.append(rec)
            continue

        w = work_by_idx.get(cidx)
        r = raw_by_idx.get(cidx)
        if not w or not r:
            continue

        raw_lines = r.get("lines") or []
        rotated_deg = int(r.get("rotated_deg") or 0)
        dropped_mask: list[dict[str, Any]] = []
        filter_info: dict[str, Any] = {}

        if (not w.get("is_double_spread")) and rotated_deg == 0 and w.get("mask_npz") and Path(w["mask_npz"]).exists():
            npz = np.load(w["mask_npz"])
            mm = w["mask_meta"]
            ow, oh = w["orig_size"]
            pred = PageMaskPrediction(
                class_map=npz["class_map"].astype(np.uint8),
                probs=npz["probs"].astype(np.float32),
                orig_w=ow,
                orig_h=oh,
                primary_bbox=tuple(mm["primary_bbox"]),
                layout_type=mm["layout_type"],
                class_fractions=mm["class_fractions"],
                has_artifact=bool(mm["has_artifact"]),
                has_bleed=bool(mm["has_bleed"]),
                safe_to_strip_bleed=bool(mm["safe_to_strip_bleed"]),
                spine_x_norm=mm["spine_x_norm"],
                bleed_side=mm["bleed_side"],
            )
            kept_mask, dropped_mask, filter_info = masker.filter_lines(pred, raw_lines)
        else:
            kept_mask = list(raw_lines)

        # Load grayscale image for show-through contrast check on non-spread, non-rotated portrait folios
        gray_img = None
        if (not w.get("is_double_spread")) and rotated_deg == 0:
            raw_img_fp = img_dir / f"p{cidx:04d}.jpg"
            if raw_img_fp.exists():
                gray_img = cv2.imread(str(raw_img_fp), cv2.IMREAD_GRAYSCALE)

        kept_final: list[dict[str, Any]] = []
        dropped_wm: list[dict[str, Any]] = []
        dropped_st: list[dict[str, Any]] = []
        for idx_l, ln in enumerate(kept_mask):
            txt = (ln.get("text") or "").strip()
            if not txt:
                continue
            if is_vatican_watermark_text(txt):
                dropped_wm.append(ln)
                continue
            c_val = float(ln.get("conf") or 0.0)
            is_ghost, contrast_val = _is_showthrough_ghost(gray_img, ln.get("bbox"), txt, c_val)
            if is_ghost:
                dropped_st.append(ln)
                continue
            entry = {
                "line_idx": len(kept_final),
                "text": txt,
                "conf": c_val,
                "bbox": ln.get("bbox"),
                "baseline": ln.get("baseline"),
            }
            if contrast_val is not None:
                entry["ink_contrast"] = round(contrast_val, 1)
            if "half" in ln:
                entry["half"] = ln["half"]
            kept_final.append(entry)

        confs = [l["conf"] for l in kept_final]
        med_c = round(float(np.median(confs)), 4) if confs else 0.0
        p10_c = round(float(np.percentile(confs, 10)), 4) if confs else 0.0
        full_text = "\n".join(l["text"] for l in kept_final)
        wc = len(full_text.split()) if full_text else 0

        rec = {
            "shelf_id": shelf_id,
            "canvas_idx": cidx,
            "canvas_label": c["canvas_label"],
            "canvas_id": c["canvas_id"],
            "service_id": c["service_id"],
            "viewer_url": f"https://digi.vatlib.it/view/{shelf_id}/{cidx + 1:04d}",
            "license": vol_meta.get("license", "BAV-DigiVatLib-Institutional"),
            "cache_only_no_image_redistribution": True,
            "human_verified": False,
            "is_double_spread": bool(w.get("is_double_spread")),
            "rotated_deg": rotated_deg,
            "watermark_suppressed_in_memory": bool((w.get("wm_meta") or {}).get("applied", False)),
            "mask_layout": (w.get("mask_meta") or {}).get("layout_type", "double_spread" if w.get("is_double_spread") else "unknown"),
            "model_provenance": r.get("model_provenance"),
            "lines": kept_final,
            "full_text": full_text,
            "word_count": wc,
            "med_conf": med_c,
            "p10_conf": p10_c,
            "dropped_mask_lines": len(dropped_mask),
            "dropped_wm_lines": len(dropped_wm),
            "dropped_showthrough_lines": len(dropped_st),
            "filter_info": filter_info,
        }
        records_ordered.append(rec)
        all_line_confs.extend(confs)
        if med_c > 0:
            page_med_confs.append(med_c)
        total_words += wc
        total_lines_kept += len(kept_final)
        total_drop_mask += len(dropped_mask)
        total_drop_wm += len(dropped_wm)
        total_drop_showthrough += len(dropped_st)
        if rotated_deg != 0:
            total_rotated += 1

    # Write final JSONL atomically
    tmp_jsonl = out_dir / "pages_ocr.jsonl.tmp"
    with tmp_jsonl.open("w", encoding="utf-8") as fh:
        for rec in records_ordered:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_jsonl.replace(final_jsonl)

    # Write clean diplomatic fulltext TXT
    txt_lines = [
        f"# Vatican Apostolic Library (DigiVatLib) — {shelf_id}",
        f"# Layer 1 Diplomatic HTR (human_verified: false | zero-image release)",
        f"# Viewer: https://digi.vatlib.it/view/{shelf_id}/0001",
        f"# Canvases: {len(records_ordered)} | Words: {total_words:,} | Lines: {total_lines_kept:,}",
        "",
    ]
    for rec in records_ordered:
        if rec.get("skipped_reason"):
            continue
        if not rec.get("full_text"):
            continue
        rot_tag = f" [rotated {rec['rotated_deg']}°]" if rec.get("rotated_deg") else ""
        txt_lines.append(
            f"=== [{shelf_id} | p{rec['canvas_idx']:04d} | fol. {rec['canvas_label']} | "
            f"med={rec['med_conf']:.3f} | lines={len(rec['lines'])}]{rot_tag} ==="
        )
        txt_lines.append(rec["full_text"])
        txt_lines.append("")
    (out_dir / f"{shelf_id}_fulltext.txt").write_text("\n".join(txt_lines), encoding="utf-8")

    summary = {
        "shelf_id": shelf_id,
        "viewer_url": f"https://digi.vatlib.it/view/{shelf_id}/0001",
        "license": vol_meta.get("license", "BAV-DigiVatLib-Institutional"),
        "human_verified": False,
        "total_canvases": len(canvases),
        "transcribed_canvases": sum(1 for r in records_ordered if not r.get("skipped_reason")),
        "skipped_canvases": sum(1 for r in records_ordered if r.get("skipped_reason")),
        "non_empty_pages": sum(1 for r in records_ordered if r.get("word_count", 0) > 0),
        "total_lines_kept": total_lines_kept,
        "total_words": total_words,
        "dropped_mask_lines": total_drop_mask,
        "dropped_wm_lines": total_drop_wm,
        "dropped_showthrough_lines": total_drop_showthrough,
        "rotated_docket_pages": total_rotated,
        "line_med_conf": round(float(np.median(all_line_confs)), 4) if all_line_confs else 0.0,
        "line_p10_conf": round(float(np.percentile(all_line_confs, 10)), 4) if all_line_confs else 0.0,
        "line_mean_conf": round(float(np.mean(all_line_confs)), 4) if all_line_confs else 0.0,
        "page_med_conf": round(float(np.median(page_med_confs)), 4) if page_med_confs else 0.0,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "VOLUME_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def postclean_volume(shelf_id: str) -> dict[str, Any]:
    """Re-apply show-through & standalone watermark filters to an existing completed volume in ~3s."""
    out_dir = EXPORT_ROOT / shelf_id
    final_jsonl = out_dir / "pages_ocr.jsonl"
    if not final_jsonl.exists():
        raise FileNotFoundError(f"Missing {final_jsonl}")
    recs = [json.loads(l) for l in final_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    img_dir = CORPUS_ROOT / shelf_id / "images"

    total_words = 0
    total_lines_kept = 0
    total_drop_mask = 0
    total_drop_wm = 0
    total_drop_st = 0
    total_rotated = 0
    all_line_confs: list[float] = []
    page_med_confs: list[float] = []

    for rec in recs:
        if rec.get("skipped_reason"):
            continue
        cidx = int(rec["canvas_idx"])
        # Clear bogus dot-only rotated pages from earlier run
        if rec.get("rotated_deg", 0) != 0:
            real_w = sum(1 for l in rec.get("lines") or [] for tok in l.get("text", "").split() if sum(ch.isalpha() for ch in tok) >= 4)
            if real_w < 2:
                rec["lines"] = []
                rec["rotated_deg"] = 0

        gray_img = None
        if (not rec.get("is_double_spread")) and rec.get("rotated_deg", 0) == 0:
            fp = img_dir / f"p{cidx:04d}.jpg"
            if fp.exists():
                gray_img = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)

        kept = []
        d_wm = 0
        d_st = 0
        for ln in rec.get("lines") or []:
            txt = (ln.get("text") or "").strip()
            if not txt:
                continue
            if is_vatican_watermark_text(txt):
                d_wm += 1
                continue
            c_val = float(ln.get("conf") or 0.0)
            is_ghost, contrast_val = _is_showthrough_ghost(gray_img, ln.get("bbox"), txt, c_val)
            if is_ghost:
                d_st += 1
                continue
            ln["line_idx"] = len(kept)
            if contrast_val is not None:
                ln["ink_contrast"] = round(contrast_val, 1)
            kept.append(ln)

        confs = [float(l["conf"]) for l in kept]
        rec["lines"] = kept
        rec["full_text"] = "\n".join(l["text"] for l in kept)
        rec["word_count"] = len(rec["full_text"].split()) if rec["full_text"] else 0
        rec["med_conf"] = round(float(np.median(confs)), 4) if confs else 0.0
        rec["p10_conf"] = round(float(np.percentile(confs, 10)), 4) if confs else 0.0
        rec["dropped_wm_lines"] = int(rec.get("dropped_wm_lines") or 0) + d_wm
        rec["dropped_showthrough_lines"] = int(rec.get("dropped_showthrough_lines") or 0) + d_st

        all_line_confs.extend(confs)
        if rec["med_conf"] > 0:
            page_med_confs.append(rec["med_conf"])
        total_words += rec["word_count"]
        total_lines_kept += len(kept)
        total_drop_mask += int(rec.get("dropped_mask_lines") or 0)
        total_drop_wm += rec["dropped_wm_lines"]
        total_drop_st += rec["dropped_showthrough_lines"]
        if rec.get("rotated_deg", 0) != 0:
            total_rotated += 1

    tmp_jsonl = out_dir / "pages_ocr.jsonl.tmp"
    with tmp_jsonl.open("w", encoding="utf-8") as fh:
        for rec in recs:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_jsonl.replace(final_jsonl)

    txt_lines = [
        f"# Vatican Apostolic Library (DigiVatLib) — {shelf_id}",
        f"# Layer 1 Diplomatic HTR (human_verified: false | zero-image release)",
        f"# Viewer: https://digi.vatlib.it/view/{shelf_id}/0001",
        f"# Canvases: {len(recs)} | Words: {total_words:,} | Lines: {total_lines_kept:,}",
        "",
    ]
    for rec in recs:
        if rec.get("skipped_reason") or not rec.get("full_text"):
            continue
        rot_tag = f" [rotated {rec['rotated_deg']}°]" if rec.get("rotated_deg") else ""
        txt_lines.append(
            f"=== [{shelf_id} | p{rec['canvas_idx']:04d} | fol. {rec['canvas_label']} | "
            f"med={rec['med_conf']:.3f} | lines={len(rec['lines'])}]{rot_tag} ==="
        )
        txt_lines.append(rec["full_text"])
        txt_lines.append("")
    (out_dir / f"{shelf_id}_fulltext.txt").write_text("\n".join(txt_lines), encoding="utf-8")

    old_sum = json.loads((out_dir / "VOLUME_SUMMARY.json").read_text(encoding="utf-8")) if (out_dir / "VOLUME_SUMMARY.json").exists() else {}
    summary = {
        **old_sum,
        "shelf_id": shelf_id,
        "total_canvases": len(recs),
        "transcribed_canvases": sum(1 for r in recs if not r.get("skipped_reason")),
        "skipped_canvases": sum(1 for r in recs if r.get("skipped_reason")),
        "non_empty_pages": sum(1 for r in recs if r.get("word_count", 0) > 0),
        "total_lines_kept": total_lines_kept,
        "total_words": total_words,
        "dropped_mask_lines": total_drop_mask,
        "dropped_wm_lines": total_drop_wm,
        "dropped_showthrough_lines": total_drop_st,
        "rotated_docket_pages": total_rotated,
        "line_med_conf": round(float(np.median(all_line_confs)), 4) if all_line_confs else 0.0,
        "line_p10_conf": round(float(np.percentile(all_line_confs, 10)), 4) if all_line_confs else 0.0,
        "line_mean_conf": round(float(np.mean(all_line_confs)), 4) if all_line_confs else 0.0,
        "page_med_conf": round(float(np.median(page_med_confs)), 4) if page_med_confs else 0.0,
        "postcleaned_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "VOLUME_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[POSTCLEAN {shelf_id}] non_empty={summary['non_empty_pages']} | words={summary['total_words']:,} | "
        f"med={summary['line_med_conf']:.4f} p10={summary['line_p10_conf']:.4f} page_med={summary['page_med_conf']:.4f} | "
        f"drop_mask={total_drop_mask} drop_wm={total_drop_wm} drop_showthrough={total_drop_st}",
        flush=True,
    )
    return summary


def transcribe_volume(
    shelf_id: str,
    vol_meta: dict[str, Any],
    *,
    gpu: int = 0,
    seg_model: str = DEFAULT_SEG_MODEL,
    rec_model: str = DEFAULT_REC_MODEL,
    force: bool = False,
) -> dict[str, Any]:
    vol_cache = CORPUS_ROOT / shelf_id
    mf_fp = vol_cache / "manifest.json"
    if not mf_fp.exists():
        raise FileNotFoundError(f"Manifest missing for {shelf_id}: {mf_fp}")

    out_dir = EXPORT_ROOT / shelf_id
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_fp = out_dir / "VOLUME_SUMMARY.json"
    if summary_fp.exists() and not force:
        existing = json.loads(summary_fp.read_text(encoding="utf-8"))
        if existing.get("total_canvases", 0) > 0:
            print(f"[SKIP DONE] {shelf_id} already complete ({existing['total_words']:,} words, med={existing['line_med_conf']})", flush=True)
            return existing

    mf = json.loads(mf_fp.read_text(encoding="utf-8"))
    canvases = _extract_manifest_canvases(mf)
    done_final: set[int] = set()
    final_jsonl = out_dir / "pages_ocr.jsonl"
    if final_jsonl.exists() and not force:
        for ln in final_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    done_final.add(int(json.loads(ln)["canvas_idx"]))
                except Exception:
                    pass
    todo_indices = {c["canvas_idx"] for c in canvases if c["canvas_idx"] not in done_final}
    print(f"\n=== VATICAN HTR | {shelf_id} | GPU {gpu} | canvases={len(canvases)} todo={len(todo_indices)} ===", flush=True)

    tmp_dir = TMP_ROOT / f"{shelf_id}_gpu{gpu}"
    raw_jsonl = out_dir / "_raw_wsl.jsonl"
    if force and raw_jsonl.exists():
        raw_jsonl.unlink()

    t0 = time.time()
    try:
        work_items, skipped_meta = _prep_volume_pages(shelf_id, canvases, todo_indices, tmp_dir)

        if work_items:
            worker_py = tmp_dir / "_wsl_worker.py"
            worker_py.write_text(WSL_WORKER_CODE, encoding="utf-8", newline="\n")
            spec_fp = tmp_dir / "_wsl_spec.json"
            spec_fp.write_text(
                json.dumps(
                    {
                        "shelf_id": shelf_id,
                        "gpu": gpu,
                        "seg_model": seg_model,
                        "rec_model": rec_model,
                        "raw_jsonl_wsl": win_to_wsl(raw_jsonl),
                        "items": work_items,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            wsl_cmd = (
                f"export TORCH_COMPILE_DISABLE=1 CUDA_VISIBLE_DEVICES={gpu}; "
                f"~/kraken-cuda-venv/bin/python {win_to_wsl(worker_py)} {win_to_wsl(spec_fp)}"
            )
            proc = subprocess.run(["wsl", "--", "bash", "-lc", wsl_cmd], check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"WSL worker failed for {shelf_id} with rc={proc.returncode}")

        masker = ArchivalPageMasker()
        summary = _finalize_volume(
            shelf_id, vol_meta, canvases, work_items, skipped_meta, raw_jsonl, out_dir, masker=masker
        )
        summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
        summary_fp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        if raw_jsonl.exists():
            raw_jsonl.unlink()
        print(
            f"[DONE {shelf_id}] {summary['transcribed_canvases']} pp ({summary['skipped_canvases']} skipped) | "
            f"{summary['total_words']:,} words | med={summary['line_med_conf']:.4f} p10={summary['line_p10_conf']:.4f} | "
            f"drop_mask={summary['dropped_mask_lines']} drop_wm={summary['dropped_wm_lines']} "
            f"drop_st={summary.get('dropped_showthrough_lines', 0)} rot={summary['rotated_docket_pages']} | "
            f"{summary['elapsed_min']:.1f}m",
            flush=True,
        )
        return summary
    finally:
        # Strict OCR-only watermark compliance: ALWAYS delete ephemeral cleaned scans immediately!
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Vatican Avvisi Layer 1 Diplomatic HTR Runner")
    ap.add_argument("--volumes", nargs="*", default=None, help="Explicit shelf_ids (e.g. MSS_Urb.lat.1038.pt.A)")
    ap.add_argument("--all-downloaded", action="store_true", help="Process all downloaded volumes (DOWNLOAD_DONE.json)")
    ap.add_argument("--watch", action="store_true", help="Keep watching for newly downloaded volumes until all 75 are done")
    ap.add_argument("--reverse", action="store_true", help="Walk downloaded volumes from newest/highest backward (zero-collision partner to a forward GPU worker)")
    ap.add_argument("--postclean-only", action="store_true", help="Only re-run show-through & watermark post-cleaning on completed volumes")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA GPU index (0 or 1)")
    ap.add_argument("--shard", default="0/1", help="Shard spec like 0/2 or 1/2 for dual-GPU parallel queues")
    ap.add_argument("--seg-model", default=DEFAULT_SEG_MODEL)
    ap.add_argument("--rec-model", default=DEFAULT_REC_MODEL)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cat = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
    by_id = {v["shelf_id"]: v for v in cat["volumes"]}
    all_ids = [v["shelf_id"] for v in cat["volumes"]]
    shard_idx, shard_total = [int(x) for x in args.shard.split("/", 1)]

    if args.postclean_only:
        targets = args.volumes if args.volumes else [
            sid for sid in all_ids if (EXPORT_ROOT / sid / "pages_ocr.jsonl").exists()
        ]
        for sid in targets:
            postclean_volume(sid)
        return 0

    if args.volumes:
        targets = [t for i, t in enumerate(args.volumes) if i % shard_total == shard_idx]
        print(f"[VATICAN HTR QUEUE | GPU {args.gpu} | shard {args.shard}] {len(targets)} volumes: {targets}", flush=True)
        for sid in targets:
            meta = by_id.get(sid, {"shelf_id": sid, "license": "BAV-DigiVatLib-Institutional"})
            transcribe_volume(sid, meta, gpu=args.gpu, seg_model=args.seg_model, rec_model=args.rec_model, force=args.force)
        return 0

    if not args.all_downloaded:
        ap.error("Specify --volumes <shelf_id ...> or --all-downloaded")

    my_all = [sid for i, sid in enumerate(all_ids) if i % shard_total == shard_idx]
    other_gpu = 1 - args.gpu
    while True:
        ready_todo = [
            sid
            for sid in my_all
            if (CORPUS_ROOT / sid / "DOWNLOAD_DONE.json").exists()
            and (args.force or not (EXPORT_ROOT / sid / "VOLUME_SUMMARY.json").exists())
            and not (TMP_ROOT / f"{sid}_gpu{other_gpu}").exists()
        ]
        if args.reverse:
            ready_todo = list(reversed(ready_todo))
        done_cnt = sum(1 for sid in my_all if (EXPORT_ROOT / sid / "VOLUME_SUMMARY.json").exists())
        if ready_todo:
            direction = "REV" if args.reverse else "FWD"
            print(
                f"\n[VATICAN HTR QUEUE | GPU {args.gpu} ({direction}) | shard {args.shard}] "
                f"done={done_cnt}/{len(my_all)} | ready_todo={len(ready_todo)} (next={ready_todo[0]})",
                flush=True,
            )
            sid = ready_todo[0]
            meta = by_id.get(sid, {"shelf_id": sid, "license": "BAV-DigiVatLib-Institutional"})
            transcribe_volume(sid, meta, gpu=args.gpu, seg_model=args.seg_model, rec_model=args.rec_model, force=args.force)
            continue
        if (not args.watch) or done_cnt >= len(my_all):
            print(f"[VATICAN HTR QUEUE COMPLETE | GPU {args.gpu}] {done_cnt}/{len(my_all)} volumes complete!", flush=True)
            break
        print(
            f"[VATICAN HTR WATCH | GPU {args.gpu}] Caught up ({done_cnt}/{len(my_all)} done); waiting 60s for next downloaded volume...",
            flush=True,
        )
        time.sleep(60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
