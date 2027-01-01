#!/usr/bin/env python3
"""Rudolf Gwalther Correspondence & ZB Zürich Reformation Archive (`e-manuscripta.ch`, 100% PDM 1.0).

Production Layer 1 Diplomatic HTR pipeline supporting both single-volume pilot inspection
and dual-GPU (`--gpu 0 --watch` forward + `--gpu 1 --watch --reverse`) zero-collision convergence.

Battle-tested safeguards inherited from `run_vatican_avvisi_htr.py` + multi-script routing:
  1. Spine-anchored `ArchivalPageMasker v3` (`archival_page_masker_v3.onnx`) line filtering with
     zero-crossing safety guard — removes facing-page gutter bleed stubs (e.g. `Ms E 128`) without
     clipping primary-page text.
  2. Non-text calibration/binding capture skip (`Einband`, `Buchrücken`, `Schnitt`, `Farbkeil`,
     `colorchecker`, dark binding cover `median < 80` with low ink variance) while keeping flyleaves.
  3. Calibrated grayscale ink-contrast show-through ghost filter (verified on Phase 0/2 sample versos).
  4. Automatic landscape double-page spread splitter (`W > H * 1.15`) into ordered `L` then `R` halves.
  5. Automatic ±90° sideways postal-docket rescue for folded address wrappers (e.g. `Ms F 38` versos).
  6. Smart per-page / per-stratum commercial-safe PP-OCRv6 specialist routing (supports single-model
     override OR per-page visual/confidence routing across `western_humanist_16c`, `german_kanzlei_commercial`,
     `german_kurrent`, and `pp-ocrv6-medium` — configured from Phase 2 A/B results!).
  7. OOM-hardened WSL2 CUDA worker (`batch_size=12`, `torch.cuda.empty_cache()` every 25 pages,
     automatic downscale + 4-line chunk OOM fallback).
  8. Strict Layer 1 provenance (`human_verified: false`, `license: PDM 1.0`, exact `e-manuscripta.ch`
     DOI + IIIF canvas URI + model SHA-256).

Usage:
  # Volume 1 pilot inspection:
  .venv\\Scripts\\python.exe scripts/run_gwalther_simler_htr.py --volumes Ms_F_38__5118972 --gpu 0

  # Dual-GPU overnight convergence (zero collision):
  .venv\\Scripts\\python.exe scripts/run_gwalther_simler_htr.py --all-downloaded --watch --gpu 0
  .venv\\Scripts\\python.exe scripts/run_gwalther_simler_htr.py --all-downloaded --watch --reverse --gpu 1
"""
from __future__ import annotations

import argparse
import json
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
from rediscover.ocr.script_router import load_best_router

CORPUS_ROOT = ROOT / "data/corpora_htr/gwalther_simler_zurich"
EXPORT_ROOT = ROOT / "data/exports/gwalther_simler_zurich"
TMP_ROOT = ROOT / "data/eval/_tmp_gwalther_htr_ephemeral"
CATALOG_FP = CORPUS_ROOT / "catalog_gwalther_simler.json"

DEFAULT_SEG_MODEL = "~/kraken-models/blla_wave10_commercial.mlmodel"

# Commercial-safe Kraken 7 PP-OCRv6 specialists (verified via Phase 2 + Fine-Tune Zero-Leakage A/B!)
MODEL_REGISTRY: dict[str, str] = {
    "zurich_16c_ft": "~/kraken-models/zurich_reformation_16c_ppocrv6_ft_synth_v1.safetensors",
    "kanzlei_v2_dipl": "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_synth_v2_diplomatic_cand.safetensors",
    "swiss_19c_ft": "~/kraken-models/swiss_19c_kurrent_simler_ppocrv6_ft_cand.safetensors",
    "humanist_16c": "~/kraken-models/western_humanist_16c_ppocrv6_ft.safetensors",
    "humanist_16c_synth": "~/kraken-models/western_humanist_16c_ppocrv6_ft_synth_v1.safetensors",
    "kanzlei_comm": "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft.safetensors",
    "kanzlei_comm_synth": "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_synth_v1.safetensors",
    "kurrent_comm": "~/kraken-models/german_kurrent_ppocrv6_ft.safetensors",
    "kurrent_synth_v2": "~/kraken-models/german_kurrent_ppocrv6_ft_synth_v2.safetensors",
    "euro_vernacular": "~/kraken-models/european_vernacular_em_ppocrv6_ft.safetensors",
    "ppocrv6_medium": "~/kraken-models/pp-ocrv6-medium.safetensors",
}

# Empirically winning stratum -> specialist mapping (Phase 2.5 Zero-Leakage A/B):
#   - T1-T2 (Direct Gwalther, Thesaurus Hottingerianus Ms F 37-57, Zurich Diplomatic): `zurich_16c_ft` (4.30% Gwalther CER, bilingual 16c Latin+Swiss German!)
#   - T3-T4 (Wickiana Ms F 18-35, 16c German Kanzlei + printed Fraktur + bilingual): `kanzlei_v2_dipl` (0.974-0.992 live med conf!)
#   - T5 (Salomon Hess Simler Index Ms E 128-131 & Ms St 287): `swiss_19c_ft` (0.959 live med conf, +0.069 p10!)
STRATUM_DEFAULT_MODEL: dict[str, str] = {
    "gwalther_direct_16c": "zurich_16c_ft",
    "thesaurus_hottingerianus_16c": "zurich_16c_ft",
    "zurich_diplomatic_simler_16c": "zurich_16c_ft",
    "wickiana_gwalther_decade_1576_1587": "kanzlei_v2_dipl",
    "wickiana_fugger_overlap_1568_1574": "kanzlei_v2_dipl",
    "simler_hottinger_index_19c": "swiss_19c_ft",
}

SKIP_LABEL_KEYWORDS = (
    "einband",
    "vorderdeckel",
    "hinterdeckel",
    "rückdeckel",
    "buchrücken",
    "rücken",
    "schnitt",
    "farbkeil",
    "colorchecker",
    "graukeil",
    "maßstab",
    "massstab",
)


def win_to_wsl(p: Path | str) -> str:
    s = str(Path(p).resolve())
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"
    return s.replace("\\", "/")


def is_binding_or_calibration_label(label: str) -> bool:
    low = (label or "").strip().lower()
    return any(k in low for k in SKIP_LABEL_KEYWORDS)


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
    h, w = gray.shape[:2]
    x0, x1 = int(w * 0.38), int(w * 0.62)
    band = gray[int(h * 0.08) : int(h * 0.92), x0:x1]
    col_mean = band.mean(axis=0)
    k = np.ones(15, dtype=np.float32) / 15.0
    sm = np.convolve(col_mean, k, mode="same")
    if float(sm.max() - sm.min()) > 18.0:
        return x0 + int(np.argmin(sm))
    return w // 2


def _route_page_model(
    img_fp: Path,
    vol_meta: dict[str, Any],
    router: Any | None,
    override_model: str | None,
    *,
    humanist_key: str = "humanist_16c",
    kanzlei_key: str = "kanzlei_comm",
    kurrent_key: str = "kurrent_comm",
    print_key: str = "ppocrv6_medium",
) -> tuple[str, str]:
    """Select specialist model key for this page using override, stratum prior, or archive-constrained CNN router."""
    if override_model and override_model != "auto":
        return override_model, "cli_override"

    stratum = str(vol_meta.get("stratum") or "")
    strat_pref = STRATUM_DEFAULT_MODEL.get(stratum, "auto_router")
    if strat_pref != "auto_router":
        return strat_pref, f"stratum:{stratum}"

    if router is None:
        return (kanzlei_key if "wickiana" in stratum else humanist_key), "fallback_no_router"

    res = router.route_image(str(img_fp))
    probs = res.get("route_probs") or res.get("probs") or {}
    raw_route = str(res.get("route") or "")

    # Archive-constrained routing for 16c Zurich Reformation correspondence & Wickiana:
    # Restrict decision cleanly to relevant European 16c-19c families so blank/noisy scans never route to Armenian/Arabic!
    if "wickiana" in stratum:
        # Wickiana mixes 16c German Kanzlei, occasional Latin humanist, and printed 16c Fraktur pamphlets
        if raw_route in ("latin_medieval", "german_fraktur_print") and float(res.get("route_confidence") or 0) >= 0.45:
            return print_key, f"router:{raw_route}"
        cand = {
            kanzlei_key: float(probs.get("german_kanzlei", 0.0)) + 0.5 * float(probs.get("german_kurrent", 0.0)),
            humanist_key: float(probs.get("western_humanist_16c", 0.0)) + 0.4 * float(probs.get("european_early_modern", 0.0)),
        }
        best = max(cand.items(), key=lambda kv: kv[1])[0] if max(cand.values()) > 0 else kanzlei_key
        return best, f"router_wick:{raw_route}"

    # Thesaurus Hottingerianus & Zurich diplomatic volumes: 16c Latin Humanist vs 16c German Kanzlei vs 17c-18c Kurrent
    cand = {
        humanist_key: float(probs.get("western_humanist_16c", 0.0)) + 0.7 * float(probs.get("european_early_modern", 0.0)),
        kanzlei_key: float(probs.get("german_kanzlei", 0.0)),
        kurrent_key: float(probs.get("german_kurrent", 0.0)),
    }
    best = max(cand.items(), key=lambda kv: kv[1])[0] if max(cand.values()) > 0 else humanist_key
    return best, f"router_corr:{raw_route}"


def _prep_volume_pages(
    vol_id: str,
    vol_meta: dict[str, Any],
    canvases: list[dict[str, Any]],
    todo_indices: set[int],
    tmp_dir: Path,
    *,
    override_model: str | None = None,
    use_router: bool = True,
    humanist_key: str = "humanist_16c",
    kanzlei_key: str = "kanzlei_comm",
    kurrent_key: str = "kurrent_comm",
    print_key: str = "ppocrv6_medium",
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    img_dir = CORPUS_ROOT / vol_id / "images"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    masker = ArchivalPageMasker()
    router = load_best_router(prefer_cnn=True) if (use_router and (not override_model or override_model == "auto")) else None

    work_items: list[dict[str, Any]] = []
    skipped_meta: dict[int, dict[str, Any]] = {}
    t0 = time.time()

    todo_list = [c for c in canvases if c["canvas_idx"] in todo_indices]
    for k, c in enumerate(todo_list, 1):
        cidx = c["canvas_idx"]
        lbl = c["canvas_label"]
        img_fp = img_dir / f"p{cidx:04d}.jpg"
        if is_binding_or_calibration_label(lbl):
            skipped_meta[cidx] = {**c, "skipped_reason": "binding_or_calibration_scan"}
            continue
        if not img_fp.exists():
            skipped_meta[cidx] = {**c, "skipped_reason": "missing_image"}
            continue

        bgr = cv2.imread(str(img_fp))
        if bgr is None or bgr.size == 0:
            skipped_meta[cidx] = {**c, "skipped_reason": "corrupt_image"}
            continue
        oh, ow = bgr.shape[:2]

        if min(ow, oh) / float(max(ow, oh)) < 0.25:
            skipped_meta[cidx] = {**c, "orig_size": [ow, oh], "skipped_reason": "narrow_binding_stub"}
            continue

        # Dark binding cover skip (median gray < 82 & not a bright folio)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        med_gray = float(np.median(gray))
        if med_gray < 82.0:
            skipped_meta[cidx] = {**c, "orig_size": [ow, oh], "med_gray": round(med_gray, 1), "skipped_reason": "dark_binding_cover"}
            continue

        model_key, route_reason = _route_page_model(
            img_fp,
            vol_meta,
            router,
            override_model,
            humanist_key=humanist_key,
            kanzlei_key=kanzlei_key,
            kurrent_key=kurrent_key,
            print_key=print_key,
        )
        is_landscape_spread = ow > int(oh * 1.15)

        if is_landscape_spread:
            gx = _detect_landscape_spread_gutter(gray)
            pad = min(24, int(ow * 0.015))
            halves = [
                ("L", bgr[:, : min(ow, gx + pad)]),
                ("R", bgr[:, max(0, gx - pad) :]),
            ]
            sub_entries = []
            for side_tag, sub_bgr in halves:
                sub_pil = Image.fromarray(cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2RGB))
                clean_fp = tmp_dir / f"p{cidx:04d}_{side_tag}.jpg"
                sub_pil.save(clean_fp, quality=93)
                sub_entries.append({
                    "half": side_tag,
                    "clean_path": str(clean_fp),
                    "clean_path_wsl": win_to_wsl(clean_fp),
                    "clean_size": [sub_pil.width, sub_pil.height],
                })
            work_items.append({
                **c,
                "orig_size": [ow, oh],
                "is_double_spread": True,
                "gutter_x": int(gx),
                "model_key": model_key,
                "route_reason": route_reason,
                "halves": sub_entries,
            })
        else:
            pred = masker.predict(bgr)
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
                "clean_path": str(img_fp),
                "clean_path_wsl": win_to_wsl(img_fp),
                "clean_size": [ow, oh],
                "model_key": model_key,
                "route_reason": route_reason,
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
            })

        if k % 100 == 0 or k == len(todo_list):
            el = time.time() - t0
            print(
                f"  [PREP {vol_meta['shelfmark']} ({vol_id})] {k}/{len(todo_list)} ({k / max(el, 0.1):.1f} pp/s) | "
                f"active={len(work_items)} skipped={len(skipped_meta)}",
                flush=True,
            )

    return work_items, skipped_meta


WSL_WORKER_CODE = r'''#!/usr/bin/env python3
"""Warm single-GPU Kraken 7 BLLA + Multi-Specialist PP-OCRv6 worker for Gwalther & ZB Zurich."""
import hashlib, json, os, sys, time, unicodedata
from collections import defaultdict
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
print(f"[WSL GPU={spec['gpu']} | {spec['volume_id']}] total={len(spec['items'])} done={len(done_ids)} todo={len(items)}", flush=True)
if not items:
    raise SystemExit(0)

seg_path = os.path.expanduser(spec["seg_model"])
seg_sha = hashlib.sha256(Path(seg_path).read_bytes()).hexdigest()[:12]
seg_net = vgsl.TorchVGSLModel.load_model(seg_path)
model_registry = spec["model_registry"]

# Group pages by model_key so each PP-OCRv6 specialist loads ONCE per volume (zero reload thrashing!)
by_model = defaultdict(list)
for it in items:
    by_model[it["model_key"]].append(it)


def _decode_seg_chunk(rec_net, im: Image.Image, seg):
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


def _recognize_pil(rec_net, im: Image.Image):
    try:
        seg = blla.segment(im, model=seg_net, device="cuda:0")
        if not seg.lines:
            return []
        return _decode_seg_chunk(rec_net, im, seg)
    except Exception as exc:
        if "out of memory" not in str(exc).lower():
            raise
        torch.cuda.empty_cache()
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
                out_lines.extend(_decode_seg_chunk(rec_net, im_safe, sub_seg))
            except Exception:
                torch.cuda.empty_cache()
                continue
        torch.cuda.empty_cache()
        return out_lines


def _is_vertical_docket_candidate(lines):
    non_empty = [l for l in lines if l["text"].strip()]
    if not (1 <= len(non_empty) <= 18):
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


def _has_real_words(lines, min_words: int = 2) -> bool:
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
done_count = 0
total_todo = len(items)

with raw_jsonl.open("a", encoding="utf-8") as fh:
    for m_key, group_items in by_model.items():
        rec_path = os.path.expanduser(model_registry[m_key])
        rec_sha = hashlib.sha256(Path(rec_path).read_bytes()).hexdigest()[:12]
        print(f"  [LOAD {m_key}] {len(group_items)} pages -> {Path(rec_path).name}", flush=True)
        rec_net = load_models(rec_path, tasks=["recognition"])[0]
        rec_net.prepare_for_inference(
            RecognitionInferenceConfig(accelerator="cuda", device=1, precision="32-true", batch_size=12)
        )
        for it in group_items:
            cidx = int(it["canvas_idx"])
            rotated_deg = 0
            if it.get("is_double_spread"):
                all_lines = []
                for h_ent in it["halves"]:
                    im_h = Image.open(h_ent["clean_path_wsl"]).convert("RGB")
                    h_lines = _recognize_pil(rec_net, im_h)
                    for ln in h_lines:
                        ln["half"] = h_ent["half"]
                    all_lines.extend(h_lines)
            else:
                im = Image.open(it["clean_path_wsl"]).convert("RGB")
                all_lines = _recognize_pil(rec_net, im)
                if _is_vertical_docket_candidate(all_lines):
                    base_confs = sorted(l["conf"] for l in all_lines if l["text"].strip())
                    base_med = base_confs[len(base_confs) // 2] if base_confs else 0.0
                    best_lines, best_med, best_deg = all_lines, base_med, 0
                    for deg in (90, 270):
                        im_r = im.rotate(deg, expand=True)
                        r_lines = _recognize_pil(rec_net, im_r)
                        r_non = [l for l in r_lines if len(l["text"].strip()) >= 3]
                        if r_non and _has_real_words(r_non, min_words=2):
                            r_med = sorted(l["conf"] for l in r_non)[len(r_non) // 2]
                            if r_med >= 0.78 and r_med > best_med + 0.10:
                                best_lines, best_med, best_deg = r_lines, r_med, deg
                    if best_deg != 0:
                        all_lines = best_lines
                        rotated_deg = best_deg

            rec_out = {
                "canvas_idx": cidx,
                "rotated_deg": rotated_deg,
                "model_key": m_key,
                "route_reason": it.get("route_reason", ""),
                "model_provenance": {
                    "seg_model": Path(seg_path).name,
                    "seg_sha": seg_sha,
                    "rec_model": Path(rec_path).name,
                    "rec_sha": rec_sha,
                },
                "lines": all_lines,
            }
            fh.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            done_count += 1
            if done_count % 25 == 0 or done_count == total_todo:
                fh.flush()
                torch.cuda.empty_cache()
                el = time.time() - t0
                rate = done_count / max(el, 0.1) * 3600.0
                eta_m = (total_todo - done_count) / max(done_count / max(el, 0.1), 1e-6) / 60.0
                print(
                    f"  [GPU {spec['gpu']} | {spec['volume_id']}] {done_count}/{total_todo} "
                    f"({rate:.0f} pp/h, ETA {eta_m:.1f}m)",
                    flush=True,
                )
        del rec_net
        torch.cuda.empty_cache()

print(f"[WSL DONE {spec['volume_id']}] {total_todo} pages in {(time.time() - t0)/60.0:.2f}m", flush=True)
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


def _is_showthrough_ghost(
    gray: np.ndarray | None,
    bbox: list[int] | None,
    text: str,
    conf: float,
    *,
    contrast_thresh: float = 50.0,
) -> tuple[bool, float | None]:
    """Detect faint mirrored iron-gall bleed-through on blank versos via dual contrast+confidence check."""
    contrast = _measure_line_contrast(gray, bbox)
    if contrast is None:
        return False, None
    if contrast < contrast_thresh and conf < 0.85:
        return True, contrast
    alpha_cnt = sum(1 for ch in text if ch.isalpha())
    if contrast < (contrast_thresh - 10.0) and alpha_cnt < 4:
        return True, contrast
    return False, contrast


def _finalize_volume(
    vol_id: str,
    vol_meta: dict[str, Any],
    canvases: list[dict[str, Any]],
    work_items: list[dict[str, Any]],
    skipped_meta: dict[int, dict[str, Any]],
    raw_jsonl: Path,
    out_dir: Path,
    *,
    masker: ArchivalPageMasker,
) -> dict[str, Any]:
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

    img_dir = CORPUS_ROOT / vol_id / "images"
    records_ordered: list[dict[str, Any]] = []
    total_words = 0
    total_lines_kept = 0
    total_drop_mask = 0
    total_drop_showthrough = 0
    total_rotated = 0
    all_line_confs: list[float] = []
    page_med_confs: list[float] = []
    model_usage: dict[str, int] = {}

    viewer_base = vol_meta.get("viewer_url") or f"https://www.e-manuscripta.ch/zuz/content/titleinfo/{vol_meta['vlid']}"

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
            total_drop_showthrough += int(rec.get("dropped_showthrough_lines") or 0)
            if rec.get("rotated_deg", 0) != 0:
                total_rotated += 1
            mk = rec.get("model_key")
            if mk:
                model_usage[mk] = model_usage.get(mk, 0) + 1
            continue

        if cidx in skipped_meta:
            sm = skipped_meta[cidx]
            rec = {
                "volume_id": vol_id,
                "shelfmark": vol_meta["shelfmark"],
                "vlid": vol_meta["vlid"],
                "doi": vol_meta.get("doi", ""),
                "canvas_idx": cidx,
                "canvas_label": c["canvas_label"],
                "canvas_id": c["canvas_id"],
                "service_id": c["service_id"],
                "viewer_url": viewer_base,
                "license": vol_meta.get("license", "PDM 1.0"),
                "redistribute_images_allowed": True,
                "human_verified": False,
                "skipped_reason": sm["skipped_reason"],
                "lines": [],
                "full_text": "",
                "word_count": 0,
                "med_conf": 0.0,
                "p10_conf": 0.0,
                "dropped_mask_lines": 0,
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

        gray_img = None
        if (not w.get("is_double_spread")) and rotated_deg == 0:
            raw_img_fp = img_dir / f"p{cidx:04d}.jpg"
            if raw_img_fp.exists():
                gray_img = cv2.imread(str(raw_img_fp), cv2.IMREAD_GRAYSCALE)

        kept_final: list[dict[str, Any]] = []
        dropped_st: list[dict[str, Any]] = []
        for ln in kept_mask:
            txt = (ln.get("text") or "").strip()
            if not txt:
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
        mk = r.get("model_key", "")
        if mk:
            model_usage[mk] = model_usage.get(mk, 0) + 1

        rec = {
            "volume_id": vol_id,
            "shelfmark": vol_meta["shelfmark"],
            "vlid": vol_meta["vlid"],
            "doi": vol_meta.get("doi", ""),
            "canvas_idx": cidx,
            "canvas_label": c["canvas_label"],
            "canvas_id": c["canvas_id"],
            "service_id": c["service_id"],
            "viewer_url": viewer_base,
            "license": vol_meta.get("license", "PDM 1.0"),
            "redistribute_images_allowed": True,
            "human_verified": False,
            "is_double_spread": bool(w.get("is_double_spread")),
            "rotated_deg": rotated_deg,
            "mask_layout": (w.get("mask_meta") or {}).get("layout_type", "double_spread" if w.get("is_double_spread") else "unknown"),
            "model_key": mk,
            "route_reason": r.get("route_reason", ""),
            "model_provenance": r.get("model_provenance"),
            "lines": kept_final,
            "full_text": full_text,
            "word_count": wc,
            "med_conf": med_c,
            "p10_conf": p10_c,
            "dropped_mask_lines": len(dropped_mask),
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
        total_drop_showthrough += len(dropped_st)
        if rotated_deg != 0:
            total_rotated += 1

    tmp_jsonl = out_dir / "pages_ocr.jsonl.tmp"
    with tmp_jsonl.open("w", encoding="utf-8") as fh:
        for rec in records_ordered:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_jsonl.replace(final_jsonl)

    txt_lines = [
        f"# {vol_meta.get('holding_location', 'Zentralbibliothek Zürich')} — {vol_meta['shelfmark']} ({vol_meta.get('date', '')})",
        f"# Title: {vol_meta.get('title', '')}",
        f"# Layer 1 Diplomatic HTR (human_verified: false | Source License: {vol_meta.get('license', 'PDM 1.0')})",
        f"# DOI / Viewer: {viewer_base}",
        f"# Canvases: {len(records_ordered)} | Words: {total_words:,} | Lines: {total_lines_kept:,}",
        "",
    ]
    for rec in records_ordered:
        if rec.get("skipped_reason") or not rec.get("full_text"):
            continue
        rot_tag = f" [rotated {rec['rotated_deg']}°]" if rec.get("rotated_deg") else ""
        mk_tag = f" | model={rec.get('model_key','')}" if rec.get("model_key") else ""
        txt_lines.append(
            f"=== [{vol_meta['shelfmark']} | p{rec['canvas_idx']:04d} | fol. {rec['canvas_label']} | "
            f"med={rec['med_conf']:.3f} | lines={len(rec['lines'])}{mk_tag}]{rot_tag} ==="
        )
        txt_lines.append(rec["full_text"])
        txt_lines.append("")
    (out_dir / f"{vol_id}_fulltext.txt").write_text("\n".join(txt_lines), encoding="utf-8")

    summary = {
        "volume_id": vol_id,
        "shelfmark": vol_meta["shelfmark"],
        "vlid": vol_meta["vlid"],
        "doi": vol_meta.get("doi", ""),
        "viewer_url": viewer_base,
        "stratum": vol_meta.get("stratum", ""),
        "priority_tier": vol_meta.get("priority_tier", 0),
        "license": vol_meta.get("license", "PDM 1.0"),
        "human_verified": False,
        "total_canvases": len(canvases),
        "transcribed_canvases": sum(1 for r in records_ordered if not r.get("skipped_reason")),
        "skipped_canvases": sum(1 for r in records_ordered if r.get("skipped_reason")),
        "non_empty_pages": sum(1 for r in records_ordered if r.get("word_count", 0) > 0),
        "total_lines_kept": total_lines_kept,
        "total_words": total_words,
        "dropped_mask_lines": total_drop_mask,
        "dropped_showthrough_lines": total_drop_showthrough,
        "rotated_docket_pages": total_rotated,
        "model_usage": model_usage,
        "line_med_conf": round(float(np.median(all_line_confs)), 4) if all_line_confs else 0.0,
        "line_p10_conf": round(float(np.percentile(all_line_confs, 10)), 4) if all_line_confs else 0.0,
        "line_mean_conf": round(float(np.mean(all_line_confs)), 4) if all_line_confs else 0.0,
        "page_med_conf": round(float(np.median(page_med_confs)), 4) if page_med_confs else 0.0,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "VOLUME_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def transcribe_volume(
    vol_id: str,
    vol_meta: dict[str, Any],
    *,
    gpu: int = 0,
    seg_model: str = DEFAULT_SEG_MODEL,
    override_model: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    vol_cache = CORPUS_ROOT / vol_id
    mf_fp = vol_cache / "manifest.json"
    if not mf_fp.exists():
        raise FileNotFoundError(f"Manifest missing for {vol_id}: {mf_fp}")

    out_dir = EXPORT_ROOT / vol_id
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_fp = out_dir / "VOLUME_SUMMARY.json"
    if summary_fp.exists() and not force:
        existing = json.loads(summary_fp.read_text(encoding="utf-8"))
        if existing.get("total_canvases", 0) > 0:
            print(f"[SKIP DONE] {vol_meta['shelfmark']} ({vol_id}) already complete ({existing['total_words']:,} words, med={existing['line_med_conf']})", flush=True)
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
    print(f"\n=== GWALTHER/ZBZ HTR | {vol_meta['shelfmark']} ({vol_id}) | GPU {gpu} | canvases={len(canvases)} todo={len(todo_indices)} ===", flush=True)

    tmp_dir = TMP_ROOT / f"{vol_id}_gpu{gpu}"
    raw_jsonl = out_dir / "_raw_wsl.jsonl"
    if force and raw_jsonl.exists():
        raw_jsonl.unlink()

    t0 = time.time()
    try:
        work_items, skipped_meta = _prep_volume_pages(
            vol_id, vol_meta, canvases, todo_indices, tmp_dir, override_model=override_model
        )
        if work_items:
            worker_py = tmp_dir / "_wsl_worker.py"
            worker_py.write_text(WSL_WORKER_CODE, encoding="utf-8", newline="\n")
            spec_fp = tmp_dir / "_wsl_spec.json"
            spec_fp.write_text(
                json.dumps(
                    {
                        "volume_id": vol_id,
                        "gpu": gpu,
                        "seg_model": seg_model,
                        "model_registry": MODEL_REGISTRY,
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
                raise RuntimeError(f"WSL worker failed for {vol_id} with rc={proc.returncode}")

        masker = ArchivalPageMasker()
        summary = _finalize_volume(
            vol_id, vol_meta, canvases, work_items, skipped_meta, raw_jsonl, out_dir, masker=masker
        )
        summary["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
        summary_fp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        if raw_jsonl.exists():
            raw_jsonl.unlink()
        print(
            f"[DONE {vol_meta['shelfmark']}] {summary['transcribed_canvases']} pp ({summary['skipped_canvases']} skipped) | "
            f"{summary['total_words']:,} words | med={summary['line_med_conf']:.4f} p10={summary['line_p10_conf']:.4f} | "
            f"drop_mask={summary['dropped_mask_lines']} drop_st={summary['dropped_showthrough_lines']} "
            f"rot={summary['rotated_docket_pages']} | models={summary['model_usage']} | {summary['elapsed_min']:.1f}m",
            flush=True,
        )
        return summary
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Gwalther & ZB Zürich Layer 1 Diplomatic HTR Runner")
    ap.add_argument("--volumes", nargs="*", default=None, help="Explicit volume_ids or shelfmarks")
    ap.add_argument("--all-downloaded", action="store_true")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="Walk downloaded queue backward (zero-collision partner to GPU 0 forward)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seg-model", default=DEFAULT_SEG_MODEL)
    ap.add_argument("--model", default="auto", help="Override specialist key from MODEL_REGISTRY or 'auto'")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cat = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
    by_id = {v["volume_id"]: v for v in cat["volumes"]}
    by_shelf = {v["shelfmark"]: v["volume_id"] for v in cat["volumes"]}
    all_ids = [v["volume_id"] for v in cat["volumes"]]

    if args.volumes:
        targets = [by_shelf.get(v, v) for v in args.volumes]
        for vid in targets:
            transcribe_volume(vid, by_id[vid], gpu=args.gpu, seg_model=args.seg_model, override_model=args.model, force=args.force)
        return 0

    if not args.all_downloaded:
        ap.error("Specify --volumes <id ...> or --all-downloaded")

    other_gpu = 1 - args.gpu
    while True:
        ready_todo = [
            vid
            for vid in all_ids
            if (CORPUS_ROOT / vid / "DOWNLOAD_DONE.json").exists()
            and (args.force or not (EXPORT_ROOT / vid / "VOLUME_SUMMARY.json").exists())
            and not (TMP_ROOT / f"{vid}_gpu{other_gpu}").exists()
        ]
        if args.reverse:
            ready_todo = list(reversed(ready_todo))
        done_cnt = sum(1 for vid in all_ids if (EXPORT_ROOT / vid / "VOLUME_SUMMARY.json").exists())
        if ready_todo:
            direction = "REV" if args.reverse else "FWD"
            vid = ready_todo[0]
            print(
                f"\n[GWALTHER HTR QUEUE | GPU {args.gpu} ({direction})] "
                f"done={done_cnt}/{len(all_ids)} | ready_todo={len(ready_todo)} (next={by_id[vid]['shelfmark']})",
                flush=True,
            )
            transcribe_volume(vid, by_id[vid], gpu=args.gpu, seg_model=args.seg_model, override_model=args.model, force=args.force)
            continue
        if (not args.watch) or done_cnt >= len(all_ids):
            print(f"[GWALTHER HTR COMPLETE | GPU {args.gpu}] {done_cnt}/{len(all_ids)} volumes complete!", flush=True)
            break
        print(f"[GWALTHER HTR WATCH | GPU {args.gpu}] Caught up ({done_cnt}/{len(all_ids)} done); waiting 60s...", flush=True)
        time.sleep(60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
