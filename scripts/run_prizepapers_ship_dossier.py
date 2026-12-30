#!/usr/bin/env python3
"""End-to-end Layer 1 Diplomatic HTR + 90/180/270 Wrapper Rotation + 2D Table Reconstruction
for a complete captured ship dossier from the Prize Papers Portal (`portal.prizepapers.de`, 1652-1815).

Features:
  - Polite Goobi IIIF manifest + image downloader (`--download-only`, resume-safe, local cache ONLY;
    strictly respects TNA image terms: zero raw image redistribution!).
  - Automatic Prize Papers studio white-ruler top cropper (`_crop_prizepapers_ruler`).
  - Automatic 0° / 90° / 180° / 270° folded-wrapper & sideways-docket orientation rescue.
  - Language-aware Kraken 7 PP-OCRv6 specialist routing (18c French/Maritime, German Kurrent,
    Modern Cursive EN, PP-OCRv6 0-shot NL/ES).
  - Automatic 2D Archival Table Reconstruction + Historical Currency Checksum (`tables.py`)
    exporting per-page `.json`, `.csv`, and `.md` tables alongside diplomatic `.jsonl` & `.txt`.
  - Pure Layer 1 diplomatic output (`human_verified: false`, ZERO LLM translations).
"""
from __future__ import annotations

import argparse
import json
import re
import ssl
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.tables import reconstruct_archival_table
from wave6_ppocrv6_engine import CUDA_ENV, CUDA_PY, ROCM_PY, win_to_wsl

CTX = ssl.create_default_context()
UA = {"User-Agent": "RediscoverResearch/1.0 (historical-ocr-ship-dossier; polite-client)"}
SEG_MODEL = "~/kraken-models/blla_wave10_commercial.mlmodel"


def _slugify(bundle: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", bundle.lower()).strip("_")


def _get_bytes(url: str, timeout: int = 35, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for att in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
                return r.read()
        except Exception as e:
            last_err = e
            time.sleep(1.5 * att)
    assert last_err is not None
    raise last_err


def _meta_dict(mf: dict) -> dict[str, str]:
    out = {}
    for m in mf.get("metadata") or []:
        k = str(m.get("label") or "").strip()
        v = m.get("value")
        if isinstance(v, list):
            v = "; ".join(str(x) for x in v)
        out[k] = str(v or "").strip()
    return out


def download_dossier(bundle: str, cache_dir: Path, max_docs: int = 0) -> dict[str, Any]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    img_root = cache_dir / "images"
    img_root.mkdir(parents=True, exist_ok=True)

    # Paginate Goobi /api/v1/records/list/ until all documents in the HCA ship bundle are collected
    all_items: list[dict] = []
    seen_ids: set[str] = set()
    first = 0
    rows = 100
    q = urllib.parse.quote(f'PI:prizepapers_document_* AND "{bundle}"')
    while True:
        url = f"https://portal.prizepapers.de/api/v1/records/list/?query={q}&first={first}&rows={rows}"
        col = json.loads(_get_bytes(url).decode("utf-8"))
        batch = col.get("orderedItems") or []
        if not batch:
            break
        added = 0
        for it in batch:
            mf_url = str(it.get("@id") or "")
            if "prizepapers_document_" in mf_url and mf_url not in seen_ids:
                seen_ids.add(mf_url)
                all_items.append(it)
                added += 1
        if len(batch) < rows or added == 0:
            break
        first += rows
        time.sleep(0.25)

    if max_docs > 0:
        all_items = all_items[:max_docs]

    print(f"[DOSSIER] Found {len(all_items)} digitized documents for bundle '{bundle}'", flush=True)
    import concurrent.futures

    def _fetch_one_doc(args_tup: tuple[int, dict]) -> tuple[int, dict[str, Any] | None, int, int, int]:
        d_idx, it = args_tup
        mf_url = str(it.get("@id") or "")
        rec_id = mf_url.rstrip("/").split("/")[-2]
        short_id = rec_id.replace("prizepapers_document_", "")[:10]
        doc_dir = img_root / f"{d_idx:03d}_{short_id}"
        doc_dir.mkdir(parents=True, exist_ok=True)
        mf_cache = doc_dir / "_manifest.json"

        try:
            if mf_cache.exists() and mf_cache.stat().st_size > 100:
                mf = json.loads(mf_cache.read_text(encoding="utf-8"))
            else:
                raw_mf = _get_bytes(mf_url)
                mf = json.loads(raw_mf.decode("utf-8"))
                mf_cache.write_bytes(raw_mf)
                time.sleep(0.08)
        except Exception as e:
            print(f"  [WARN] manifest failed for {rec_id}: {e}", flush=True)
            return d_idx, None, 0, 0, 0

        md = _meta_dict(mf)
        ref = md.get("Reference number") or md.get("Shelfmark") or rec_id
        if bundle.lower() not in ref.lower() and bundle.lower() not in json.dumps(md).lower():
            return d_idx, None, 0, 0, 0

        seqs = mf.get("sequences") or []
        canvases = seqs[0].get("canvases", []) if seqs else []
        doc_pages: list[dict[str, Any]] = []
        p_tot = p_ok = p_fail = 0

        for c_idx, c in enumerate(canvases):
            p_tot += 1
            imgs = c.get("images") or []
            res = imgs[0].get("resource") or {} if imgs else {}
            svc = res.get("service") or {}
            svc_id = str(svc.get("@id") or "").rstrip("/")
            if svc_id:
                img_url = f"{svc_id}/full/1600,/0/default.jpg"
            else:
                img_url = str(res.get("@id") or "")
            dst = doc_dir / f"p{c_idx + 1:03d}.jpg"
            if dst.exists() and dst.stat().st_size > 4000:
                p_ok += 1
            elif img_url:
                try:
                    raw = _get_bytes(img_url, timeout=45)
                    dst.write_bytes(raw)
                    p_ok += 1
                    time.sleep(0.08)
                except Exception:
                    if svc_id:
                        try:
                            raw = _get_bytes(f"{svc_id}/full/1200,/0/default.jpg", timeout=45)
                            dst.write_bytes(raw)
                            p_ok += 1
                        except Exception:
                            p_fail += 1
                            continue
                    else:
                        p_fail += 1
                        continue
            doc_pages.append({
                "page_num": c_idx + 1,
                "canvas_label": str(c.get("label") or f"p{c_idx + 1}"),
                "canvas_id": str(c.get("@id") or ""),
                "iiif_service_id": svc_id,
                "image_path": str(dst.resolve()),
                "image_path_wsl": win_to_wsl(dst.resolve()),
            })

        meta_entry = {
            "doc_idx": d_idx,
            "doc_id": f"{d_idx:03d}_{short_id}",
            "record_id": rec_id,
            "ref_number": ref,
            "title": str(mf.get("label") or md.get("Title") or rec_id),
            "date": md.get("Date") or md.get("Date of origin") or "",
            "doc_type": md.get("Document type") or md.get("Type") or "",
            "languages_raw": md.get("Language(s)") or "",
            "manifest_url": mf_url,
            "license": "https://portal.prizepapers.de/termsofuse/",
            "n_pages": len(doc_pages),
            "pages": doc_pages,
        }
        return d_idx, meta_entry, p_tot, p_ok, p_fail

    docs_by_idx: dict[int, dict[str, Any]] = {}
    tot_pages = tot_ok = tot_fail = done_docs = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for d_idx, entry, pt, po, pf in pool.map(_fetch_one_doc, list(enumerate(all_items))):
            done_docs += 1
            tot_pages += pt
            tot_ok += po
            tot_fail += pf
            if entry is not None:
                docs_by_idx[d_idx] = entry
            if done_docs % 15 == 0 or done_docs == len(all_items):
                print(f"  [DL] {done_docs}/{len(all_items)} docs | pages ok={tot_ok}/{tot_pages} fail={tot_fail}", flush=True)

    docs_meta = [docs_by_idx[i] for i in sorted(docs_by_idx)]

    catalog = {
        "bundle": bundle,
        "n_docs": len(docs_meta),
        "n_pages": tot_ok,
        "n_failed": tot_fail,
        "image_rights_notice": "Images reproduced by permission of The National Archives, London, England (research cache ONLY; zero raw image redistribution).",
        "docs": docs_meta,
    }
    (cache_dir / "dossier_catalog.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DOSSIER READY] {len(docs_meta)} docs, {tot_ok} pages cached in {cache_dir}", flush=True)
    return catalog


def _pick_model_tag(doc: dict[str, Any]) -> str:
    langs = (doc.get("languages_raw") or "").lower()
    dtype = (doc.get("doc_type") or "").lower()
    if "french" in langs:
        return "french_18c"
    if "german" in langs:
        return "german_kurrent"
    if "english" in langs:
        return "modern_cursive_en"
    if "dutch" in langs or "spanish" in langs:
        return "ppocrv6_0shot"
    if "account" in dtype:
        return "french_18c"
    return "ppocrv6_0shot"


def run_dossier_htr(
    bundle: str,
    cache_dir: Path,
    export_dir: Path,
    *,
    backend: str = "cuda",
    cuda_device: int = 0,
    fr_model_wsl: str = "",
    tables_only: bool = False,
) -> int:
    catalog = json.loads((cache_dir / "dossier_catalog.json").read_text(encoding="utf-8"))
    export_dir.mkdir(parents=True, exist_ok=True)
    tables_dir = export_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    models_map = {
        "french_18c": fr_model_wsl or "~/kraken-models/french_18c_maritime_ppocrv6_ft_synth_v1.safetensors",
        "german_kurrent": "~/kraken-models/german_kurrent_ppocrv6_ft_synth_v2.safetensors",
        "modern_cursive_en": "~/kraken-models/modern_cursive_ppocrv6_ft_synth_v3.safetensors",
        "ppocrv6_0shot": "~/kraken-models/pp-ocrv6-medium.safetensors",
    }

    # Build flat page task list grouped by assigned model for zero model-reload overhead!
    # Run archival_page_masker_v3.onnx on Windows CPU (~33ms/page) to supply Do-No-Harm spine-bleed
    # guidance to the WSL2 worker before recognition!
    from rediscover.ocr.preprocess import get_archival_page_masker
    masker = None if tables_only else get_archival_page_masker()

    tasks: list[dict[str, Any]] = []
    for doc in catalog["docs"]:
        mtag = _pick_model_tag(doc)
        is_wrapper_doc = any(k in (doc.get("doc_type") or "").lower() for k in ("wrapper", "docket", "envelope", "cover"))
        for pg in doc["pages"]:
            if not Path(pg["image_path"]).exists():
                continue
            mask_meta: dict[str, Any] = {}
            if masker is not None:
                try:
                    bgr_m = cv2.imread(pg["image_path"], cv2.IMREAD_COLOR)
                    if bgr_m is not None:
                        pr = masker.predict(bgr_m)
                        mask_meta = {
                            "mask_layout": pr.layout_type,
                            "mask_safe_strip": bool(pr.safe_to_strip_bleed),
                            "mask_spine_x": pr.spine_x_norm,
                            "mask_bleed_side": pr.bleed_side,
                            "mask_has_art": bool(pr.has_artifact),
                        }
                except Exception:
                    mask_meta = {}
            tasks.append({
                "doc_id": doc["doc_id"],
                "ref_number": doc["ref_number"],
                "title": doc["title"],
                "date": doc["date"],
                "doc_type": doc["doc_type"],
                "languages_raw": doc["languages_raw"],
                "page_num": pg["page_num"],
                "canvas_label": pg["canvas_label"],
                "canvas_id": pg["canvas_id"],
                "iiif_service_id": pg["iiif_service_id"],
                "image_path": pg["image_path"],
                "image_path_wsl": pg["image_path_wsl"],
                "model_tag": mtag,
                "check_rotations": is_wrapper_doc or (pg["page_num"] in (1, doc["n_pages"])),
                **mask_meta,
            })

    spec_path = export_dir / "_htr_spec.json"
    out_jsonl = export_dir / "pages_ocr.jsonl"
    worker_py = export_dir / "_htr_worker.py"
    spec_path.write_text(
        json.dumps(
            {
                "backend": backend,
                "seg_model": SEG_MODEL,
                "models_map": models_map,
                "tasks": tasks,
                "out_jsonl_wsl": win_to_wsl(out_jsonl),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    worker_code = r'''
import json, os, time, unicodedata
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
from kraken import blla
from kraken.lib import vgsl
from kraken.models import load_models
from kraken.configs import RecognitionInferenceConfig

spec = json.loads(Path(os.environ["PP_DOSSIER_SPEC"]).read_text(encoding="utf-8"))
out_jsonl = Path(spec["out_jsonl_wsl"])

done_keys = set()
if out_jsonl.exists():
    for line in out_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                r = json.loads(line)
                done_keys.add((r["doc_id"], int(r["page_num"])))
            except Exception:
                pass

todo = [t for t in spec["tasks"] if (t["doc_id"], int(t["page_num"])) not in done_keys]
print(f"[DOSSIER HTR | {spec['backend']}] total={len(spec['tasks'])} done={len(done_keys)} todo={len(todo)}", flush=True)
if not todo:
    raise SystemExit(0)

seg_net = vgsl.TorchVGSLModel.load_model(os.path.expanduser(spec["seg_model"]))
seg_dev = "cuda:0" if spec["backend"] == "cuda" else "cpu"
print(f"[SEG MODEL] {Path(spec['seg_model']).name} on {seg_dev}", flush=True)

def _crop_ruler(im: Image.Image) -> tuple[Image.Image, int]:
    arr = np.array(im)
    h, w = arr.shape[:2]
    gray = arr.mean(axis=2)
    row_mean = gray.mean(axis=1)
    dark_rows = [y for y in range(int(h * 0.06), int(h * 0.26)) if row_mean[y] < 58.0]
    if dark_rows:
        cut_y = max(dark_rows)
        if gray[cut_y + 10 :].mean() > 55.0:
            return im.crop((0, cut_y, w, h)), cut_y
    return im, 0

def _filter_spine_bleed_seg(im_rot: Image.Image, seg):
    """Post-BLLA / pre-recognition zero-crossing facing-page spine bleed filter (pure NumPy)."""
    arr = np.array(im_rot)
    h, w = arr.shape[:2]
    if h < 200 or w < 200 or len(seg.lines) < 4:
        return seg, None
    gray = arr.mean(axis=2).astype(np.float32) if arr.ndim == 3 else arr.astype(np.float32)
    step = max(1, w // 600)
    small = gray[::step, ::step]
    sh, sw = small.shape
    y0, y1 = int(0.20 * sh), int(0.85 * sh)
    crop = small[y0:y1, :]
    main_med = float(np.median(crop[:, int(0.35 * sw) : int(0.65 * sw)]))
    if main_med < 80.0:
        return seg, None
    col_med = np.median(crop, axis=0)
    k = max(11, int(0.05 * sw) | 1)
    pad = k // 2
    padded = np.pad(col_med, (pad, pad), mode="edge")
    bg = np.convolve(padded, np.ones(k, dtype=np.float32) / float(k), mode="valid")
    dip = bg - col_med

    spans = []
    for ln in seg.lines:
        pts = list(ln.boundary or []) or list(ln.baseline or [])
        if pts:
            xs = [float(pt[0]) for pt in pts]
            spans.append((min(xs), max(xs), 0.5 * (min(xs) + max(xs))))
        else:
            spans.append(None)
    valid_spans = [s for s in spans if s is not None]
    if len(valid_spans) < 4:
        return seg, None

    best = None
    for side in ("left", "right"):
        if side == "left":
            edge_med = float(np.median(crop[:, int(0.01 * sw) : int(0.10 * sw)]))
            x_lo, x_hi = int(0.11 * sw), int(0.27 * sw)
        else:
            edge_med = float(np.median(crop[:, int(0.90 * sw) : int(0.99 * sw)]))
            x_lo, x_hi = int(0.73 * sw), int(0.89 * sw)
        if edge_med < 0.55 * main_med:
            continue
        search = dip[x_lo:x_hi]
        if search.size == 0:
            continue
        bi = int(np.argmax(search))
        bdip = float(search[bi])
        sx = x_lo + bi
        if bdip < 6.5:
            continue
        smin = crop[:, max(0, sx - 2) : min(sw, sx + 3)].min(axis=1)
        lref = np.median(crop[:, max(0, sx - 18) : max(1, sx - 5)], axis=1)
        rref = np.median(crop[:, min(sw - 1, sx + 5) : min(sw, sx + 18)], axis=1)
        dfrac = float(((0.5 * (lref + rref) - smin) > 14.0).mean())
        if dfrac < 0.60:
            continue
        snorm = sx / float(sw)
        spx = snorm * float(w)
        tol = 0.015 * float(w)
        crossing = sum(1 for x0, x1, _ in valid_spans if x0 < (spx - tol) and x1 > (spx + tol))
        if crossing / float(len(valid_spans)) > 0.10:
            continue
        bleed_cnt = sum(1 for _, _, cx in valid_spans if (cx < spx if side == "left" else cx > spx))
        if bleed_cnt == 0 or (len(valid_spans) - bleed_cnt) < 4:
            continue
        cand = {"side": side, "spine_x_norm": round(snorm, 4), "dip": round(bdip, 1), "dark_frac": round(dfrac, 3), "bleed_lines": bleed_cnt}
        if best is None or (cand["dark_frac"], cand["dip"]) > (best["dark_frac"], best["dip"]):
            best = cand
    if best is None:
        return seg, None
    spx = best["spine_x_norm"] * float(w)
    kept_lines = [
        ln for ln, sp in zip(seg.lines, spans)
        if sp is None or (sp[2] >= spx if best["side"] == "left" else sp[2] <= spx)
    ]
    seg.lines = kept_lines
    return seg, best

def _run_one_orient(im_rot: Image.Image, net, mask_hint=None):
    seg = blla.segment(im_rot, model=seg_net, device=seg_dev)
    if not seg.lines:
        return [], 0.0, 0, None
    spine_info = None
    if mask_hint is not None and "mask_safe_strip" in mask_hint:
        # Trust ArchivalPageMasker v3 Do-No-Harm policy + verify zero-crossing text-line invariant!
        if mask_hint.get("mask_safe_strip") and mask_hint.get("mask_spine_x") and mask_hint.get("mask_bleed_side"):
            w = im_rot.width
            spx = float(mask_hint["mask_spine_x"]) * float(w)
            tol = 0.015 * float(w)
            side = str(mask_hint["mask_bleed_side"])
            spans = []
            for ln in seg.lines:
                pts = list(ln.boundary or []) or list(ln.baseline or [])
                if pts:
                    xs = [float(pt[0]) for pt in pts]
                    spans.append((min(xs), max(xs), 0.5 * (min(xs) + max(xs))))
                else:
                    spans.append(None)
            valid = [s for s in spans if s is not None]
            crossing = sum(1 for x0, x1, _ in valid if x0 < (spx - tol) and x1 > (spx + tol))
            if len(valid) >= 4 and (crossing / float(len(valid))) <= 0.12:
                kept = [
                    ln for ln, sp in zip(seg.lines, spans)
                    if sp is None or (sp[2] >= spx if side == "left" else sp[2] <= spx)
                ]
                dropped_n = len(seg.lines) - len(kept)
                if len(kept) >= 2 and dropped_n > 0:
                    seg.lines = kept
                    spine_info = {
                        "source": "page_masker_v3",
                        "layout": mask_hint.get("mask_layout"),
                        "side": side,
                        "spine_x_norm": round(float(mask_hint["mask_spine_x"]), 4),
                        "bleed_lines": dropped_n,
                    }
    else:
        seg, spine_info = _filter_spine_bleed_seg(im_rot, seg)
    if not seg.lines:
        return [], 0.0, 0, spine_info
    preds = list(net.predict(im_rot, seg))
    lines_det = []
    confs = []
    for i_p, p in enumerate(preds):
        txt = unicodedata.normalize("NFC", p.prediction.strip())
        if not txt:
            continue
        lc = float(sum(p.confidences) / len(p.confidences)) if p.confidences else 0.0
        confs.append(lc)
        pts = list(seg.lines[i_p].boundary or []) or list(seg.lines[i_p].baseline or [])
        if pts:
            xs = [int(pt[0]) for pt in pts]
            ys = [int(pt[1]) for pt in pts]
            bbox = [min(xs), min(ys), max(xs), max(ys)]
        else:
            bbox = None
        lines_det.append({"text": txt, "confidence": round(lc, 4), "bbox": bbox})
    confs.sort()
    med = confs[len(confs) // 2] if confs else 0.0
    n_words = sum(len(x["text"].split()) for x in lines_det)
    return lines_det, med, n_words, spine_info

by_model = defaultdict(list)
for t in todo:
    by_model[t["model_tag"]].append(t)

t0 = time.time()
done_now = 0
with out_jsonl.open("a", encoding="utf-8") as out_f:
    for mtag, mtasks in by_model.items():
        mp = os.path.expanduser(spec["models_map"][mtag])
        if not Path(mp).exists():
            mp = os.path.expanduser(spec["models_map"]["ppocrv6_0shot"])
        print(f"\n[LOAD MODEL] {mtag} -> {Path(mp).name} ({len(mtasks)} pages)", flush=True)
        net = load_models(mp, tasks=["recognition"])[0]
        bs = 24 if spec["backend"] == "cuda" else 12
        cfg = RecognitionInferenceConfig(accelerator="cuda", device=1, precision="32-true", batch_size=bs)
        net.prepare_for_inference(cfg)

        for t in mtasks:
            im0, cut_y = _crop_ruler(Image.open(t["image_path_wsl"]).convert("RGB"))
            best_deg = 0
            best_lines, best_med, best_words, best_spine = _run_one_orient(im0, net, mask_hint=t)
            best_score = best_words * (best_med ** 2)
            best_size = [im0.width, im0.height]

            # Auto-probe 90 / 180 / 270° if folded wrapper/docket OR sparse/low-confidence at 0°!
            if (t["check_rotations"] and (best_med < 0.86 or best_words < 18)) or (best_med < 0.76 and len(best_lines) <= 25):
                for deg in (90, 180, 270):
                    im_r = im0.rotate(-deg, expand=True)
                    ld, md, nw, sp_r = _run_one_orient(im_r, net)
                    sc = nw * (md ** 2)
                    if sc > best_score * 1.15 and md >= max(0.65, best_med - 0.03):
                        best_deg = deg
                        best_lines, best_med, best_words, best_spine = ld, md, nw, sp_r
                        best_score = sc
                        best_size = [im_r.width, im_r.height]

            rec = {
                "doc_id": t["doc_id"],
                "ref_number": t["ref_number"],
                "title": t["title"],
                "date": t["date"],
                "doc_type": t["doc_type"],
                "languages_raw": t["languages_raw"],
                "page_num": t["page_num"],
                "canvas_label": t["canvas_label"],
                "canvas_id": t["canvas_id"],
                "iiif_service_id": t["iiif_service_id"],
                "human_verified": False,
                "model_used": Path(mp).name,
                "seg_model": Path(spec["seg_model"]).name,
                "ruler_cut_y": cut_y,
                "applied_rotation_deg": best_deg,
                "spine_bleed": best_spine,
                "image_size": best_size,
                "n_lines": len(best_lines),
                "n_words": best_words,
                "median_conf": round(best_med, 4),
                "text": "\n".join(x["text"] for x in best_lines),
                "lines": best_lines,
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            done_now += 1
            if done_now % 15 == 0 or done_now == len(todo) or best_deg != 0:
                rate = done_now / max(1e-3, (time.time() - t0) / 3600.0)
                rot_tag = f" [ROT {best_deg}°]" if best_deg else ""
                sample = (best_lines[0]["text"][:45] if best_lines else "<blank>")
                print(f"  [HTR] {done_now}/{len(todo)} ({rate:.0f} pp/hr) | {t['doc_id']} p{t['page_num']}{rot_tag} | {best_words:3d}w conf={best_med:.3f} | {sample}", flush=True)
        del net
'''
    if not tables_only:
        worker_py.write_text(worker_code.strip() + "\n", encoding="utf-8", newline="\n")

        if backend == "cuda":
            cmd = f"{CUDA_ENV}; CUDA_VISIBLE_DEVICES={int(cuda_device)} PP_DOSSIER_SPEC={win_to_wsl(spec_path)!r} {CUDA_PY} {win_to_wsl(worker_py)!r}"
        else:
            cmd = (
                "HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 "
                "MIOPEN_FIND_MODE=FAST TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=3 "
                f"PP_DOSSIER_SPEC={win_to_wsl(spec_path)!r} {ROCM_PY} {win_to_wsl(worker_py)!r}"
            )
        proc = subprocess.run(["wsl", "--", "bash", "-lc", cmd], check=False)
        if proc.returncode != 0:
            return int(proc.returncode)

    # Post-pass: 2D Archival Table Reconstruction + Historical Currency Checksum on every page!
    print("\n[TABLES] Running 2D Archival Table Reconstruction + Currency Checksum across dossier...", flush=True)
    # Remove any stale table exports from prior runs before regenerating
    for stale in tables_dir.glob("*"):
        if stale.is_file() and stale.suffix in (".json", ".csv", ".md"):
            stale.unlink()
    img_lookup = {
        (doc["doc_id"], int(pg["page_num"])): pg["image_path"]
        for doc in catalog["docs"]
        for pg in doc["pages"]
    }
    rows_all = [json.loads(x) for x in out_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
    tables_found: list[dict[str, Any]] = []
    rot_counts: Counter[int] = Counter()
    lang_counts: Counter[str] = Counter()
    tot_words = 0

    for r in rows_all:
        rot = int(r.get("applied_rotation_deg", 0))
        rot_counts[rot] += 1
        lang_counts[r.get("languages_raw") or "Unknown"] += 1
        tot_words += int(r.get("n_words", 0))
        if len(r.get("lines") or []) < 6:
            continue
        img_p = img_lookup.get((r["doc_id"], int(r["page_num"])))
        bgr = None
        if img_p and Path(img_p).exists():
            im_p = Image.open(img_p).convert("RGB")
            cy = int(r.get("ruler_cut_y", 0))
            if cy > 0:
                im_p = im_p.crop((0, cy, im_p.width, im_p.height))
            if rot != 0:
                im_p = im_p.rotate(-rot, expand=True)
            bgr = cv2.cvtColor(np.array(im_p), cv2.COLOR_RGB2BGR)
        t_res = reconstruct_archival_table(r["lines"], bgr=bgr, currency_system="auto")
        if t_res.is_table:
            tid = f"{r['doc_id']}_p{int(r['page_num']):03d}"
            (tables_dir / f"{tid}.json").write_text(json.dumps(t_res.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
            (tables_dir / f"{tid}.csv").write_text(t_res.csv_text, encoding="utf-8")
            (tables_dir / f"{tid}.md").write_text(t_res.markdown + "\n", encoding="utf-8")
            tables_found.append({
                "table_id": tid,
                "ref_number": r["ref_number"],
                "title": r["title"],
                "doc_type": r["doc_type"],
                "n_rows": t_res.n_rows,
                "n_cols": t_res.n_cols,
                "mode": t_res.detection_mode,
                "checksum": t_res.checksum,
                "markdown_file": f"tables/{tid}.md",
            })

    (export_dir / "tables_index.json").write_text(json.dumps(tables_found, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write clean Layer 1 dossier summary report (ZERO translations!)
    confs = sorted(r["median_conf"] for r in rows_all if r.get("n_words", 0) > 0)
    med_conf = confs[len(confs) // 2] if confs else 0.0
    md = [
        f"# Prize Papers Complete Captured Ship Dossier — `{bundle}` (Layer 1 Diplomatic HTR + 2D Tables)\n",
        f"- **Documents:** `{catalog['n_docs']}` · **Pages Transcribed:** `{len(rows_all)}` · **Words:** `{tot_words:,}` · **Median Conf:** `{med_conf:.4f}`",
        f"- **Auto-Rotated Wrapper/Sideways Pages (`90°/180°/270°`):** `{dict(rot_counts)}`",
        f"- **Structured 2D Tables Reconstructed:** `{len(tables_found)}` (saved in `tables/*.{{json,csv,md}}`)",
        f"- **Provenance:** Pure Layer 1 diplomatic HTR (`human_verified: false`, zero translations; TNA images strictly local cache only).\n",
        "## Reconstructed 2D Tables & Currency Checksums\n",
        "| Table ID | Ref | Doc Type | Shape | Mode | Currency Checksum |",
        "|---|---|---|---|---|---|",
    ]
    for tf in tables_found:
        cs = tf.get("checksum") or {}
        cs_str = f"{cs.get('computed_formatted', '—')} ({cs.get('currency_system', '')})" if cs else "—"
        md.append(f"| `{tf['table_id']}` | `{tf['ref_number']}` | {tf['doc_type'][:22]} | {tf['n_rows']}×{tf['n_cols']} | `{tf['mode']}` | {cs_str} |")

    (export_dir / "DOSSIER_SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nDOSSIER COMPLETE -> {export_dir / 'DOSSIER_SUMMARY.md'} ({len(rows_all)} pp, {tot_words:,} words, {len(tables_found)} tables, rots={dict(rot_counts)})", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True, help="HCA ship capture bundle prefix, e.g. 'HCA 32/108/2'")
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--htr", action="store_true")
    ap.add_argument("--tables-only", action="store_true", help="Re-run CPU 2D table reconstruction on existing pages_ocr.jsonl")
    ap.add_argument("--backend", choices=("cuda", "rocm"), default="cuda")
    ap.add_argument("--cuda-device", type=int, default=0, help="CUDA GPU index (0 or 1 for dual-RTX-5060-Ti!)")
    ap.add_argument("--fr-model", default="", help="Optional WSL path to 18c French model")
    ap.add_argument("--max-docs", type=int, default=0)
    args = ap.parse_args()

    slug = _slugify(args.bundle)
    cache_dir = ROOT / f"data/corpora_htr/prizepapers_{slug}"
    export_dir = ROOT / f"data/exports/prizepapers_{slug}"

    if args.download_only or not (cache_dir / "dossier_catalog.json").exists():
        download_dossier(args.bundle, cache_dir, max_docs=args.max_docs)
    if args.htr or args.tables_only:
        return run_dossier_htr(
            args.bundle,
            cache_dir,
            export_dir,
            backend=args.backend,
            cuda_device=args.cuda_device,
            fr_model_wsl=args.fr_model,
            tables_only=args.tables_only,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
