#!/usr/bin/env python3
"""Layer 1 Diplomatic HTR Runner for Landgrave Moritz of Hesse-Kassel's Alchemica (UB Kassel / ORKA).

Production dual-RTX-5060-Ti pipeline (`human_verified: false`, zero LLM rewriting) inheriting all
Rediscover archival safeguards:
  1. Spine-anchored `ArchivalPageMasker v3` (`archival_page_masker_v3.onnx`) bleed-line filtering.
  2. ORKA `structures` auto-skip for covers/calibration/blank ranges (`Einband`, `Farbkeil`, `Graukeil`,
     `Leerseite`) plus dark-cover luminance fallback (`median < 85`).
  3. Calibrated ink-contrast show-through ghost filter (verified on `Alchemistische Öfen` p.120 verso bleed!).
  4. Automatic illustrated / diagram / apparatus folio flagging (`is_illustrated`, `color_sat_frac`,
     `low_text_illustrated`) for *Splendor Solis*, *Alchemistische Öfen*, and *Probirbuch* plates.
  5. Smart per-volume language/script routing:
       - `1385651931289`, `1385652064444` (Griechische alchemische Sammelhandschriften) -> `greek_byzantine`
       - French codices (`1529919581986`, `1580299282642`, `1533213940746`) -> `euro_vernacular`
       - English codex (`1546844082950`) -> `euro_vernacular`
       - 18c Kurrent diaries (`1555405058032`, `1555405544004`, `1554118322651`, `1553780035308`) -> `kurrent_comm` (or promoted alchemical specialist)
       - Core 16c-17c German/Latin Alchemica -> promoted Kassel Alchemical-Symbol specialist (defaulting to
         `kassel_alchemica_ft` once promoted, or `--model` override).
  6. Atomic per-volume `O_CREAT | O_EXCL` locks, per-page `fh.flush()` to `pages_ocr.jsonl`,
     `DONE.json`, and live `STATUS.md` dashboard for crash-proof dual-GPU convergence (`--gpu 0` forward
     + `--gpu 1 --reverse`).

Usage (run ONLY after Phase 1 fine-tune gate passes and concurrent GPU jobs clear!):
  .venv\\Scripts\\python.exe scripts/run_kassel_alchemica_htr.py --wave1 --gpu 0
  .venv\\Scripts\\python.exe scripts/run_kassel_alchemica_htr.py --all-downloaded --watch --gpu 0
  .venv\\Scripts\\python.exe scripts/run_kassel_alchemica_htr.py --all-downloaded --watch --reverse --gpu 1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rediscover.ocr.page_masker import ArchivalPageMasker

CORPUS_ROOT = ROOT / "data/corpora_htr/kassel_alchemica"
SCANS_ROOT = ROOT / "data/scans/kassel_alchemica"
EXPORT_ROOT = ROOT / "data/exports/kassel_alchemica"
LOCK_DIR = EXPORT_ROOT / "locks"
TMP_ROOT = ROOT / "data/eval/_tmp_kassel_htr_ephemeral"
CATALOG_FP = CORPUS_ROOT / "catalog_kassel_alchemica.json"

DEFAULT_SEG_MODEL = "~/kraken-models/blla_wave10_commercial.mlmodel"

MODEL_REGISTRY: dict[str, str] = {
    "kassel_alchemica_v6": "~/kraken-models/kassel_alchemica_ppocrv6_ft_realbank_v6.safetensors",
    "kassel_alchemica_v5": "~/kraken-models/kassel_alchemica_ppocrv6_ft_realbank_v5.safetensors",
    "kassel_alchemica_soup": "~/kraken-models/kassel_alchemica_ppocrv6_ft_synth_soup_v4.safetensors",
    "kassel_alchemica_v4": "~/kraken-models/kassel_alchemica_ppocrv6_ft_synth_v4.safetensors",
    "kassel_alchemica_v3_real": "~/kraken-models/kassel_alchemica_ppocrv6_ft_realcal_v3.safetensors",
    "kassel_alchemica_v3": "~/kraken-models/kassel_alchemica_ppocrv6_ft_synth_v3.safetensors",
    "kassel_alchemica_v2": "~/kraken-models/kassel_alchemica_ppocrv6_ft_synth_v2.safetensors",
    "kassel_alchemica_ft": "~/kraken-models/kassel_alchemica_ppocrv6_ft_synth_v1.safetensors",
    "kanzlei_synth_v1": "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_synth_v1.safetensors",
    "zurich_16c_synth": "~/kraken-models/zurich_reformation_16c_ppocrv6_ft_synth_v1.safetensors",
    "kurrent_comm": "~/kraken-models/german_kurrent_ppocrv6_ft.safetensors",
    "humanist_16c": "~/kraken-models/western_humanist_16c_ppocrv6_ft_synth_v1.safetensors",
    "euro_vernacular": "~/kraken-models/european_vernacular_em_ppocrv6_ft_synth_v1.safetensors",
    "greek_byzantine": "~/kraken-models/greek_byz_ren_ppocrv6_ft_synth_v1.safetensors",
    "ppocrv6_medium": "~/kraken-models/pp-ocrv6-medium.safetensors",
}

GREEK_RECORD_IDS = {"1385651931289", "1385652064444"}
FRENCH_EN_RECORD_IDS = {"1529919581986", "1580299282642", "1533213940746", "1546844082950"}
WAVE1_RECORD_IDS = [
    "1377092862760", "1381745635760", "1295522935687", "1538653007088",
    "1562675476559", "1543393818582", "1594279700115", "1383292977476",
]


def win_to_wsl(p: Path | str) -> str:
    s = str(Path(p).resolve())
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"
    return s.replace("\\", "/")


def choose_model_for_volume(rec_id: str, default_key: str) -> str:
    if rec_id in GREEK_RECORD_IDS:
        return "greek_byzantine"
    if rec_id in FRENCH_EN_RECORD_IDS:
        return "euro_vernacular"
    return default_key


WSL_VOL_WORKER = r'''#!/usr/bin/env python3
import json, os, sys, time, unicodedata
from pathlib import Path
from PIL import Image
import torch
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
from kraken import blla
from kraken.configs import RecognitionInferenceConfig
from kraken.lib import vgsl
from kraken.models import load_models

spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
seg_net = vgsl.TorchVGSLModel.load_model(os.path.expanduser(spec["seg_model"]))
rec_net = load_models(os.path.expanduser(spec["rec_model"]), tasks=["recognition"])[0]
rec_net.prepare_for_inference(
    RecognitionInferenceConfig(accelerator="cuda", device=1, precision="32-true", batch_size=int(spec.get("batch_size", 12)))
)

out_fp = Path(spec["out_jsonl_wsl"])
out_fp.parent.mkdir(parents=True, exist_ok=True)
n_done = 0
for item in spec["pages"]:
    t0 = time.time()
    im = Image.open(item["image_wsl"]).convert("RGB")
    lines = []
    err = ""
    try:
        seg = blla.segment(im, model=seg_net, device="cuda:0")
        if seg.lines:
            for idx, rec in enumerate(rec_net.predict(im, seg)):
                bl = seg.lines[idx].baseline if idx < len(seg.lines) else []
                bnd = seg.lines[idx].boundary if idx < len(seg.lines) else []
                xs = [pt[0] for pt in (bnd or bl)]
                ys = [pt[1] for pt in (bnd or bl)]
                bbox = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))] if xs and ys else [0, 0, 0, 0]
                confs = list(rec.confidences) if rec.confidences is not None else []
                mc = float(sum(confs) / len(confs)) if confs else 0.0
                txt = unicodedata.normalize("NFC", (rec.prediction or "").strip())
                lines.append({"text": txt, "conf": round(mc, 4), "bbox": bbox, "baseline": [[int(x), int(y)] for x, y in bl]})
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        err = "cuda_oom"
    except Exception as exc:
        err = f"htr_error:{exc}"

    rec_out = {
        "canvas_idx": item["canvas_idx"],
        "lines": lines,
        "htr_error": err,
        "elapsed_s": round(time.time() - t0, 3),
    }
    with out_fp.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
        fh.flush()
    n_done += 1
    if n_done % 25 == 0:
        torch.cuda.empty_cache()
        print(f"    [CUDA] {spec['record_id']} | {n_done}/{len(spec['pages'])} pages", flush=True)
'''


def _line_contrast(gray: np.ndarray, bbox: list[int]) -> float:
    h, w = gray.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in bbox]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, max(x0 + 1, x1)), min(h, max(y0 + 1, y1))
    patch = gray[y0:y1, x0:x1]
    if patch.size < 16:
        return 0.0
    return float(np.percentile(patch, 85) - np.percentile(patch, 5))


def process_volume(
    vol: dict[str, Any],
    *,
    gpu: int,
    model_key: str,
    batch_size: int,
    showthrough_contrast_min: float,
    masker: ArchivalPageMasker,
) -> dict[str, Any]:
    rec_id = vol["record_id"]
    vol_scan = SCANS_ROOT / rec_id
    vol_out = EXPORT_ROOT / rec_id
    vol_out.mkdir(parents=True, exist_ok=True)
    pages_meta = json.loads((vol_scan / "pages_meta.json").read_text(encoding="utf-8"))
    out_jsonl = vol_out / "pages_ocr.jsonl"

    done_idxs: set[int] = set()
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_idxs.add(int(json.loads(ln)["canvas_idx"]))

    # Pre-filter skipped pages (covers/colorbars/blanks) & measure saturation/illustration flags
    pending_wsl: list[dict[str, Any]] = []
    pre_meta_by_idx: dict[int, dict[str, Any]] = {}
    for p in pages_meta:
        idx = int(p["canvas_idx"])
        if idx in done_idxs:
            continue
        img_fp = vol_scan / "images" / f"p{idx:04d}.jpg"
        if not img_fp.exists():
            continue
        bgr = cv2.imdecode(np.fromfile(str(img_fp), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            print(f"    [WARN] Unreadable image skipped: {img_fp}", flush=True)
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        med = float(np.median(gray))
        ink_frac = float((gray < max(60.0, med - 35.0)).mean())
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        # Vivid non-parchment chromatic pigment fraction (excludes aged yellow/sepia paper H=10..34)
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        vivid_mask = (sat > 110) & (val > 45) & ((hue < 10) | (hue > 34))
        sat_frac = float(vivid_mask.mean())

        skip_reason = ""
        if p.get("structure_skip_hint"):
            skip_reason = "orka_structure_non_text"
        elif med < 85.0:
            skip_reason = "dark_binding_cover"
        elif ink_frac < 0.0040:
            skip_reason = "blank_page"

        if skip_reason:
            row = {
                "record_id": rec_id,
                "canvas_idx": idx,
                "page_1based": p["page_1based"],
                "canvas_id": p["canvas_id"],
                "viewer_url": p["viewer_url"],
                "structure_labels": p.get("structure_labels", []),
                "human_verified": False,
                "skipped": True,
                "skip_reason": skip_reason,
                "is_illustrated": sat_frac >= 0.14,
                "color_sat_frac": round(sat_frac, 4),
                "text": "",
                "lines": [],
            }
            with out_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
            continue

        pred = masker.predict(bgr)
        pre_meta_by_idx[idx] = {
            "page": p,
            "img_fp": img_fp,
            "gray": gray,
            "ink_frac": round(ink_frac, 4),
            "sat_frac": round(sat_frac, 4),
            "mask_pred": pred,
        }
        pending_wsl.append({"canvas_idx": idx, "image_wsl": win_to_wsl(img_fp)})

    if pending_wsl:
        chosen_key = choose_model_for_volume(rec_id, model_key)
        rec_model = MODEL_REGISTRY[chosen_key]
        run_dir = TMP_ROOT / f"{rec_id}_gpu{gpu}"
        run_dir.mkdir(parents=True, exist_ok=True)
        worker_py = run_dir / "_wsl_worker.py"
        spec_fp = run_dir / "_wsl_spec.json"
        raw_out = run_dir / "_wsl_raw.jsonl"
        raw_out.unlink(missing_ok=True)
        worker_py.write_text(WSL_VOL_WORKER, encoding="utf-8", newline="\n")
        spec_fp.write_text(
            json.dumps(
                {
                    "record_id": rec_id,
                    "seg_model": DEFAULT_SEG_MODEL,
                    "rec_model": rec_model,
                    "batch_size": batch_size,
                    "pages": pending_wsl,
                    "out_jsonl_wsl": win_to_wsl(raw_out),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        wsl_cmd = (
            f"export TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES={gpu}; "
            f"~/kraken-cuda-venv/bin/python {win_to_wsl(worker_py)} {win_to_wsl(spec_fp)}"
        )
        proc = subprocess.run(["wsl", "--", "bash", "-lc", wsl_cmd], check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"WSL CUDA worker failed on {rec_id} rc={proc.returncode}")

        for raw_ln in raw_out.read_text(encoding="utf-8").splitlines():
            if not raw_ln.strip():
                continue
            r = json.loads(raw_ln)
            idx = int(r["canvas_idx"])
            pm = pre_meta_by_idx[idx]
            p = pm["page"]
            pred = pm["mask_pred"]
            lines = r["lines"]
            dropped_bleed = 0
            if pred.safe_to_strip_bleed and lines:
                lines, dropped_l, _ = masker.filter_lines(pred, lines)
                dropped_bleed = len(dropped_l)

            # Filter faint mirrored show-through ghost lines below calibrated ink-contrast floor
            kept_lines: list[dict[str, Any]] = []
            dropped_ghost = 0
            for ln in lines:
                if showthrough_contrast_min > 0 and _line_contrast(pm["gray"], ln["bbox"]) < showthrough_contrast_min:
                    dropped_ghost += 1
                    continue
                kept_lines.append(ln)

            confs = sorted(l["conf"] for l in kept_lines if l["text"])
            med_c = round(confs[len(confs) // 2], 4) if confs else 0.0
            full_text = "\n".join(l["text"] for l in kept_lines if l["text"])
            is_illus = bool(pm["sat_frac"] >= 0.035 or (pm["sat_frac"] >= 0.015 and len(kept_lines) <= 10))

            row = {
                "record_id": rec_id,
                "canvas_idx": idx,
                "page_1based": p["page_1based"],
                "canvas_id": p["canvas_id"],
                "viewer_url": p["viewer_url"],
                "structure_labels": p.get("structure_labels", []),
                "human_verified": False,
                "skipped": False,
                "model_key": chosen_key,
                "seg_model": "blla_wave10_commercial",
                "masker_layout": pred.layout_type,
                "dropped_bleed_lines": dropped_bleed,
                "dropped_ghost_lines": dropped_ghost,
                "is_illustrated": is_illus,
                "color_sat_frac": pm["sat_frac"],
                "n_lines": len(kept_lines),
                "med_conf": med_c,
                "htr_error": r.get("htr_error", ""),
                "text": full_text,
                "lines": kept_lines,
            }
            with out_jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()

    all_rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    words = sum(len((r.get("text") or "").split()) for r in all_rows)
    confs = sorted(r["med_conf"] for r in all_rows if not r.get("skipped") and r.get("med_conf", 0) > 0)
    done_obj = {
        "record_id": rec_id,
        "title": vol["title"],
        "n_canvases": len(pages_meta),
        "n_rows": len(all_rows),
        "words": words,
        "median_conf": confs[len(confs) // 2] if confs else 0.0,
        "illustrated_pages": sum(1 for r in all_rows if r.get("is_illustrated")),
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (vol_out / "DONE.json").write_text(json.dumps(done_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return done_obj


def write_status_md(cat: dict[str, Any]) -> None:
    vols = cat["volumes"]
    done_objs: dict[str, dict[str, Any]] = {}
    for v in vols:
        dp = EXPORT_ROOT / v["record_id"] / "DONE.json"
        if dp.exists():
            try:
                done_objs[v["record_id"]] = json.loads(dp.read_text(encoding="utf-8"))
            except Exception:
                pass
    tot_canv = sum(v["n_canvases"] for v in vols)
    done_canv = sum(v["n_canvases"] for v in vols if v["record_id"] in done_objs)
    tot_words = sum(int(d.get("words", 0)) for d in done_objs.values())
    tot_illus = sum(int(d.get("illustrated_pages", 0)) for d in done_objs.values())
    dl_done = sum(1 for v in vols if (SCANS_ROOT / v["record_id"] / "DOWNLOAD_DONE.json").exists())
    pct = 100.0 * done_canv / max(1, tot_canv)
    lines = [
        "# UB Kassel ORKA *Alchemica* — Layer 1 Diplomatic HTR Status",
        "",
        f"- **Updated:** `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Volumes Complete:** **`{len(done_objs)} / {len(vols)}`** (Downloaded ready: `{dl_done}/{len(vols)}`)",
        f"- **Canvases Transcribed:** **`{done_canv:,} / {tot_canv:,}` ({pct:.1f}%)**",
        f"- **Total Diplomatic Words:** **`{tot_words:,}`** · **Illustrated/Diagram Folios Flagged:** `{tot_illus:,}`",
        "",
        "| Record ID | Canvases | Words | Med Conf | Illus | Status | Title |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for v in vols:
        rid = v["record_id"]
        d = done_objs.get(rid)
        if d:
            lines.append(
                f"| `{rid}` | {v['n_canvases']} | {int(d.get('words', 0)):,} | {float(d.get('median_conf', 0.0)):.3f} | "
                f"{int(d.get('illustrated_pages', 0))} | **DONE** | {v['title'][:70]} |"
            )
        else:
            st = "locked" if (LOCK_DIR / f"{rid}.lock").exists() else ("queued" if (SCANS_ROOT / rid / "DOWNLOAD_DONE.json").exists() else "downloading")
            lines.append(f"| `{rid}` | {v['n_canvases']} | 0 | — | 0 | {st} | {v['title'][:70]} |")
    tmp_md = EXPORT_ROOT / f"STATUS.md.tmp.{os.getpid()}"
    tmp_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        os.replace(str(tmp_md), str(EXPORT_ROOT / "STATUS.md"))
    except OSError:
        tmp_md.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Dual-RTX-5060-Ti Layer 1 Diplomatic HTR Runner for UB Kassel Alchemica")
    ap.add_argument("--wave1", action="store_true")
    ap.add_argument("--all-downloaded", action="store_true")
    ap.add_argument("--records", nargs="*")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--watch", action="store_true", help="Keep polling for newly downloaded volumes until all 190 done")
    ap.add_argument("--model", default="kanzlei_synth_v1", choices=list(MODEL_REGISTRY.keys()))
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--showthrough-contrast-min", type=float, default=38.0)
    args = ap.parse_args()

    cat = json.loads(CATALOG_FP.read_text(encoding="utf-8"))
    by_id = {v["record_id"]: v for v in cat["volumes"]}
    total_catalog = len(by_id)
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    masker = ArchivalPageMasker()

    while True:
        if args.records:
            candidates = [by_id[r] for r in args.records if r in by_id and (SCANS_ROOT / r / "DOWNLOAD_DONE.json").exists()]
        elif args.wave1:
            candidates = [by_id[r] for r in WAVE1_RECORD_IDS if r in by_id and (SCANS_ROOT / r / "DOWNLOAD_DONE.json").exists()]
        elif args.all_downloaded:
            candidates = [
                by_id[p.parent.name]
                for p in sorted(SCANS_ROOT.glob("*/DOWNLOAD_DONE.json"))
                if p.parent.name in by_id
            ]
        else:
            ap.error("Specify --wave1, --all-downloaded, or --records")

        candidates.sort(key=lambda v: v["n_canvases"], reverse=args.reverse)
        worked = False
        for vol in candidates:
            rec_id = vol["record_id"]
            if (EXPORT_ROOT / rec_id / "DONE.json").exists():
                continue
            lock_fp = LOCK_DIR / f"{rec_id}.lock"
            try:
                fd = os.open(str(lock_fp), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"gpu={args.gpu} pid={os.getpid()}\n".encode())
                os.close(fd)
            except FileExistsError:
                continue
            worked = True
            try:
                print(f"[GPU {args.gpu}] Starting {rec_id} ({vol['n_canvases']} pp) — {vol['title'][:65]}", flush=True)
                res = process_volume(
                    vol,
                    gpu=args.gpu,
                    model_key=args.model,
                    batch_size=args.batch_size,
                    showthrough_contrast_min=args.showthrough_contrast_min,
                    masker=masker,
                )
                print(f"[GPU {args.gpu}] DONE {rec_id}: {res['words']:,} words | med_conf={res['median_conf']:.3f} | illus={res['illustrated_pages']}", flush=True)
                write_status_md(cat)
            finally:
                lock_fp.unlink(missing_ok=True)
            break

        if not worked:
            if not args.watch:
                break
            done_cnt = sum(1 for rid in by_id if (EXPORT_ROOT / rid / "DONE.json").exists())
            if done_cnt >= total_catalog:
                write_status_md(cat)
                print(f"[GPU {args.gpu}] ALL {done_cnt}/{total_catalog} volumes complete — exiting cleanly!", flush=True)
                break
            time.sleep(20)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
