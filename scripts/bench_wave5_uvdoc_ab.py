"""Wave 5 Step 3: Strict Zero-Leakage A/B Benchmark of MIT UVDoc Sheet Flattening.

Compares optional Stage-0 UVDoc grid unwarping (ETH Zurich MIT UVDoc -> ONNX grid + full-res cv2.remap)
against baseline on:
  1. `gold20_genizah_hebrew` (N=20, `hebrew_genizah_ft.mlmodel`)
  2. `gold20_arabic_regional` (N=20, `arabic_documentary_ft.mlmodel`)

Tests three arms on every folio with identical Kraken segmentation + recognition:
  - `baseline_raw`: original scan
  - `uvdoc_full`: UVDoc grid unwarping applied directly to original scan
  - `stage0_crop`: Stage-0 `isolate_parchment_clean + erase_non_parchment_mat`
  - `stage0_crop_uvdoc`: Stage-0 parchment crop -> UVDoc grid unwarping

Integrates UVDoc into `escalation.py` ONLY if zero-leakage A/B wins cleanly!
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path.cwd() / "src"))

from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.eval_matrix import score_prediction_vs_gt
from rediscover.ocr.layout import erase_non_parchment_mat, isolate_parchment_clean

UVDOC_MODEL_PATH = Path("data/models/uvdoc/UVDoc_grid.onnx")
ROCM_PY = "~/kraken-rocm-venv/bin/python"

PACKS: list[dict[str, str]] = [
    {
        "pack_id": "gold20_genizah_hebrew",
        "manifest": "data/eval/packs/gold20_genizah_hebrew/manifest.json",
        "script": "hebrew",
        "rec_model": "~/kraken-models/hebrew_genizah_ft.mlmodel",
        "text_direction": "horizontal-rl",
    },
    {
        "pack_id": "gold20_arabic_regional",
        "manifest": "data/eval/packs/gold20_arabic_regional/manifest.json",
        "script": "arabic",
        "rec_model": "~/kraken-models/arabic_documentary_ft.mlmodel",
        "text_direction": "horizontal-rl",
    },
]

WSL_WORKER_CODE = r'''
import json, sys, time
from pathlib import Path
from PIL import Image
import torch
import kraken
from kraken import blla, rpred
from kraken.lib import models as kmodels, vgsl

req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
seg_path = str(Path(kraken.__file__).parent / "blla.mlmodel")
rec_path = req["rec_model"]
tdir = req["text_direction"]
seg_dev = "cuda:0" if torch.cuda.is_available() else "cpu"

seg_model = vgsl.TorchVGSLModel.load_model(seg_path)
rec_model = kmodels.load_any(rec_path, device="cpu")

out = []
for item in req["items"]:
    t0 = time.perf_counter()
    try:
        im = Image.open(item["wsl_img"]).convert("RGB")
        seg = blla.segment(im, model=seg_model, text_direction=tdir, device=seg_dev)
        lines, confs = [], []
        if seg.lines:
            for rec in rpred.rpred(rec_model, im, seg):
                if rec.prediction and rec.prediction.strip():
                    lines.append(rec.prediction.strip())
                if rec.confidences:
                    confs.append(sum(rec.confidences) / max(1, len(rec.confidences)))
        out.append({
            "key": item["key"],
            "text": "\n".join(lines),
            "n_lines": len(seg.lines),
            "conf": round(sum(confs) / max(1, len(confs)), 4) if confs else 0.0,
            "sec": round(time.perf_counter() - t0, 3),
            "error": "",
        })
    except Exception as exc:
        out.append({
            "key": item["key"],
            "text": "",
            "n_lines": 0,
            "conf": 0.0,
            "sec": round(time.perf_counter() - t0, 3),
            "error": str(exc),
        })

Path(sys.argv[2]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
'''


def unwarp_bgr_uvdoc(bgr: np.ndarray, session: ort.InferenceSession) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    h_orig, w_orig = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (496, 720), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    inp = np.expand_dims(np.transpose(resized, (2, 0, 1)), axis=0)
    in_name = session.get_inputs()[0].name
    grid = session.run(None, {in_name: inp})[0]
    grid_2d = np.transpose(grid[0], (1, 2, 0))  # (45, 31, 2)
    grid_up = cv2.resize(grid_2d, (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
    map_x = ((grid_up[..., 0] + 1.0) * 0.5) * float(w_orig - 1)
    map_y = ((grid_up[..., 1] + 1.0) * 0.5) * float(h_orig - 1)
    unwarped = cv2.remap(
        bgr,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return unwarped, round(time.perf_counter() - t0, 3)


def _run_wsl_ocr(rec_model: str, text_direction: str, entries: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="wave5_uvdoc_wsl_") as td:
        tdp = Path(td)
        worker_py = tdp / "worker.py"
        req_json = tdp / "req.json"
        out_json = tdp / "out.json"
        worker_py.write_text(WSL_WORKER_CODE, encoding="utf-8")
        req_json.write_text(
            json.dumps({"rec_model": rec_model, "text_direction": text_direction, "items": entries}, ensure_ascii=False),
            encoding="utf-8",
        )
        cmd = (
            f"HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 MIOPEN_FIND_MODE=FAST "
            f"OMP_NUM_THREADS=6 {ROCM_PY} "
            f"'{windows_to_wsl_path(worker_py)}' '{windows_to_wsl_path(req_json)}' '{windows_to_wsl_path(out_json)}'"
        )
        res = subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"WSL UVDoc eval failed (rc={res.returncode}):\n{res.stderr[-1000:]}\n{res.stdout[-500:]}")
        rows = json.loads(out_json.read_text(encoding="utf-8"))
        return {r["key"]: r for r in rows}


def _agg(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    n = max(1, len(rows))
    return {
        "mean_tri_f1": round(sum(r[arm]["tri_f1"] for r in rows) / n, 4),
        "mean_skel_cer": round(sum(r[arm]["skel_cer"] for r in rows) / n, 4),
        "mean_cer": round(sum(r[arm]["cer"] for r in rows) / n, 4),
        "mean_word_prec": round(sum(r[arm]["word_prec"] for r in rows) / n, 4),
        "mean_word_rec": round(sum(r[arm]["word_rec"] for r in rows) / n, 4),
        "total_gt_hits": sum(r[arm]["gt_hits"] for r in rows),
        "mean_sec": round(sum(r[arm]["sec"] for r in rows) / n, 2),
        "mean_uvdoc_sec": round(sum(r[arm].get("uvdoc_sec", 0.0) for r in rows) / n, 3),
    }


def main() -> int:
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 5
    session = ort.InferenceSession(str(UVDOC_MODEL_PATH), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    report: dict[str, Any] = {}
    md: list[str] = [
        "# Wave 5 MIT UVDoc Sheet Flattening — Zero-Leakage A/B Benchmark",
        "",
        "- **Model:** `UVDoc_grid.onnx` (ETH Zurich MIT UVDoc -> Apache-2.0 ONNX coordinate-grid unwarping + full-res `cv2.remap`)",
        "- **Arms:** `baseline_raw`, `uvdoc_full`, `stage0_crop`, `stage0_crop_uvdoc`",
        "",
        "| Pack (N) | Arm | Mean `tri_f1` | Mean `skel_CER` | Mean `CER` | GT Hits | W/L/T vs Base | UVDoc s/p | OCR s/p |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|",
    ]

    arms = ("baseline_raw", "uvdoc_full", "stage0_crop", "stage0_crop_uvdoc")

    for pcfg in PACKS:
        pack_id = pcfg["pack_id"]
        mf = Path(pcfg["manifest"])
        data = json.loads(mf.read_text(encoding="utf-8"))
        items = data.get("items") or []
        print(f"\n=== Benchmarking UVDoc on {pack_id} (N={len(items)}) ===", flush=True)

        with tempfile.TemporaryDirectory(prefix=f"uvdoc_imgs_{pack_id}_") as td:
            tdp = Path(td)
            entries: list[dict[str, str]] = []
            uv_times: dict[str, float] = {}

            for it in items:
                iid = str(it["item_id"])
                img_p = Path(it["image_path"])
                if not img_p.exists():
                    img_p = mf.parent / img_p
                bgr = cv2.imread(str(img_p))
                if bgr is None:
                    continue

                # 1. baseline_raw
                entries.append({"key": f"{iid}::baseline_raw", "wsl_img": windows_to_wsl_path(img_p.resolve())})
                uv_times[f"{iid}::baseline_raw"] = 0.0

                # 2. uvdoc_full
                uw_full, t_uf = unwarp_bgr_uvdoc(bgr, session)
                p_uf = tdp / f"{iid}_uvdoc_full.png"
                cv2.imwrite(str(p_uf), uw_full)
                entries.append({"key": f"{iid}::uvdoc_full", "wsl_img": windows_to_wsl_path(p_uf.resolve())})
                uv_times[f"{iid}::uvdoc_full"] = t_uf

                # 3. stage0_crop
                pr, m, _ = isolate_parchment_clean(bgr)
                pc = erase_non_parchment_mat(pr, m)
                p_s0 = tdp / f"{iid}_stage0_crop.png"
                cv2.imwrite(str(p_s0), pc)
                entries.append({"key": f"{iid}::stage0_crop", "wsl_img": windows_to_wsl_path(p_s0.resolve())})
                uv_times[f"{iid}::stage0_crop"] = 0.0

                # 4. stage0_crop_uvdoc
                uw_s0, t_us0 = unwarp_bgr_uvdoc(pc, session)
                p_us0 = tdp / f"{iid}_stage0_crop_uvdoc.png"
                cv2.imwrite(str(p_us0), uw_s0)
                entries.append({"key": f"{iid}::stage0_crop_uvdoc", "wsl_img": windows_to_wsl_path(p_us0.resolve())})
                uv_times[f"{iid}::stage0_crop_uvdoc"] = t_us0

            cache_p = Path(f"data/eval/_wave5_uvdoc_raw_{pack_id}.json")
            if cache_p.exists():
                preds = json.loads(cache_p.read_text(encoding="utf-8"))
                print(f"  Loaded cached WSL OCR predictions from {cache_p}", flush=True)
            else:
                print(f"  Running WSL Kraken OCR on {len(entries)} images...", flush=True)
                preds = _run_wsl_ocr(pcfg["rec_model"], pcfg["text_direction"], entries)
                cache_p.write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")

        scored_rows: list[dict[str, Any]] = []
        for it in items:
            iid = str(it["item_id"])
            gt_text = str(it.get("gt_text") or "")
            if not gt_text and it.get("gt_path"):
                gp = Path(it["gt_path"])
                if not gp.exists():
                    gp = mf.parent / gp
                if gp.exists():
                    gt_text = gp.read_text(encoding="utf-8", errors="ignore")
            row: dict[str, Any] = {"item_id": iid}
            for arm in arms:
                k = f"{iid}::{arm}"
                pr_d = preds.get(k, {"text": "", "n_lines": 0, "sec": 0.0, "conf": 0.0})
                sc = score_prediction_vs_gt(pr_d.get("text", ""), gt_text, pcfg["script"])
                row[arm] = {
                    "tri_f1": round(float(sc["tri_f1"]), 4),
                    "skel_cer": round(float(sc["skel_cer"]), 4),
                    "cer": round(float(sc["cer"]), 4),
                    "word_prec": round(float(sc["word_prec"]), 4),
                    "word_rec": round(float(sc["word_rec"]), 4),
                    "gt_hits": int(sc["gt_word_hits"]),
                    "lines": int(pr_d.get("n_lines", 0)),
                    "sec": float(pr_d.get("sec", 0.0)),
                    "uvdoc_sec": float(uv_times.get(k, 0.0)),
                }
            scored_rows.append(row)

        aggs = {arm: _agg(scored_rows, arm) for arm in arms}
        wlt: dict[str, str] = {}
        for arm in arms:
            ref = "stage0_crop" if arm == "stage0_crop_uvdoc" else "baseline_raw"
            if arm == ref:
                wlt[arm] = "—"
            else:
                w = sum(1 for r in scored_rows if r[arm]["tri_f1"] > r[ref]["tri_f1"] + 0.005)
                l = sum(1 for r in scored_rows if r[arm]["tri_f1"] < r[ref]["tri_f1"] - 0.005)
                t = len(scored_rows) - w - l
                wlt[arm] = f"{w}W/{l}L/{t}T (vs {ref})"

        report[pack_id] = {"n": len(scored_rows), "agg": aggs, "wlt": wlt, "per_item": scored_rows}
        for arm in arms:
            a = aggs[arm]
            md.append(
                f"| `{pack_id}` ({len(scored_rows)}) | `{arm}` | {a['mean_tri_f1']:.4f} | {a['mean_skel_cer']:.4f} | "
                f"{a['mean_cer']:.4f} | {a['total_gt_hits']} | {wlt[arm]} | {a['mean_uvdoc_sec']:.2f}s | {a['mean_sec']:.2f}s |"
            )
            print(
                f"  [{arm:18s}] tri_f1={a['mean_tri_f1']:.4f} skel_cer={a['mean_skel_cer']:.4f} "
                f"gt_hits={a['total_gt_hits']} {wlt[arm]} uvdoc={a['mean_uvdoc_sec']:.2f}s ocr={a['mean_sec']:.2f}s",
                flush=True,
            )

    out_json = Path("data/eval/wave5_uvdoc_ab.json")
    out_md = Path("data/eval/wave5_uvdoc_ab.md")
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {out_json} and {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
