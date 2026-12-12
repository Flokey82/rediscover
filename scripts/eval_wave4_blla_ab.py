"""Strict Zero-Leakage A/B Evaluation: Wave 4 BLLA Candidate vs Stock blla.mlmodel.

Evaluates end-to-end segmentation + recognition (holding the HTR recognizer fixed!)
across held-out eval packs:
  1. `gold20_arabic_regional` (Arabic documentary + Genizah + RASAM, N=20)
  2. `gold20_genizah_hebrew` (Cairo Genizah Hebrew + Judeo-Arabic, N=20)
  3. `s13_eval_german_bbaw_waterdamaged` (Water-damaged Early Modern German, N=6)

Uses an isolated WSL2 worker script (never touching running daemons) with hybrid
compute: Radeon 890M ROCm GPU (`cuda:0`) for 2D-Conv BLLA segmentation (3x faster)
and Zen 5 CPU for 1D BiLSTM recognition.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd() / "src"))

from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.eval_matrix import score_prediction_vs_gt

PACKS: list[dict[str, str]] = [
    {
        "pack_id": "gold20_arabic_regional",
        "manifest": "data/eval/packs/gold20_arabic_regional/manifest.json",
        "script": "arabic",
        "rec_model": "/home/frohrweck/kraken-models/arabic_documentary_ft.mlmodel",
        "text_direction": "horizontal-rl",
    },
    {
        "pack_id": "gold20_genizah_hebrew",
        "manifest": "data/eval/packs/gold20_genizah_hebrew/manifest.json",
        "script": "hebrew",
        "rec_model": "/home/frohrweck/kraken-models/hebrew_genizah_ft.mlmodel",
        "text_direction": "horizontal-rl",
    },
    {
        "pack_id": "s13_eval_german_bbaw_waterdamaged",
        "manifest": "data/eval/packs/s13_eval_german_bbaw_waterdamaged/manifest.json",
        "script": "latin",
        "rec_model": "/home/frohrweck/kraken-models/german_kanzlei_ft.mlmodel",
        "text_direction": "horizontal-lr",
    },
]

CAND_MODEL_WSL = "/home/frohrweck/kraken-models/blla_wave4_cand.mlmodel"
ROCM_PY = "/home/frohrweck/kraken-rocm-venv/bin/python"

WSL_WORKER_CODE = r'''
import json, sys, time
from pathlib import Path
from PIL import Image
import torch
import kraken
from kraken import blla, rpred
from kraken.lib import models as kmodels, vgsl

req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
seg_path = req["seg_model"]
if seg_path == "STOCK":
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
        lines = []
        confs = []
        if seg.lines:
            for rec in rpred.rpred(rec_model, im, seg):
                if rec.prediction and rec.prediction.strip():
                    lines.append(rec.prediction.strip())
                if rec.confidences:
                    confs.append(sum(rec.confidences) / max(1, len(rec.confidences)))
        out.append({
            "item_id": item["item_id"],
            "text": "\n".join(lines),
            "n_lines": len(seg.lines),
            "conf": round(sum(confs) / max(1, len(confs)), 4) if confs else 0.0,
            "sec": round(time.perf_counter() - t0, 3),
            "error": "",
        })
    except Exception as exc:
        out.append({
            "item_id": item["item_id"],
            "text": "",
            "n_lines": 0,
            "conf": 0.0,
            "sec": round(time.perf_counter() - t0, 3),
            "error": str(exc),
        })

Path(sys.argv[2]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
'''


def _run_batch(seg_model: str, rec_model: str, text_direction: str, items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    with tempfile.TemporaryDirectory(prefix="wave4_ab_") as td:
        tdp = Path(td)
        worker_py = tdp / "worker.py"
        req_json = tdp / "req.json"
        out_json = tdp / "out.json"
        worker_py.write_text(WSL_WORKER_CODE, encoding="utf-8")
        payload = {
            "seg_model": seg_model,
            "rec_model": rec_model,
            "text_direction": text_direction,
            "items": [
                {"item_id": it["item_id"], "wsl_img": windows_to_wsl_path(Path(it["image_path"]).resolve())}
                for it in items
            ],
        }
        req_json.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        cmd = (
            f"HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 MIOPEN_FIND_MODE=FAST "
            f"OMP_NUM_THREADS=10 {ROCM_PY} "
            f"'{windows_to_wsl_path(worker_py)}' '{windows_to_wsl_path(req_json)}' '{windows_to_wsl_path(out_json)}'"
        )
        res = subprocess.run(["wsl.exe", "--", "bash", "-lc", cmd], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"WSL worker failed (rc={res.returncode}):\n{res.stderr[-1000:]}\n{res.stdout[-500:]}")
        rows = json.loads(out_json.read_text(encoding="utf-8"))
        return {r["item_id"]: r for r in rows}


def _agg(scored_rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    n = max(1, len(scored_rows))
    return {
        "mean_tri_f1": round(sum(r[key]["tri_f1"] for r in scored_rows) / n, 4),
        "mean_skel_cer": round(sum(r[key]["skel_cer"] for r in scored_rows) / n, 4),
        "mean_word_prec": round(sum(r[key]["word_prec"] for r in scored_rows) / n, 4),
        "mean_word_rec": round(sum(r[key]["word_rec"] for r in scored_rows) / n, 4),
        "total_gt_hits": sum(r[key]["gt_hits"] for r in scored_rows),
        "mean_lines": round(sum(r[key]["lines"] for r in scored_rows) / n, 1),
        "mean_sec": round(sum(r[key]["sec"] for r in scored_rows) / n, 2),
    }


def main() -> int:
    report: dict[str, Any] = {}
    md_lines = [
        "# Wave 4 BLLA Segmenter — Zero-Leakage A/B Evaluation",
        "",
        "- **Candidate:** `blla_wave4_cand.mlmodel` (fresh from stock `blla.mlmodel`, `--resize fail` exact 4-channel head, 285 human-annotated multi-script pages + 120 empirically calibrated Wave 4 multi-zone layout synthetic pages, trained on Radeon 890M ROCm GPU)",
        "- **Baseline:** Stock `blla.mlmodel`",
        "",
        "| Eval Pack | N | Stock `tri_f1` | Wave 4 `tri_f1` | Delta `tri_f1` | Stock `skel_cer` | Wave 4 `skel_cer` | Stock GT Hits | Wave 4 GT Hits | Mean Lines (Stock -> W4) | W / L / T |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]

    for spec in PACKS:
        mf_path = Path(spec["manifest"])
        if not mf_path.exists():
            print(f"[SKIP] Missing manifest {mf_path}")
            continue
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        items = [it for it in (mf.get("items") or []) if Path(it.get("image_path") or "").exists() and (it.get("gt_text") or "").strip()]
        if not items:
            print(f"[SKIP] No runnable items in {spec['pack_id']}")
            continue

        print(f"\n=== [{spec['pack_id']}] N={len(items)} ({spec['script']}) ===", flush=True)
        t0 = time.perf_counter()
        stock_out = _run_batch("STOCK", spec["rec_model"], spec["text_direction"], items)
        cand_out = _run_batch(CAND_MODEL_WSL, spec["rec_model"], spec["text_direction"], items)
        elapsed = round(time.perf_counter() - t0, 1)

        wins = losses = ties = 0
        rows: list[dict[str, Any]] = []
        for it in items:
            iid = it["item_id"]
            s_raw = stock_out[iid]
            c_raw = cand_out[iid]
            s_sc = score_prediction_vs_gt(s_raw["text"], it["gt_text"], spec["script"])
            c_sc = score_prediction_vs_gt(c_raw["text"], it["gt_text"], spec["script"])
            diff = c_sc["tri_f1"] - s_sc["tri_f1"]
            if diff > 0.005:
                wins += 1
            elif diff < -0.005:
                losses += 1
            else:
                ties += 1
            rows.append(
                {
                    "item_id": iid,
                    "shelfmark": it.get("shelfmark", ""),
                    "stock_blla": {
                        "tri_f1": s_sc["tri_f1"],
                        "skel_cer": s_sc["skel_cer"],
                        "word_prec": s_sc["word_prec"],
                        "word_rec": s_sc["word_rec"],
                        "gt_hits": s_sc["gt_word_hits"],
                        "lines": s_raw["n_lines"],
                        "conf": s_raw["conf"],
                        "sec": s_raw["sec"],
                    },
                    "blla_wave4_cand": {
                        "tri_f1": c_sc["tri_f1"],
                        "skel_cer": c_sc["skel_cer"],
                        "word_prec": c_sc["word_prec"],
                        "word_rec": c_sc["word_rec"],
                        "gt_hits": c_sc["gt_word_hits"],
                        "lines": c_raw["n_lines"],
                        "conf": c_raw["conf"],
                        "sec": c_raw["sec"],
                    },
                }
            )

        s_agg = _agg(rows, "stock_blla")
        c_agg = _agg(rows, "blla_wave4_cand")
        delta_f1 = round(c_agg["mean_tri_f1"] - s_agg["mean_tri_f1"], 4)
        report[spec["pack_id"]] = {
            "n": len(items),
            "sec": elapsed,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "stock_blla": s_agg,
            "blla_wave4_cand": c_agg,
            "delta_tri_f1": delta_f1,
            "rows": rows,
        }
        print(
            f"  stock tri_f1={s_agg['mean_tri_f1']:.4f} (hits={s_agg['total_gt_hits']}, lines={s_agg['mean_lines']}) "
            f"vs wave4 tri_f1={c_agg['mean_tri_f1']:.4f} (hits={c_agg['total_gt_hits']}, lines={c_agg['mean_lines']}) "
            f"| delta={delta_f1:+.4f} | W/L/T={wins}/{losses}/{ties} ({elapsed}s)",
            flush=True,
        )
        md_lines.append(
            f"| `{spec['pack_id']}` | {len(items)} | {s_agg['mean_tri_f1']:.4f} | {c_agg['mean_tri_f1']:.4f} | "
            f"{delta_f1:+.4f} | {s_agg['mean_skel_cer']:.4f} | {c_agg['mean_skel_cer']:.4f} | "
            f"{s_agg['total_gt_hits']} | {c_agg['total_gt_hits']} | "
            f"{s_agg['mean_lines']} -> {c_agg['mean_lines']} | {wins}W / {losses}L / {ties}T |"
        )

    out_json = Path("data/eval/wave4_blla_ab.json")
    out_md = Path("data/eval/wave4_blla_ab.md")
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_md} & {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
