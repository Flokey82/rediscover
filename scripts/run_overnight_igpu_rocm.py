"""GPU B Overnight Orchestrator — AMD Radeon 890M iGPU (`~/kraken-rocm-venv`, ROCm `16-mixed` / `bf16-mixed`).

Runs 100% IN PARALLEL alongside `scripts/run_overnight_rtx5060ti_cuda.py` (NVIDIA RTX 5060 Ti 16GB):
  - Uses AMD Radeon 890M integrated GPU (`~/kraken-rocm-venv`, LPDDR5X) — ZERO VRAM contention with RTX 5060 Ti!
  - Separate `/dev/shm/rocm_*` staging prefix + bounded `--threads 3 --workers 2` (leaves >=14 CPU threads free!)
  - Error-isolated per job with live incremental scorecards written to `data/eval/overnight_dual_gpu_20261226/igpu_rocm_scorecard.*`!

Queue (3 High-ROI Commercial-Safe Models):
  - iGPU-1: `blla_wave9_commercial` + GroupNorm Model Soup (`0.50*W7 + 0.50*W9`) (`CC-BY-4.0`, adds 16 RTL Arabic/Hebrew archival-quirk/bleed-through/CA-bleed pages!)
  - iGPU-2: `ethiopic_geez_ppocrv6_ft_v2_cand` (`CC-BY-4.0`, fresh from `pp-ocrv6-ethiopic.safetensors` on 25,000 HHD CC-BY-4.0 Ethiopic lines!)
  - iGPU-3: `greek_byz_ren_ppocrv6_ft_synth_v1_cand` (`CC-BY-4.0`, `synthetic_augmented: True`, 75% clean Byzantine+Patrologia + 25% CA-bleed/stain/droplet/wet-smear Greek!)
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_wave4_blla_ab import PACKS
from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.eval_matrix import score_prediction_vs_gt
from run_wave7_blla_commercial import CATENA_PAGES, EVAL_WSL_WORKER
from wave6_ppocrv6_engine import (
    ROCM_INF_ENV,
    ROCM_PY,
    eval_pack_ppocrv6_rocm,
    run_wsl,
    train_ppocrv6,
    win_to_wsl,
)

OV_DIR = ROOT / "data/ft_overnight_20261226"
OUT_DIR = ROOT / "data/eval/overnight_dual_gpu_20261226"
LOG_DIR = OUT_DIR / "igpu_rocm_logs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

SCORE_JSON = OUT_DIR / "igpu_rocm_scorecard.json"
SCORE_MD = OUT_DIR / "igpu_rocm_scorecard.md"

BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"
BASE_ETHIOPIC = "~/kraken-models/pp-ocrv6-ethiopic.safetensors"
SEG_MODEL = "~/kraken-models/blla_wave7_commercial.mlmodel"


def _run_rocm_py(code: str, *args: str, timeout: int = 1800) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8", newline="\n") as f:
        f.write(code)
        py_win = Path(f.name)
    try:
        py_wsl = windows_to_wsl_path(py_win)
        arg_str = " ".join(f"'{a}'" for a in args)
        cmd = f"{ROCM_INF_ENV}; {ROCM_PY} '{py_wsl}' {arg_str}"
        r = subprocess.run(["wsl", "--", "bash", "-lc", cmd], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"ROCm py failed (rc={r.returncode}):\n{r.stderr[-1200:]}")
        return r.stdout
    finally:
        py_win.unlink(missing_ok=True)


def _eval_arrow_rocm(model_wsl: str, arrow_path: Path, max_lines: int = 500) -> dict[str, Any]:
    py = f"""
import io, json, os, time, unicodedata
import pyarrow as pa, pyarrow.ipc as ipc
from PIL import Image
import torch
from kraken.configs import RecognitionInferenceConfig
from kraken.containers import BaselineLine, Segmentation
from kraken.models import load_models

def lev(a, b):
    if a == b: return 0
    if not a: return len(b)
    if not b: return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = cur
    return prev[-1]

net = load_models(os.path.expanduser({model_wsl!r}), tasks=["recognition"])[0]
net.prepare_for_inference(RecognitionInferenceConfig(
    accelerator="gpu" if torch.cuda.is_available() else "cpu",
    device=1 if torch.cuda.is_available() else "auto",
    precision="32-true",
    num_threads=3,
    num_line_workers=0,
    batch_size=16,
    bidi_reordering="L",
))
with pa.memory_map({win_to_wsl(arrow_path)!r}, "r") as src:
    tbl = ipc.open_file(src).read_all()
col = tbl["lines"]
n = min({int(max_lines)}, len(tbl))
tot_ed, tot_ch, exact, used = 0, 0, 0, 0
t0 = time.perf_counter()
for i in range(n):
    row = col[i].as_py()
    if not isinstance(row, dict) or not row.get("im"):
        continue
    gt = unicodedata.normalize("NFC", " ".join(str(row.get("text") or "").split()))
    if not gt:
        continue
    im = Image.open(io.BytesIO(row["im"])).convert("RGB")
    w, h = im.size
    yb = max(1, min(h - 1, int(round(h * 0.78))))
    seg = Segmentation(type="baselines", imagename=f"l_{{i}}.png", text_direction="horizontal-lr", script_detection=False,
                       lines=[BaselineLine(id="l0", baseline=[[0, yb], [w - 1, yb]], boundary=[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])])
    recs = list(net.predict(im, seg))
    pred = unicodedata.normalize("NFC", " ".join((recs[0].prediction if recs else "").split()))
    tot_ed += lev(pred, gt)
    tot_ch += len(gt)
    if pred == gt: exact += 1
    used += 1
dt = time.perf_counter() - t0
print("ARROW_EVAL_JSON=" + json.dumps({{"model": {model_wsl!r}, "n_lines": used, "cer_pct": round(100.0 * tot_ed / max(1, tot_ch), 2), "exact_pct": round(100.0 * exact / max(1, used), 1), "sec": round(dt, 2)}}))
"""
    rc, out = run_wsl(f"{ROCM_INF_ENV} && {ROCM_PY} - <<'PY'\n{py}\nPY", timeout=1200)
    if rc != 0:
        raise RuntimeError(f"ROCm arrow eval failed (rc={rc}):\n{out[-1200:]}")
    for ln in reversed(out.splitlines()):
        if ln.startswith("ARROW_EVAL_JSON="):
            return json.loads(ln.split("=", 1)[1])
    raise RuntimeError("ARROW_EVAL_JSON missing")


def _save_report(state: dict[str, Any]) -> None:
    SCORE_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# AMD Radeon 890M iGPU (ROCm) — Overnight Dual-GPU Scorecard (`2026-12-26`)",
        "",
        "| Job | Model | License | Elapsed | Key Zero-Leakage A/B Results |",
        "|---|---|---|---:|---|",
    ]
    for jid, info in state.get("jobs", {}).items():
        status = info.get("status", "pending")
        el = f"{info.get('elapsed_min', 0):.1f}m" if info.get("elapsed_min") else "-"
        ev_str = info.get("summary_line") or status
        lines.append(f"| `{jid}` | `{info.get('model_name', '')}` | `{info.get('license', '')}` | {el} | {ev_str} |")
    SCORE_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    state: dict[str, Any] = {"gpu": "AMD Radeon 890M iGPU (ROCm 7.13)", "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": {}}

    def _run_job(jid: str, model_name: str, lic: str, fn) -> None:
        print(f"\n==================== [{jid}] {model_name} ({lic}) ====================", flush=True)
        state["jobs"][jid] = {"model_name": model_name, "license": lic, "status": "running"}
        _save_report(state)
        t0 = time.perf_counter()
        try:
            res = fn()
            res["elapsed_min"] = round((time.perf_counter() - t0) / 60.0, 2)
            state["jobs"][jid].update(res)
            state["jobs"][jid]["status"] = "done"
        except Exception as exc:
            state["jobs"][jid]["status"] = "failed"
            state["jobs"][jid]["error"] = str(exc)
            state["jobs"][jid]["traceback"] = traceback.format_exc()[-2000:]
            print(f"[ERROR] {jid} failed: {exc}", flush=True)
        _save_report(state)

    # ------------------------------------------------------------------
    # iGPU-1: `blla_wave9_commercial` + GroupNorm Soup (`0.50*W7 + 0.50*W9`)
    # ------------------------------------------------------------------
    def job_igpu1() -> dict[str, Any]:
        sh_wsl = win_to_wsl(ROOT / "data/ft_blla_wave9_commercial/run_segtrain_wsl.sh")
        rc, out = run_wsl(f"bash {sh_wsl!r}", timeout=7200)
        (LOG_DIR / "igpu1_blla_wave9.log").write_text(out, encoding="utf-8")
        if rc != 0:
            raise RuntimeError(f"Wave 9 BLLA segtrain failed (rc={rc}):\n{out[-1500:]}")

        # Build drift-free GroupNorm Model Soup (0.50 * Wave7 + 0.50 * Wave9)
        w7 = "/home/frohrweck/kraken-models/blla_wave7_commercial.mlmodel"
        w9 = "/home/frohrweck/kraken-models/blla_wave9_commercial_cand.mlmodel"
        w9s = "/home/frohrweck/kraken-models/blla_wave9_soup_cand.mlmodel"
        soup_code = f"""
from kraken.lib import vgsl
m7 = vgsl.TorchVGSLModel.load_model({w7!r})
m9 = vgsl.TorchVGSLModel.load_model({w9!r})
sd7, sd9 = m7.nn.state_dict(), m9.nn.state_dict()
merged = {{k: (0.50 * sd7[k] + 0.50 * sd9[k]) if sd7[k].is_floating_point() else sd7[k] for k in sd7}}
m9.nn.load_state_dict(merged)
m9.model_type = ["segmentation"]
m9.save_model({w9s!r})
print("SAVED_W9_SOUP")
"""
        _run_rocm_py(soup_code, timeout=180)

        ev: dict[str, Any] = {}
        for pack_cfg in PACKS:
            pname = pack_cfg["pack_id"]
            pdir = ROOT / "data/eval/packs" / pname
            manifest = json.loads((pdir / "manifest.json").read_text(encoding="utf-8"))
            items = manifest if isinstance(manifest, list) else manifest.get("items", manifest.get("pages", []))
            req_items, gt_by_id = [], {}
            for it in items:
                rel = it.get("image_path") or it.get("image") or ""
                ip = (pdir / rel) if (pdir / rel).exists() else (ROOT / rel)
                iid = str(it.get("item_id") or it.get("id") or ip.stem)
                gt = str(it.get("gt_text") or it.get("ground_truth") or "")
                if ip.exists() and gt.strip():
                    req_items.append({"item_id": iid, "wsl_img": windows_to_wsl_path(ip)})
                    gt_by_id[iid] = gt
            ev[pname] = {}
            for mn, mp in (("w9_raw", w9), ("w9_soup", w9s)):
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fi, \
                     tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fo:
                    rp, op = Path(fi.name), Path(fo.name)
                try:
                    rp.write_text(json.dumps({"seg_model": mp, "rec_model": pack_cfg["rec_model"], "text_direction": pack_cfg["text_direction"], "items": req_items}), encoding="utf-8")
                    _run_rocm_py(EVAL_WSL_WORKER, windows_to_wsl_path(rp), windows_to_wsl_path(op), timeout=900)
                    preds = json.loads(op.read_text(encoding="utf-8"))
                finally:
                    rp.unlink(missing_ok=True)
                    op.unlink(missing_ok=True)
                tfs, cers, hits = [], [], 0
                for pr in preds:
                    sc = score_prediction_vs_gt(pr["text"], gt_by_id[pr["item_id"]], script=pack_cfg["script"])
                    tfs.append(sc["tri_f1"]); cers.append(sc["cer"]); hits += int(sc.get("gt_word_hits", 0))
                n = max(1, len(tfs))
                ev[pname][mn] = {"tri_f1": round(sum(tfs) / n, 4), "cer": round(sum(cers) / n, 4), "hits": hits}
        s = " · ".join(f"{k}: raw={v['w9_raw']['tri_f1']:.4f} soup={v['w9_soup']['tri_f1']:.4f} ({v['w9_soup']['hits']}h)" for k, v in ev.items())
        return {"eval": ev, "summary_line": s}

    # ------------------------------------------------------------------
    # iGPU-2: `ethiopic_geez_ppocrv6_ft v2` (`CC-BY-4.0`, 25k HHD lines fresh from pp-ocrv6-ethiopic!)
    # ------------------------------------------------------------------
    def job_igpu2() -> dict[str, Any]:
        cand = "~/kraken-models/ethiopic_geez_ppocrv6_ft_v2_cand.safetensors"
        tr = train_ppocrv6(
            tag="igpu2_ethiopic_geez_v2",
            base_model_wsl=BASE_ETHIOPIC,
            train_arrows=[OV_DIR / "ethiopic_hhd_25k_train.arrow"],
            eval_arrow=OV_DIR / "ethiopic_hhd_25k_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="L",
            device="rocm_fp16",
            max_width=1024,
            batch_size=16,
            acc_grad=1,
            epochs=2,
            lr=1.5e-4,
            warmup=80,
            prune_codec=False,  # pp-ocrv6-ethiopic is ALREADY Ethiopic-native!
            log_dir=LOG_DIR,
        )
        ev_new = _eval_arrow_rocm(cand, OV_DIR / "ethiopic_hhd_25k_val.arrow", max_lines=500)
        ev_v1 = _eval_arrow_rocm("~/kraken-models/ethiopic_geez_ppocrv6_ft.safetensors", OV_DIR / "ethiopic_hhd_25k_val.arrow", max_lines=500)
        s = f"HHD val CER: v2={ev_new['cer_pct']}% vs v1={ev_v1['cer_pct']}%"
        return {"train": tr, "eval": {"v2": ev_new, "v1": ev_v1}, "summary_line": s}

    # ------------------------------------------------------------------
    # iGPU-3: `greek_byz_ren_ppocrv6_ft_synth_v1` (`CC-BY-4.0`, synthetic_augmented=True)
    # ------------------------------------------------------------------
    def job_igpu3() -> dict[str, Any]:
        cand = "~/kraken-models/greek_byz_ren_ppocrv6_ft_synth_v1_cand.safetensors"
        tr = train_ppocrv6(
            tag="igpu3_greek_byz_synth_v1",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                ROOT / "data/ft_greek_byz_ren_commercial_v2/dataset.arrow",
                ROOT / "data/ft_greek_byz_ren_ppocrv6/pg_rare_caps_train.arrow",
                OV_DIR / "greek_byz_synth_2500.arrow",
            ],
            eval_arrow=ROOT / "data/ft_greek_byz_ren_ppocrv6/pg_rare_caps_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="L",
            device="rocm_fp16",
            max_width=1024,
            batch_size=16,
            acc_grad=1,
            epochs=3,
            lr=2.0e-4,
            warmup=60,
            prune_codec=True,
            extra_chars="ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩαβγδεζηθικλμνξοπρσςτυφχψω",
            log_dir=LOG_DIR,
        )
        ev = {}
        for pk in ("gold12_greek_byz_ren", "s13_eval_greek_palatine_10c"):
            ev[pk] = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name=pk, script="greek", rtl=False, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="rocm")
        s = " · ".join(f"{k}: {v['tri_f1']:.4f} ({v['cer']*100:.2f}%, {v['gt_word_hits']} hits)" for k, v in ev.items())
        return {"train": tr, "eval": ev, "summary_line": s}

    # Run ALREADY-STAGED iGPU-2 (Ethiopic 25k) FIRST so Radeon 890M launches in parallel with RTX 5060 Ti immediately!
    _run_job("iGPU-2", "ethiopic_geez_ppocrv6_ft_v2_cand", "CC-BY-4.0", job_igpu2)
    _run_job("iGPU-1", "blla_wave9_commercial_cand + soup", "CC-BY-4.0 (synth)", job_igpu1)
    _run_job("iGPU-3", "greek_byz_ren_ppocrv6_ft_synth_v1_cand", "CC-BY-4.0 (synth)", job_igpu3)

    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_report(state)
    print("\n=== AMD RADEON 890M iGPU OVERNIGHT QUEUE COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
