"""GPU A Overnight Orchestrator — NVIDIA RTX 5060 Ti 16GB (`~/kraken-cuda-venv`, CUDA cu128 `bf16-mixed`, `B=32`).

Designed to run 100% IN PARALLEL alongside `scripts/run_overnight_igpu_rocm.py` (AMD Radeon 890M iGPU):
  - Dedicated 16 GB GDDR7 VRAM (zero conflict with Radeon 890M LPDDR5X)
  - Separate `/dev/shm/cuda_*` staging prefix + bounded `--threads 4 --workers 2`
  - Error-isolated per job (`try/except`) with live incremental scorecards after EVERY job!

Queue (6 High-ROI Models — all fresh from original foundation base, strict clean/synth & license segregation):
  - RTX-1: `german_kanzlei_ppocrv6_ft_v2_cand` (`CC-BY-4.0`/`MIT`, normalized ꝛ->r/ʒ->z/#->"" + Ratsbuch 16c + Dresden 1665 + Bullinger 16c Antiqua)
  - RTX-2: `arabic_naskh_ppocrv6_ft_cand` (`CC-BY-4.0`, commercial-safe classical Arabic Naskh bookhand, Arabic-only pruned codec)
  - RTX-3: `persian_nastaliq_ppocrv6_ft_v2_cand` (`CC-BY-NC-4.0`, HPMD x2 + NUST-UHWR 7.5k closing گ:0->5236x!)
  - RTX-4: `ottoman_riqah_ppocrv6_ft_v2_cand` (`CC-BY-NC-4.0`, Ottoman Riqah x2 + classical Arabic Naskh bookhand mix)
  - RTX-5: `german_kurrent_ppocrv6_ft_synth_v1_cand` (`CC-BY-4.0`/`MIT`, `synthetic_augmented: True`: 75% Kurrent v2 clean + 25% bleed-through + CA corner bleed + wet smears + droplets + Kadelle/rare glyphs!)
  - RTX-6: `modern_cursive_ppocrv6_ft_cand` (`CC-BY-4.0`, 12px-padded ScaDS 10k + 15% 19c Swiss + 20% 10-style technical/notebook paper snapped/freeform + bleed-through!)
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from wave6_ppocrv6_engine import (
    CUDA_ENV,
    CUDA_PY,
    eval_pack_ppocrv6_rocm,
    run_wsl,
    train_ppocrv6,
    win_to_wsl,
)

OV_DIR = ROOT / "data/ft_overnight_20261226"
OUT_DIR = ROOT / "data/eval/overnight_dual_gpu_20261226"
LOG_DIR = OUT_DIR / "rtx5060ti_logs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

SCORE_JSON = OUT_DIR / "rtx5060ti_scorecard.json"
SCORE_MD = OUT_DIR / "rtx5060ti_scorecard.md"

BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"
SEG_MODEL = "~/kraken-models/blla_wave7_commercial.mlmodel"


def _eval_arrow_cuda(model_wsl: str, arrow_path: Path, rtl: bool = False, max_lines: int = 500) -> dict[str, Any]:
    """Fast line-level CER evaluator on RTX 5060 Ti CUDA for binary .arrow test shards (HPMD, Ottoman, ScaDS)."""
    bdir = "R" if rtl else "L"
    tdir = "horizontal-rl" if rtl else "horizontal-lr"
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
    num_threads=4,
    num_line_workers=0,
    batch_size=32,
    bidi_reordering={bdir!r},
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
    seg = Segmentation(
        type="baselines",
        imagename=f"l_{{i}}.png",
        text_direction={tdir!r},
        script_detection=False,
        lines=[BaselineLine(id="l0", baseline=[[0, yb], [w - 1, yb]], boundary=[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])],
    )
    recs = list(net.predict(im, seg))
    pred = unicodedata.normalize("NFC", " ".join((recs[0].prediction if recs else "").split()))
    tot_ed += lev(pred, gt)
    tot_ch += len(gt)
    if pred == gt:
        exact += 1
    used += 1
dt = time.perf_counter() - t0
print("ARROW_EVAL_JSON=" + json.dumps({{
    "model": {model_wsl!r},
    "arrow": {arrow_path.name!r},
    "n_lines": used,
    "cer_pct": round(100.0 * tot_ed / max(1, tot_ch), 2),
    "exact_pct": round(100.0 * exact / max(1, used), 1),
    "sec": round(dt, 2),
}}))
"""
    rc, out = run_wsl(f"{CUDA_ENV} && {CUDA_PY} - <<'PY'\n{py}\nPY", timeout=900)
    if rc != 0:
        raise RuntimeError(f"CUDA arrow eval failed (rc={rc}):\n{out[-1200:]}")
    for ln in reversed(out.splitlines()):
        if ln.startswith("ARROW_EVAL_JSON="):
            return json.loads(ln.split("=", 1)[1])
    raise RuntimeError(f"ARROW_EVAL_JSON missing:\n{out[-800:]}")


def _save_report(state: dict[str, Any]) -> None:
    SCORE_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# RTX 5060 Ti 16GB (CUDA cu128) — Overnight Dual-GPU Scorecard (`2026-12-26`)",
        "",
        "| Job | Model | License | Elapsed | Best Val | Key Zero-Leakage A/B Results |",
        "|---|---|---|---:|---:|---|",
    ]
    for jid, info in state.get("jobs", {}).items():
        status = info.get("status", "pending")
        tr = info.get("train") or {}
        el = f"{tr.get('elapsed_min', 0):.1f}m" if tr else "-"
        va = f"{tr.get('best_val_acc', 0):.4f}" if tr.get("best_val_acc") else "-"
        ev_str = info.get("summary_line") or status
        lines.append(f"| `{jid}` | `{info.get('model_name', '')}` | `{info.get('license', '')}` | {el} | {va} | {ev_str} |")
    SCORE_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    state: dict[str, Any] = {"gpu": "NVIDIA GeForce RTX 5060 Ti 16GB (CUDA cu128 bf16-mixed)", "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": {}}

    def _run_job(jid: str, model_name: str, lic: str, fn) -> None:
        print(f"\n==================== [{jid}] {model_name} ({lic}) ====================", flush=True)
        state["jobs"][jid] = {"model_name": model_name, "license": lic, "status": "running"}
        _save_report(state)
        try:
            res = fn()
            state["jobs"][jid].update(res)
            state["jobs"][jid]["status"] = "done"
        except Exception as exc:
            state["jobs"][jid]["status"] = "failed"
            state["jobs"][jid]["error"] = str(exc)
            state["jobs"][jid]["traceback"] = traceback.format_exc()[-2000:]
            print(f"[ERROR] {jid} failed: {exc}", flush=True)
        _save_report(state)

    # ------------------------------------------------------------------
    # RTX-1: Normalized `german_kanzlei_ppocrv6_ft v2` (CC-BY-4.0 / MIT)
    # ------------------------------------------------------------------
    def job_rtx1() -> dict[str, Any]:
        cand = "~/kraken-models/german_kanzlei_ppocrv6_ft_v2_cand.safetensors"
        tr = train_ppocrv6(
            tag="rtx1_german_kanzlei_v2",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                OV_DIR / "s13_kanzlei_norm.arrow",
                ROOT / "data/ft_german_kanzlei_ppocrv6/stabs_dresden_train.arrow",
                ROOT / "data/ft_western_em_v3/bullinger_16c_la.arrow",
            ],
            eval_arrow=ROOT / "data/ft_german_kanzlei_ppocrv6/stabs_dresden_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=32,
            acc_grad=1,
            epochs=4,
            lr=2.0e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ÄÖÜXYßſ–„“§¶†%¼½¾",
            log_dir=LOG_DIR,
        )
        ev = {}
        for pk in ("gold12_german_kanzlei", "s13_eval_german_icfhr2016", "s13_eval_german_bbaw_kanzlei", "s13_eval_german_bbaw_waterdamaged"):
            ev[pk] = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name=pk, script="latin", rtl=False, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        s = " · ".join(f"{k.replace('s13_eval_german_','').replace('gold12_german_','')}: {v['tri_f1']:.4f} ({v['cer']*100:.1f}%)" for k, v in ev.items())
        return {"train": tr, "eval": ev, "summary_line": s}

    # ------------------------------------------------------------------
    # RTX-2: Commercial-Safe `arabic_naskh_ppocrv6_ft v1` (CC-BY-4.0)
    # ------------------------------------------------------------------
    def job_rtx2() -> dict[str, Any]:
        cand = "~/kraken-models/arabic_naskh_ppocrv6_ft_cand.safetensors"
        tr = train_ppocrv6(
            tag="rtx2_arabic_naskh_v1",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[ROOT / "data/ft_arabic_doc_v6_clean/s13_arabic_new.arrow"],
            eval_arrow=None,
            out_safetensors_wsl=cand,
            base_dir="R",
            device="cuda_bf16",
            max_width=1024,
            batch_size=32,
            acc_grad=1,
            epochs=5,
            lr=2.0e-4,
            warmup=60,
            prune_codec=True,
            extra_chars="ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءآأؤإئة٠١٢٣٤٥٦٧٨٩",
            log_dir=LOG_DIR,
        )
        ev = {}
        for pk in ("gold20_arabic_regional", "s13_eval_arabic_agapet"):
            ev[pk] = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name=pk, script="arabic", rtl=True, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        s = " · ".join(f"{k}: {v['tri_f1']:.4f} ({v['cer']*100:.1f}%, {v['gt_word_hits']} hits)" for k, v in ev.items())
        return {"train": tr, "eval": ev, "summary_line": s}

    # ------------------------------------------------------------------
    # RTX-3: `persian_nastaliq_ppocrv6_ft v2` (CC-BY-NC-4.0, HPMD x2 + NUST-UHWR 7.5k!)
    # ------------------------------------------------------------------
    def job_rtx3() -> dict[str, Any]:
        cand = "~/kraken-models/persian_nastaliq_ppocrv6_ft_v2_cand.safetensors"
        tr = train_ppocrv6(
            tag="rtx3_persian_nastaliq_v2",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                ROOT / "data/ft_persian_nastaliq_v1/persian_train.arrow",
                ROOT / "data/ft_persian_nastaliq_v1/persian_train.arrow",
                OV_DIR / "uhwr_nastaliq_train.arrow",
            ],
            eval_arrow=ROOT / "data/ft_persian_nastaliq_v1/persian_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="R",
            device="cuda_bf16",
            max_width=1024,
            batch_size=32,
            acc_grad=1,
            epochs=5,
            lr=2.0e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیءآأؤإئة۰۱۲۳۴۵۶۷۸۹",
            log_dir=LOG_DIR,
        )
        ev_new = _eval_arrow_cuda(cand, ROOT / "data/ft_persian_nastaliq_v1/persian_test.arrow", rtl=True, max_lines=734)
        ev_v1 = _eval_arrow_cuda("~/kraken-models/persian_nastaliq_ppocrv6_ft.safetensors", ROOT / "data/ft_persian_nastaliq_v1/persian_test.arrow", rtl=True, max_lines=734)
        ev_uhwr = _eval_arrow_cuda(cand, OV_DIR / "uhwr_nastaliq_val.arrow", rtl=True, max_lines=500)
        s = f"HPMD test CER: v2={ev_new['cer_pct']}% vs v1={ev_v1['cer_pct']}% | UHWR val CER={ev_uhwr['cer_pct']}%"
        return {"train": tr, "eval": {"hpmd_v2": ev_new, "hpmd_v1": ev_v1, "uhwr_val": ev_uhwr}, "summary_line": s}

    # ------------------------------------------------------------------
    # RTX-4: `ottoman_riqah_ppocrv6_ft v2` (CC-BY-NC-4.0, Riqah x2 + Naskh bookhand!)
    # ------------------------------------------------------------------
    def job_rtx4() -> dict[str, Any]:
        cand = "~/kraken-models/ottoman_riqah_ppocrv6_ft_v2_cand.safetensors"
        tr = train_ppocrv6(
            tag="rtx4_ottoman_riqah_v2",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                ROOT / "data/ft_ottoman_riqah_v1/ottoman_train.arrow",
                ROOT / "data/ft_ottoman_riqah_v1/ottoman_train.arrow",
                ROOT / "data/ft_arabic_doc_v6_clean/s13_arabic_new.arrow",
            ],
            eval_arrow=ROOT / "data/ft_ottoman_riqah_v1/ottoman_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="R",
            device="cuda_bf16",
            max_width=1024,
            batch_size=32,
            acc_grad=1,
            epochs=5,
            lr=2.0e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ابپتثجچحخدذرزژسشصضطظعغفقکگڭلمنوهیءآأؤإئة٠١٢٣٤٥٦٧٨٩",
            log_dir=LOG_DIR,
        )
        ev_new = _eval_arrow_cuda(cand, ROOT / "data/ft_ottoman_riqah_v1/ottoman_test.arrow", rtl=True, max_lines=142)
        ev_v1 = _eval_arrow_cuda("~/kraken-models/ottoman_riqah_ppocrv6_ft.safetensors", ROOT / "data/ft_ottoman_riqah_v1/ottoman_test.arrow", rtl=True, max_lines=142)
        s = f"Ottoman test CER: v2={ev_new['cer_pct']}% vs v1={ev_v1['cer_pct']}%"
        return {"train": tr, "eval": {"ottoman_v2": ev_new, "ottoman_v1": ev_v1}, "summary_line": s}

    # ------------------------------------------------------------------
    # RTX-5: `german_kurrent_ppocrv6_ft_synth_v1` (CC-BY-4.0 / MIT, synthetic_augmented=True)
    # ------------------------------------------------------------------
    def job_rtx5() -> dict[str, Any]:
        cand = "~/kraken-models/german_kurrent_ppocrv6_ft_synth_v1_cand.safetensors"
        tr = train_ppocrv6(
            tag="rtx5_german_kurrent_synth_v1",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                ROOT / "data/ft_german_kurrent_v1/dataset.arrow",
                ROOT / "data/ft_german_kurrent_v2/swiss19c.arrow",
                ROOT / "data/ft_german_kurrent_v2/dresden.arrow",
                ROOT / "data/ft_german_kurrent_v2/dresden.arrow",
                ROOT / "data/ft_german_kurrent_ppocrv6_v2/scads_german_train.arrow",
                ROOT / "data/ft_western_em_v3/bullinger_16c_la.arrow",
                OV_DIR / "kurrent_v2_synth_4k.arrow",
            ],
            eval_arrow=ROOT / "data/ft_german_kurrent_ppocrv6_v2/scads_german_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=32,
            acc_grad=1,
            epochs=4,
            lr=2.0e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ÄÖÜXYßſ–„“§¶†%¼½¾",
            log_dir=LOG_DIR,
        )
        ev = {}
        for pk in ("gold12_german_kurrent", "s13_eval_german_dresden_kurrent"):
            ev[pk] = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name=pk, script="latin", rtl=False, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        s = " · ".join(f"{k}: {v['tri_f1']:.4f} ({v['cer']*100:.2f}%, {v['gt_word_hits']} hits)" for k, v in ev.items())
        return {"train": tr, "eval": ev, "summary_line": s}

    # ------------------------------------------------------------------
    # RTX-6: `modern_cursive_ppocrv6_ft v1` (CC-BY-4.0, padded ScaDS 10k + 10-style tech paper!)
    # ------------------------------------------------------------------
    def job_rtx6() -> dict[str, Any]:
        cand = "~/kraken-models/modern_cursive_ppocrv6_ft_cand.safetensors"
        tr = train_ppocrv6(
            tag="rtx6_modern_cursive_v1",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                OV_DIR / "scads_padded_10k_train.arrow",
                ROOT / "data/ft_german_kurrent_v2/swiss19c.arrow",
                OV_DIR / "modern_notebook_synth_2500.arrow",
            ],
            eval_arrow=OV_DIR / "scads_padded_10k_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=32,
            acc_grad=1,
            epochs=4,
            lr=2.0e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ÄÖÜXYßſ–„“§¶†%¼½¾",
            log_dir=LOG_DIR,
        )
        ev_sc = _eval_arrow_cuda(cand, OV_DIR / "scads_padded_10k_val.arrow", rtl=False, max_lines=500)
        ev_0s = _eval_arrow_cuda(BASE_PPOCRV6, OV_DIR / "scads_padded_10k_val.arrow", rtl=False, max_lines=500)
        ev_k12 = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name="gold12_german_kurrent", script="latin", rtl=False, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        s = f"ScaDS-pad CER: new={ev_sc['cer_pct']}% vs 0-shot={ev_0s['cer_pct']}% | gold12_kurrent={ev_k12['tri_f1']:.4f}"
        return {"train": tr, "eval": {"scads_new": ev_sc, "scads_0shot": ev_0s, "gold12_kurrent": ev_k12}, "summary_line": s}

    # Run ALREADY-STAGED jobs first so RTX 5060 Ti starts at t=0 while remaining synthetic shards finish compiling!
    _run_job("RTX-2", "arabic_naskh_ppocrv6_ft_cand", "CC-BY-4.0", job_rtx2)
    _run_job("RTX-3", "persian_nastaliq_ppocrv6_ft_v2_cand", "CC-BY-NC-4.0", job_rtx3)
    _run_job("RTX-4", "ottoman_riqah_ppocrv6_ft_v2_cand", "CC-BY-NC-4.0", job_rtx4)
    _run_job("RTX-1", "german_kanzlei_ppocrv6_ft_v2_cand", "CC-BY-4.0 / MIT", job_rtx1)
    _run_job("RTX-5", "german_kurrent_ppocrv6_ft_synth_v1_cand", "CC-BY-4.0 / MIT (synth)", job_rtx5)
    _run_job("RTX-6", "modern_cursive_ppocrv6_ft_cand", "CC-BY-4.0 (synth)", job_rtx6)

    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_report(state)
    print("\n=== RTX 5060 Ti OVERNIGHT QUEUE COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
