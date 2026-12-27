"""GPU A Overnight WAVE 4 Final Polish & Wild Verification — NVIDIA RTX 5060 Ti 16GB (`B=24`).

Completes our CA-corner-bleed + wet-ink-smear + droplet + water-stain synthetic fleet across the
remaining 3 scripts + runs a fast RTX 5060 Ti CUDA wild Austrian/German verification benchmark:
  - W4-1: `ottoman_riqah_ppocrv6_ft_v2_synth_cand` (`CC-BY-NC-4.0`, Ottoman x2 + Naskh + 2,200 RTL synth!)
  - W4-2: `ethiopic_geez_ppocrv6_ft_v2_synth_cand` (`CC-BY-4.0`, 25k HHD + 4,000 Ethiopic synth fresh from pp-ocrv6-ethiopic!)
  - W4-3: `armenian_codex_ppocrv6_ft_v2_synth_cand` (`CC-BY-4.0`, Armenian 1.2k + 400 synth, 0% Georgian leak!)
  - W4-4: Wild Austrian/German Wave 7 + Fuggerzeitungen CUDA benchmark comparing our new overnight German champions!
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from run_overnight_rtx5060ti_cuda import _eval_arrow_cuda
from run_overnight_rtx5060ti_wave3 import _build_archival_synth_arrow
from wave6_ppocrv6_engine import (
    CUDA_ENV,
    CUDA_PY,
    run_wsl,
    train_ppocrv6,
)

OV_DIR = ROOT / "data/ft_overnight_20261226"
OUT_DIR = ROOT / "data/eval/overnight_dual_gpu_20261226"
LOG_DIR = OUT_DIR / "rtx5060ti_wave4_logs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

SCORE_JSON = OUT_DIR / "rtx5060ti_wave4_scorecard.json"
SCORE_MD = OUT_DIR / "rtx5060ti_wave4_scorecard.md"
WILD_MD = OUT_DIR / "wild_austrian_verification.md"

BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"
BASE_ETHIOPIC = "~/kraken-models/pp-ocrv6-ethiopic.safetensors"
SEG_MODEL = "~/kraken-models/blla_wave7_commercial.mlmodel"


def _save_report(state: dict[str, Any]) -> None:
    SCORE_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# RTX 5060 Ti 16GB (CUDA cu128, Wave 4 Final, B=24) — Overnight Scorecard (`2026-12-27`)",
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


def run_wild_austrian_benchmark() -> dict[str, Any]:
    """Run our new overnight German champions on wild Wave 7 & Fuggerzeitungen scans on RTX 5060 Ti CUDA."""
    candidates: list[Path] = []
    for pat in (
        "data/scans/diverse_stress_wave7*/*.jpg",
        "data/scans/wave7*/*.jpg",
        "data/scans/fugger*/*.jpg",
        "data/scans/*kurrent*/*.jpg",
    ):
        candidates.extend(sorted(ROOT.glob(pat)))
    # Deduplicate and cap at 10 diverse scans
    seen = set()
    picked = []
    for p in candidates:
        if p.resolve() not in seen and "qc_" not in p.name.lower():
            seen.add(p.resolve())
            picked.append({"id": f"{p.parent.name}/{p.stem}", "img_wsl": windows_to_wsl_path(p)})
        if len(picked) >= 10:
            break
    if not picked:
        return {"summary_line": "no wild scans found"}

    models = {
        "kurrent_v3_clean": "~/kraken-models/german_kurrent_ppocrv6_ft_v3_cand.safetensors",
        "kurrent_v2_synth": "~/kraken-models/german_kurrent_ppocrv6_ft_synth_v1_cand.safetensors",
        "kurrent_v1_old": "~/kraken-models/german_kurrent_ppocrv6_ft.safetensors",
        "kanzlei_v1_cand": "~/kraken-models/german_kanzlei_ppocrv6_ft_cand.safetensors",
        "modern_cursive_v1": "~/kraken-models/modern_cursive_ppocrv6_ft_cand.safetensors",
        "ppocrv6_0shot": "~/kraken-models/pp-ocrv6-medium.safetensors",
    }

    py_code = """
import json, os, sys
from pathlib import Path
from PIL import Image
import torch
from kraken import blla
from kraken.configs import RecognitionInferenceConfig
from kraken.lib import vgsl
from kraken.models import load_models

req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
seg_net = vgsl.TorchVGSLModel.load_model(os.path.expanduser(req["seg_model"]))
imgs, segs = {}, {}
for s in req["samples"]:
    im = Image.open(s["img_wsl"]).convert("RGB")
    imgs[s["id"]] = im
    segs[s["id"]] = blla.segment(im, model=seg_net, text_direction="horizontal-lr", device="cuda:0")

out = {s["id"]: {} for s in req["samples"]}
for mname, mp in req["models"].items():
    p_exp = os.path.expanduser(mp)
    if not Path(p_exp).exists():
        continue
    net = load_models(p_exp, tasks=["recognition"])[0]
    net.prepare_for_inference(RecognitionInferenceConfig(
        accelerator="gpu", device=1, precision="32-true", num_threads=4, num_line_workers=0, batch_size=32, bidi_reordering="L"
    ))
    for s in req["samples"]:
        sid = s["id"]
        lines, confs = [], []
        for r in net.predict(imgs[sid], segs[sid]):
            if r.prediction and r.prediction.strip():
                lines.append(r.prediction.strip())
            if r.confidences:
                confs.append(sum(r.confidences) / max(1, len(r.confidences)))
        out[sid][mname] = {
            "n_lines": len(lines),
            "mean_conf": round(sum(confs) / max(1, len(confs)), 4) if confs else 0.0,
            "preview": " | ".join(lines[:3])[:220],
        }
Path(sys.argv[2]).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fi, \
         tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fo, \
         tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8", newline="\n") as fp:
        req_p, res_p, py_p = Path(fi.name), Path(fo.name), Path(fp.name)
    try:
        req_p.write_text(json.dumps({"seg_model": SEG_MODEL, "samples": picked, "models": models}), encoding="utf-8")
        py_p.write_text(py_code, encoding="utf-8")
        rc, out = run_wsl(f"{CUDA_ENV} && {CUDA_PY} '{windows_to_wsl_path(py_p)}' '{windows_to_wsl_path(req_p)}' '{windows_to_wsl_path(res_p)}'", timeout=600)
        if rc != 0:
            raise RuntimeError(f"Wild benchmark failed (rc={rc}): {out[-1000:]}")
        res = json.loads(res_p.read_text(encoding="utf-8"))
    finally:
        req_p.unlink(missing_ok=True)
        res_p.unlink(missing_ok=True)
        py_p.unlink(missing_ok=True)

    md = ["# Wild Austrian & German Overnight Champions Verification (RTX 5060 Ti CUDA)", ""]
    wins_vs_0shot = 0
    for sid, mdict in res.items():
        md.append(f"## `{sid}`")
        md.append("| Model | Lines | Mean Conf | Preview |")
        md.append("|---|---:|---:|---|")
        best_new = max((mdict[k]["mean_conf"] for k in ("kurrent_v3_clean", "kurrent_v2_synth", "kanzlei_v1_cand", "modern_cursive_v1") if k in mdict), default=0.0)
        base_0s = mdict.get("ppocrv6_0shot", {}).get("mean_conf", 0.0)
        if best_new >= base_0s:
            wins_vs_0shot += 1
        for mn, rv in sorted(mdict.items(), key=lambda kv: -kv[1]["mean_conf"]):
            prev = rv["preview"].replace("|", "/")
            md.append(f"| `{mn}` | {rv['n_lines']} | {rv['mean_conf']:.4f} | {prev[:140]} |")
        md.append("")
    WILD_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"wild": res, "summary_line": f"Evaluated {len(res)} wild Austrian/German folios; new champions beat/tie 0-shot on {wins_vs_0shot}/{len(res)}"}


def main() -> None:
    state: dict[str, Any] = {"gpu": "NVIDIA GeForce RTX 5060 Ti 16GB (CUDA cu128 bf16-mixed B=24 Wave 4 Final)", "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": {}}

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

    # W4-1: Ottoman Riqah v2 Synth (`CC-BY-NC-4.0`)
    def job_w4_1() -> dict[str, Any]:
        ott = ROOT / "data/ft_ottoman_riqah_v1/ottoman_train.arrow"
        ar = ROOT / "data/ft_arabic_doc_v6_clean/s13_arabic_new.arrow"
        synth_a = _build_archival_synth_arrow(tag="ottoman_2200", src_arrows=[ott, ar], n_lines=2200, rtl=True, seed=4100)
        cand = "~/kraken-models/ottoman_riqah_ppocrv6_ft_v2_synth_cand.safetensors"
        tr = train_ppocrv6(
            tag="w4_1_ottoman_v2_synth",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[ott, ott, ar, synth_a],
            eval_arrow=ROOT / "data/ft_ottoman_riqah_v1/ottoman_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="R",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=5,
            lr=2.0e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ابپتثجچحخدذرزژسشصضطظعغفقکگڭلمنوهیءآأؤإئة٠١٢٣٤٥٦٧٨٩",
            log_dir=LOG_DIR,
        )
        ev = _eval_arrow_cuda(cand, ROOT / "data/ft_ottoman_riqah_v1/ottoman_test.arrow", rtl=True, max_lines=142)
        return {"train": tr, "eval": ev, "summary_line": f"Ottoman test CER={ev['cer_pct']}% (exact={ev['exact_pct']}%)"}

    # W4-2: Ethiopic Ge'ez v2 Synth (`CC-BY-4.0`, fresh from pp-ocrv6-ethiopic!)
    def job_w4_2() -> dict[str, Any]:
        eth_tr = OV_DIR / "ethiopic_hhd_25k_train.arrow"
        synth_a = _build_archival_synth_arrow(tag="ethiopic_4000", src_arrows=[eth_tr], n_lines=4000, rtl=False, seed=4200)
        cand = "~/kraken-models/ethiopic_geez_ppocrv6_ft_v2_synth_cand.safetensors"
        tr = train_ppocrv6(
            tag="w4_2_ethiopic_v2_synth",
            base_model_wsl=BASE_ETHIOPIC,
            train_arrows=[eth_tr, synth_a],
            eval_arrow=OV_DIR / "ethiopic_hhd_25k_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=3,
            lr=1.5e-4,
            warmup=80,
            prune_codec=False,
            log_dir=LOG_DIR,
        )
        ev = _eval_arrow_cuda(cand, OV_DIR / "ethiopic_hhd_25k_val.arrow", rtl=False, max_lines=500)
        return {"train": tr, "eval": ev, "summary_line": f"HHD val CER={ev['cer_pct']}% (vs clean v2 17.0% / v1 21.42%)"}

    # W4-3: Armenian Bolorgir v2 Synth (`CC-BY-4.0`, 0% Georgian leak!)
    def job_w4_3() -> dict[str, Any]:
        arm = ROOT / "data/ft_armenian_codex_v2/armenian_train.arrow"
        synth_a = _build_archival_synth_arrow(tag="armenian_400", src_arrows=[arm], n_lines=400, rtl=False, seed=4300)
        cand = "~/kraken-models/armenian_codex_ppocrv6_ft_v2_synth_cand.safetensors"
        tr = train_ppocrv6(
            tag="w4_3_armenian_v2_synth",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[arm, synth_a],
            eval_arrow=ROOT / "data/ft_armenian_codex_v2/armenian_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=16,
            acc_grad=1,
            epochs=8,
            lr=2.0e-4,
            warmup=40,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        ev = _eval_arrow_cuda(cand, ROOT / "data/ft_armenian_codex_v2/armenian_val.arrow", rtl=False, max_lines=198)
        return {"train": tr, "eval": ev, "summary_line": f"Armenian val CER={ev['cer_pct']}% (exact={ev['exact_pct']}%)"}

    _run_job("W4-1", "ottoman_riqah_ppocrv6_ft_v2_synth_cand", "CC-BY-NC-4.0 (synth)", job_w4_1)
    _run_job("W4-2", "ethiopic_geez_ppocrv6_ft_v2_synth_cand", "CC-BY-4.0 (synth)", job_w4_2)
    _run_job("W4-3", "armenian_codex_ppocrv6_ft_v2_synth_cand", "CC-BY-4.0 (synth)", job_w4_3)
    _run_job("W4-4", "wild_austrian_german_verification", "eval-only", run_wild_austrian_benchmark)

    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_report(state)
    print("\n=== RTX 5060 Ti WAVE 4 FINAL COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
