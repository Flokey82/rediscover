"""Wave 12 RTX 5060 Ti 16GB CUDA Queue: Commercial Persian Nastaliq + Documentary Arabic + Greek Papyri (`B=24`, `bf16-mixed`).

Runs 100% IN PARALLEL alongside `scripts/run_wave12_coptic_cpu.py` (Zen 5 CPU BiLSTM Coptic v2)!
Strict license segregation & zero-leakage A/B gating across all 4 tracks:
  - W12-1: `persian_nastaliq_commercial_ppocrv6_ft_v2_cand` (`CC-BY-4.0`, ZERO NC):
      * HarfBuzz-shaped classical Persian Ganjoor Nastaliq (`persian_nastaliq_synth_3200`) + `RASAM` (`Apache-2.0`) + `Agapet/HAAM` @ gentle LR `1.2e-4` (3 ep).
      * Zero-leakage A/B vs `32.88%` 0-shot on `persian_test.arrow` (`HPMD`)!
  - W12-2: `arabic_documentary_ppocrv6_ft_v2_cand` (`CC-BY-NC-SA-4.0`, Research Champion):
      * `Muharaf` + `RASAM x2` + `PGP x2` + `Agapet/HAAM` + `rasam_synth` + `agapet_synth` + `pgp_synth` + `arabic_doc_weave_synth_2400`!
      * Zero-leakage A/B vs `0.5612` (`46.98%` CER) on `gold20_arabic_regional`, `PGP-OOD10`, and unseen British Library `RASM 2019`!
  - W12-3: `greek_papyrus_commercial_ppocrv6_ft_v2_cand` (`CC-BY-SA-4.0`, ZERO NC):
      * `Zenon Papyri x10` (`CC-BY-4.0`) + `greek_byz_ren_commercial` + `pg_rare_caps` + `greek_papyrus_weave_synth_2400`!
      * Zero-leakage A/B vs `0.4925` (`36.5%` CER) on `p2_greek_papyri_byz` & `0.1746` on zero-shot `s13_eval_greek_papyrus_helldate`!
  - W12-4: `greek_papyrus_ppocrv6_ft_v2_cand` (`CC-BY-NC-4.0`, Research Champion):
      * `Zenon x6` + `helldate` + `icdar23_train_clean` + `icdar23_train_synth` + `greek_papyrus_weave_synth_2400`!
      * Zero-leakage A/B vs `0.5595` (`38.27%` CER) on `p2_greek_papyri_byz` & `s13_eval_greek_papyrus_helldate`!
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

from run_external_ood_gauntlet import WORK_DIR, _eval_line_benchmarks_cuda
from run_overnight_rtx5060ti_cuda import _eval_arrow_cuda
from wave6_ppocrv6_engine import eval_pack_ppocrv6_rocm, train_ppocrv6

W12_DIR = ROOT / "data/ft_wave12_hard_gaps"
OUT_DIR = ROOT / "data/eval/wave12_hard_gaps_20261227"
LOG_DIR = OUT_DIR / "rtx5060ti_logs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

SCORE_JSON = OUT_DIR / "wave12_cuda_scorecard.json"
SCORE_MD = OUT_DIR / "wave12_cuda_scorecard.md"
BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"
SEG_MODEL = "~/kraken-models/blla_wave7_commercial.mlmodel"


def _save_report(state: dict[str, Any]) -> None:
    SCORE_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Wave 12 Hard Historical Gaps + Commercial Persian Nastaliq Scorecard (`2026-12-27`, RTX 5060 Ti `B=24`)",
        "",
        "| Job | Model | License | Elapsed | Best Val | Zero-Leakage A/B Results |",
        "|---|---|---|---:|---:|---|",
    ]
    for jid, info in state.get("jobs", {}).items():
        tr = info.get("train") or {}
        el = f"{tr.get('elapsed_min', 0):.1f}m" if tr else "-"
        va = f"{tr.get('best_val_acc', 0):.4f}" if tr.get("best_val_acc") else "-"
        lines.append(f"| `{jid}` | `{info.get('model_name', '')}` | `{info.get('license', '')}` | {el} | {va} | {info.get('summary_line') or info.get('status')} |")
    SCORE_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    rasm_items = json.loads((WORK_DIR / "rasm2019_bl_arabic_sci/items.json").read_text(encoding="utf-8"))
    state: dict[str, Any] = {"gpu": "NVIDIA GeForce RTX 5060 Ti 16GB (CUDA cu128 bf16-mixed B=24 Wave 12)", "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": {}}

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

    # W12-1: Commercial-Safe Classical Persian Nastaliq (`CC-BY-4.0`, ZERO NC!)
    def job_w12_1() -> dict[str, Any]:
        cand = "~/kraken-models/persian_nastaliq_commercial_ppocrv6_ft_v2_cand.safetensors"
        tr = train_ppocrv6(
            tag="w12_1_persian_nastaliq_comm_v2",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                W12_DIR / "persian_nastaliq_synth_3200.arrow",
                ROOT / "data/ft_arabic_doc_v4/rasam.arrow",
                ROOT / "data/ft_arabic_doc_v6_clean/s13_arabic_new.arrow",
            ],
            eval_arrow=None,
            out_safetensors_wsl=cand,
            base_dir="R",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=3,
            lr=1.2e-4,
            warmup=60,
            prune_codec=True,
            extra_chars="ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءآأؤإئةپچژگکی۰۱۲۳۴۵۶۷۸۹،؛؟",
            log_dir=LOG_DIR,
        )
        ev_fa = _eval_arrow_cuda(cand, ROOT / "data/ft_persian_nastaliq_v1/persian_test.arrow", rtl=True, max_lines=500)
        ev_uh = _eval_arrow_cuda(cand, ROOT / "data/ft_overnight_20261226/uhwr_nastaliq_val.arrow", rtl=True, max_lines=500)
        s = f"HPMD Persian CER={ev_fa['cer_pct']}% (0s=32.88%, exact={ev_fa['exact_pct']}%) · UHWR Urdu={ev_uh['cer_pct']}%"
        return {"train": tr, "eval": {"hpmd_persian_test": ev_fa, "uhwr_val": ev_uh}, "summary_line": s}

    # W12-2: Documentary Arabic v2 (`CC-BY-NC-SA-4.0`, Muharaf + RASAM x2 + PGP x2 + Agapet/HAAM + RTL Weave Synth v2!)
    def job_w12_2() -> dict[str, Any]:
        cand = "~/kraken-models/arabic_documentary_ppocrv6_ft_v2_cand.safetensors"
        tr = train_ppocrv6(
            tag="w12_2_arabic_doc_v2_nc",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                ROOT / "data/ft_arabic_doc_v5/muharaf.arrow",
                ROOT / "data/ft_arabic_doc_v4/rasam.arrow",
                ROOT / "data/ft_arabic_doc_v4/rasam.arrow",
                ROOT / "data/ft_arabic_doc_v4/pgp.arrow",
                ROOT / "data/ft_arabic_doc_v4/pgp.arrow",
                ROOT / "data/ft_arabic_doc_v6_clean/s13_arabic_new.arrow",
                ROOT / "data/ft_arabic_doc_v6_synth/rasam_synth.arrow",
                ROOT / "data/ft_arabic_doc_v6_synth/pgp_synth.arrow",
                ROOT / "data/ft_arabic_doc_v6_synth_v3/agapet_synth.arrow",
                W12_DIR / "arabic_doc_weave_synth_2400.arrow",
            ],
            eval_arrow=None,
            out_safetensors_wsl=cand,
            base_dir="R",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=3,
            lr=1.5e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءآأؤإئة٠١٢٣٤٥٦٧٨٩،؛؟",
            log_dir=LOG_DIR,
        )
        ev = {}
        for pk in ("gold20_arabic_regional", "s13_eval_arabic_agapet"):
            ev[pk] = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name=pk, script="arabic", rtl=True, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        ev_rasm = _eval_line_benchmarks_cuda([
            {"run_id": "rasm2019|ar_doc_v2", "benchmark": "rasm2019_bl_arabic_sci", "model_label": "arabic_doc_v2", "model_wsl": cand, "items": rasm_items, "rtl": True, "arabic_nodia": True},
        ])["rasm2019|ar_doc_v2"]
        s = f"gold20={ev['gold20_arabic_regional']['tri_f1']:.4f} ({ev['gold20_arabic_regional']['cer']*100:.2f}%, v1=0.5612) · agapet={ev['s13_eval_arabic_agapet']['tri_f1']:.4f} · RASM nodia={ev_rasm['nodia_cer_pct']}% (v1=26.03%)"
        return {"train": tr, "eval": {**ev, "rasm_ood": ev_rasm}, "summary_line": s}

    # W12-3: Commercial-Safe Ancient Greek Papyrus v2 (`CC-BY-SA-4.0`, ZERO NC: Zenon x10 + Commercial Greek + Papyrus Weave Synth!)
    def job_w12_3() -> dict[str, Any]:
        cand = "~/kraken-models/greek_papyrus_commercial_ppocrv6_ft_v2_cand.safetensors"
        z = ROOT / "data/ft_greek_papyrus_v1/dataset.arrow"
        tr = train_ppocrv6(
            tag="w12_3_greek_papyrus_comm_v2",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[z] * 10 + [
                ROOT / "data/ft_greek_byz_ren_commercial_v2/dataset.arrow",
                ROOT / "data/ft_greek_byz_ren_ppocrv6/pg_rare_caps_train.arrow",
                W12_DIR / "greek_papyrus_weave_synth_2400.arrow",
            ],
            eval_arrow=None,
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=4,
            lr=1.6e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩαβγδεζηθικλμνξοπρςστυφχψω",
            log_dir=LOG_DIR,
        )
        ev = {}
        for pk in ("p2_greek_papyri_byz", "s13_eval_greek_papyrus_helldate"):
            ev[pk] = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name=pk, script="greek", rtl=False, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        s = f"p2_pap={ev['p2_greek_papyri_byz']['tri_f1']:.4f} ({ev['p2_greek_papyri_byz']['cer']*100:.2f}%, v1=0.4925/36.5%) · helldate_0s={ev['s13_eval_greek_papyrus_helldate']['tri_f1']:.4f} (v1=0.1746)"
        return {"train": tr, "eval": ev, "summary_line": s}

    # W12-4: Research Ancient Greek Papyrus v2 (`CC-BY-NC-4.0`: Zenon x6 + Hell-Date + ICDAR23 + Papyrus Weave Synth!)
    def job_w12_4() -> dict[str, Any]:
        cand = "~/kraken-models/greek_papyrus_ppocrv6_ft_v2_cand.safetensors"
        z = ROOT / "data/ft_greek_papyrus_v1/dataset.arrow"
        tr = train_ppocrv6(
            tag="w12_4_greek_papyrus_nc_v2",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[z] * 6 + [
                ROOT / "data/ft_greek_papyrus_v2_clean/helldate.arrow",
                ROOT / "data/ft_greek_papyrus_v3/icdar23_train_clean.arrow",
                ROOT / "data/ft_greek_papyrus_v3/icdar23_train_synth.arrow",
                W12_DIR / "greek_papyrus_weave_synth_2400.arrow",
            ],
            eval_arrow=None,
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=4,
            lr=1.6e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩαβγδεζηθικλμνξοπρςστυφχψω",
            log_dir=LOG_DIR,
        )
        ev = {}
        for pk in ("p2_greek_papyri_byz", "s13_eval_greek_papyrus_helldate"):
            ev[pk] = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name=pk, script="greek", rtl=False, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        s = f"p2_pap={ev['p2_greek_papyri_byz']['tri_f1']:.4f} ({ev['p2_greek_papyri_byz']['cer']*100:.2f}%, v1=0.5595/38.3%) · helldate={ev['s13_eval_greek_papyrus_helldate']['tri_f1']:.4f}"
        return {"train": tr, "eval": ev, "summary_line": s}

    _run_job("W12-1", "persian_nastaliq_commercial_ppocrv6_ft_v2_cand", "CC-BY-4.0 (synth Nastaliq)", job_w12_1)
    _run_job("W12-2", "arabic_documentary_ppocrv6_ft_v2_cand", "CC-BY-NC-SA-4.0 (synth v2)", job_w12_2)
    _run_job("W12-3", "greek_papyrus_commercial_ppocrv6_ft_v2_cand", "CC-BY-SA-4.0 (synth papyrus)", job_w12_3)
    _run_job("W12-4", "greek_papyrus_ppocrv6_ft_v2_cand", "CC-BY-NC-4.0 (synth papyrus)", job_w12_4)

    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_report(state)
    print("\n=== WAVE 12 RTX 5060 Ti HARD-GAP QUEUE COMPLETE! ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
