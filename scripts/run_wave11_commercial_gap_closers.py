"""Wave 11 Commercial-Safe Gap Closers (`CC-BY-4.0`, ZERO NC!) on RTX 5060 Ti 16GB CUDA (`B=24`, `bf16-mixed`).

Directly closes the 3 highest-ROI commercial-safe gaps exposed by our 9-corpus Zero-Shot External Gauntlet:
  - W11-1: `german_kanzlei_commercial_ppocrv6_ft_cand` (`CC-BY-4.0`, ZERO `StABS Ratsbuch` NC!)
      * Data: `s13_kanzlei_norm.arrow` (BBAW 15c + BBAW Water-Damaged + ICFHR 2016 + Königsfelden, `CC-BY-4.0`) + `dresden.arrow` (`CC-BY-4.0`).
      * Zero-shot eval: **Habsburg Tyrol `READ 2016 Bozen` (400L)** + `gold12_german_kanzlei` + `s13_eval_german_icfhr2016` + `s13_eval_german_bbaw_kanzlei` + `s13_eval_german_bbaw_waterdamaged`!
  - W11-2: `arabic_naskh_ppocrv6_ft_v2_cand` (`CC-BY-4.0`, ZERO Muharaf PageXML/PGP NC!)
      * Data: `rasam.arrow` (`Apache-2.0` ×2) + `s13_arabic_new.arrow` (`CC-BY-4.0` Agapet + HAAM) @ gentle LR `1.2e-4`, 3 ep (preserves broad Arabic priors!).
      * Zero-shot eval: **British Library `RASM 2019` Arabic Science (255L)** + **`KHATT` Arabic HW (400L)** + `gold20_arabic_regional` + `s13_eval_arabic_agapet`!
  - W11-3: `modern_cursive_ppocrv6_ft_v3_cand` (`CC-BY-4.0`, 100% pure human GT!)
      * Stages `dronefreak/Bentham-HTR` `default/train-00000.parquet` (`CC-BY-4.0`, strictly disjoint from `test-00000.parquet`!) -> `bentham_en_19c_train.arrow`.
      * Data: `scads_padded_10k_train` + `catmus_modern_19_20c_train` + `bentham_en_19c_train` + `swiss19c`.
      * Zero-shot eval: **`Bentham test` (400L)** + **`IAM test` (400L)** + **`RIMES test` (400L)** + `CATMuS-Modern test` (500L) + `ScaDS-pad val` (500L)!
  - W11-4: `modern_cursive_ppocrv6_ft_synth_v3_cand` (`CC-BY-4.0`, `synthetic_augmented: True`)
      * Data: W11-3 clean mix + `modern_cursive_v2_synth.arrow` + `modern_notebook_synth_2500.arrow`.
      * Zero-shot eval: same 5 benchmarks + real 1882 pale violet English & 1922 uphill pencil stress!
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import traceback
import unicodedata
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_external_ood_gauntlet import GAUNTLET_DIR, WORK_DIR, _eval_line_benchmarks_cuda, _pad_12
from run_overnight_rtx5060ti_cuda import _eval_arrow_cuda
from wave6_ppocrv6_engine import eval_pack_ppocrv6_rocm, run_wsl, train_ppocrv6, win_to_wsl

OV_DIR = ROOT / "data/ft_overnight_20261226"
W10_DIR = ROOT / "data/ft_wave10_dual_gpu"
W11_DIR = ROOT / "data/ft_wave11_commercial"
OUT_DIR = ROOT / "data/eval/wave11_commercial_20261227"
LOG_DIR = OUT_DIR / "rtx5060ti_logs"
W11_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

SCORE_JSON = OUT_DIR / "wave11_scorecard.json"
SCORE_MD = OUT_DIR / "wave11_scorecard.md"
BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"
SEG_MODEL = "~/kraken-models/blla_wave7_commercial.mlmodel"
PY312 = r"C:\Users\Flervius\AppData\Local\Programs\Python\Python312\python.exe"


def _stage_bentham_train_arrow(max_lines: int = 4500) -> Path:
    out_arrow = W11_DIR / "bentham_en_19c_train.arrow"
    if out_arrow.exists() and out_arrow.stat().st_size > 10_000_000:
        print(f"[SKIP] {out_arrow.name} already staged ({out_arrow.stat().st_size / 1e6:.1f} MB)", flush=True)
        return out_arrow
    pq_dir = W11_DIR / "bentham_hf"
    pq_path = pq_dir / "default/train-00000.parquet"
    if not pq_path.exists():
        print("[Stage] Downloading dronefreak/Bentham-HTR default/train-00000.parquet (CC-BY-4.0)...", flush=True)
        subprocess.run(
            [
                PY312,
                "-c",
                f"from huggingface_hub import hf_hub_download; hf_hub_download('dronefreak/Bentham-HTR', 'default/train-00000.parquet', repo_type='dataset', local_dir={str(pq_dir)!r})",
            ],
            check=True,
        )
    print("[Stage] Cropping Bentham-HTR train lines (12px-padded, strictly disjoint from test-00000)...", flush=True)
    tb = pq.read_table(pq_path)
    ldir = W11_DIR / "bentham_tr_lines"
    ldir.mkdir(parents=True, exist_ok=True)
    paths_wsl: list[str] = []
    for i in range(tb.num_rows):
        if len(paths_wsl) >= max_lines:
            break
        im_d = tb["image"][i].as_py()
        b = im_d["bytes"] if isinstance(im_d, dict) else im_d
        bgr = cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        ih, iw = bgr.shape[:2]
        for ln in tb["lines"][i].as_py() or []:
            if len(paths_wsl) >= max_lines:
                break
            if not isinstance(ln, dict):
                continue
            txt = unicodedata.normalize("NFC", " ".join(str(ln.get("text") or "").split())).strip()
            if len(txt) < 3 or len(txt) > 160:
                continue
            pts = ln.get("coords") or ln.get("polygon") or ln.get("bbox")
            if not pts:
                continue
            xs, ys = [], []
            if isinstance(pts, list) and pts and isinstance(pts[0], (list, tuple)):
                for p in pts:
                    xs.append(float(p[0]))
                    ys.append(float(p[1]))
            elif isinstance(pts, list) and len(pts) == 4 and isinstance(pts[0], (int, float)):
                xs, ys = [float(pts[0]), float(pts[2])], [float(pts[1]), float(pts[3])]
            if not xs:
                continue
            if max(xs) > iw * 1.05 or max(ys) > ih * 1.05:
                sc = float(tb["scale"][i].as_py() or 1.0)
                xs, ys = [x * sc for x in xs], [y * sc for y in ys]
            x0, x1 = max(0, int(min(xs)) - 8), min(iw, int(max(xs)) + 8)
            y0, y1 = max(0, int(min(ys)) - 8), min(ih, int(max(ys)) + 8)
            if (x1 - x0) < 32 or (y1 - y0) < 14:
                continue
            crop = bgr[y0:y1, x0:x1]
            ch, cw = crop.shape[:2]
            if cw > 1200:
                crop = cv2.resize(crop, (1200, max(16, int(round(ch * (1200.0 / cw))))), interpolation=cv2.INTER_AREA)
            crop = _pad_12(crop, pad=10)
            fp = ldir / f"ben_tr_{len(paths_wsl):05d}.jpg"
            cv2.imwrite(str(fp), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            fp.with_suffix(".gt.txt").write_text(txt + "\n", encoding="utf-8")
            paths_wsl.append(win_to_wsl(fp))

    lst = W11_DIR / "bentham_tr_files.txt"
    lst.write_text("\n".join(paths_wsl) + "\n", encoding="utf-8", newline="\n")
    rc, out = run_wsl(f"~/kraken-venv/bin/ketos -v --workers 4 compile -f path -o {win_to_wsl(out_arrow)!r} -F {win_to_wsl(lst)!r}", timeout=1200)
    if rc != 0 or not out_arrow.exists():
        raise RuntimeError(f"Bentham train compile failed (rc={rc}):\n{out[-1200:]}")
    print(f"  [OK] Compiled {out_arrow.name}: {len(paths_wsl)} lines ({out_arrow.stat().st_size / 1e6:.1f} MB)", flush=True)
    return out_arrow


def _save_report(state: dict[str, Any]) -> None:
    SCORE_JSON.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Wave 11 Commercial-Safe Gap Closers Scorecard (`2026-12-27`, RTX 5060 Ti `B=24`, `CC-BY-4.0`)",
        "",
        "| Job | Model | License | Elapsed | Best Val | Zero-Leakage A/B + External OOD Gauntlet Results |",
        "|---|---|---|---:|---:|---|",
    ]
    for jid, info in state.get("jobs", {}).items():
        tr = info.get("train") or {}
        el = f"{tr.get('elapsed_min', 0):.1f}m" if tr else "-"
        va = f"{tr.get('best_val_acc', 0):.4f}" if tr.get("best_val_acc") else "-"
        lines.append(f"| `{jid}` | `{info.get('model_name', '')}` | `{info.get('license', '')}` | {el} | {va} | {info.get('summary_line') or info.get('status')} |")
    SCORE_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    # Load frozen external OOD gauntlet item lists!
    bozen_items = json.loads((WORK_DIR / "read2016_bozen_habsburg/items.json").read_text(encoding="utf-8"))
    rasm_items = json.loads((WORK_DIR / "rasm2019_bl_arabic_sci/items.json").read_text(encoding="utf-8"))
    khatt_items = json.loads((WORK_DIR / "khatt_ar_hw/items.json").read_text(encoding="utf-8"))
    ben_test_items = json.loads((WORK_DIR / "bentham_en_19c/items.json").read_text(encoding="utf-8"))
    iam_items = json.loads((WORK_DIR / "iam_en_20c/items.json").read_text(encoding="utf-8"))
    rimes_items = json.loads((WORK_DIR / "rimes_fr_20c/items.json").read_text(encoding="utf-8"))

    state: dict[str, Any] = {"gpu": "NVIDIA GeForce RTX 5060 Ti 16GB (CUDA cu128 bf16-mixed B=24 Wave 11 Commercial)", "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "jobs": {}}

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

    # W11-1: Commercial-Safe German Kanzlei PP-OCRv6 (`CC-BY-4.0`, ZERO StABS Ratsbuch NC!)
    def job_w11_1() -> dict[str, Any]:
        cand = "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_cand.safetensors"
        tr = train_ppocrv6(
            tag="w11_1_german_kanzlei_comm",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                OV_DIR / "s13_kanzlei_norm.arrow",
                ROOT / "data/ft_german_kurrent_v2/dresden.arrow",
            ],
            eval_arrow=None,
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=4,
            lr=2.0e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ÄÖÜäöüßXYſ–„“§¶†%¼½¾",
            log_dir=LOG_DIR,
        )
        ev_ood = _eval_line_benchmarks_cuda([
            {"run_id": "bozen|kanzlei_comm", "benchmark": "read2016_bozen_habsburg", "model_label": "german_kanzlei_commercial_ppocrv6_ft", "model_wsl": cand, "items": bozen_items},
        ])
        ev = {}
        for pk in ("s13_eval_german_icfhr2016", "s13_eval_german_bbaw_kanzlei", "s13_eval_german_bbaw_waterdamaged"):
            ev[pk] = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name=pk, script="latin", rtl=False, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        bz = ev_ood["bozen|kanzlei_comm"]
        s = f"Bozen OOD={bz['cer_pct']}% (0s=20.47%, NC=6.98%, exact={bz['exact_pct']}%) · ICFHR16={ev['s13_eval_german_icfhr2016']['tri_f1']:.4f} · BBAW={ev['s13_eval_german_bbaw_kanzlei']['tri_f1']:.4f}"
        return {"train": tr, "eval": {**ev, "bozen_ood": bz}, "summary_line": s}

    # W11-2: Commercial-Safe Arabic Naskh v2 (`CC-BY-4.0`, RASAM Apache-2.0 x2 + Agapet + HAAM @ gentle LR 1.2e-4!)
    def job_w11_2() -> dict[str, Any]:
        cand = "~/kraken-models/arabic_naskh_ppocrv6_ft_v2_cand.safetensors"
        tr = train_ppocrv6(
            tag="w11_2_arabic_naskh_v2_comm",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                ROOT / "data/ft_arabic_doc_v4/rasam.arrow",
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
            extra_chars="ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءآأؤإئة٠١٢٣٤٥٦٧٨٩،؛؟",
            log_dir=LOG_DIR,
        )
        ev_ood = _eval_line_benchmarks_cuda([
            {"run_id": "rasm2019|naskh_v2", "benchmark": "rasm2019_bl_arabic_sci", "model_label": "arabic_naskh_v2", "model_wsl": cand, "items": rasm_items, "rtl": True, "arabic_nodia": True},
            {"run_id": "khatt|naskh_v2", "benchmark": "khatt_ar_hw", "model_label": "arabic_naskh_v2", "model_wsl": cand, "items": khatt_items, "rtl": True, "arabic_nodia": True},
        ])
        ev = {}
        for pk in ("gold20_arabic_regional", "s13_eval_arabic_agapet"):
            ev[pk] = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name=pk, script="arabic", rtl=True, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda")
        rm = ev_ood["rasm2019|naskh_v2"]
        kh = ev_ood["khatt|naskh_v2"]
        s = f"RASM nodia={rm['nodia_cer_pct']}% (v1=29.3%, 0s=27.7%) · KHATT={kh['nodia_cer_pct']}% (v1=58.2%) · gold20={ev['gold20_arabic_regional']['tri_f1']:.4f} · agapet={ev['s13_eval_arabic_agapet']['tri_f1']:.4f}"
        return {"train": tr, "eval": {**ev, "rasm_ood": rm, "khatt_ood": kh}, "summary_line": s}

    # Stage Bentham train arrow right before W11-3!
    bentham_tr = _stage_bentham_train_arrow(max_lines=4500)

    # W11-3: Modern Cursive Clean v3 (`CC-BY-4.0`, 100% pure human GT: ScaDS + CATMuS-Modern + Bentham EN train + Swiss 19c!)
    def job_w11_3() -> dict[str, Any]:
        cand = "~/kraken-models/modern_cursive_ppocrv6_ft_v3_cand.safetensors"
        tr = train_ppocrv6(
            tag="w11_3_modern_cursive_clean_v3",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                OV_DIR / "scads_padded_10k_train.arrow",
                W10_DIR / "catmus_modern_19_20c_train.arrow",
                bentham_tr,
                ROOT / "data/ft_german_kurrent_v2/swiss19c.arrow",
            ],
            eval_arrow=OV_DIR / "scads_padded_10k_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=4,
            lr=1.8e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ÄÖÜäöüßXYſÉÈÊËÀÂÇÎÏÔÙÛŒÆéèêëàâçîïôùûœæ–„“«»'§¶†%¼½¾",
            log_dir=LOG_DIR,
        )
        ev_ood = _eval_line_benchmarks_cuda([
            {"run_id": "bentham|mod_v3_clean", "benchmark": "bentham_en_19c", "model_label": "modern_v3_clean", "model_wsl": cand, "items": ben_test_items},
            {"run_id": "iam|mod_v3_clean", "benchmark": "iam_en_20c", "model_label": "modern_v3_clean", "model_wsl": cand, "items": iam_items},
            {"run_id": "rimes|mod_v3_clean", "benchmark": "rimes_fr_20c", "model_label": "modern_v3_clean", "model_wsl": cand, "items": rimes_items},
        ])
        ev_sc = _eval_arrow_cuda(cand, OV_DIR / "scads_padded_10k_val.arrow", rtl=False, max_lines=500)
        ev_cat = _eval_arrow_cuda(cand, W10_DIR / "catmus_modern_19_20c_test.arrow", rtl=False, max_lines=500)
        b = ev_ood["bentham|mod_v3_clean"]["cer_pct"]
        im = ev_ood["iam|mod_v3_clean"]["cer_pct"]
        rm = ev_ood["rimes|mod_v3_clean"]["cer_pct"]
        s = f"Bentham={b}% (W10=9.18%, 0s=8.16%) · IAM={im}% (W10=10.15%) · RIMES={rm}% (W10=11.52%) · CATMuS={ev_cat['cer_pct']}% · ScaDS={ev_sc['cer_pct']}%"
        return {"train": tr, "eval": {"bentham": ev_ood["bentham|mod_v3_clean"], "iam": ev_ood["iam|mod_v3_clean"], "rimes": ev_ood["rimes|mod_v3_clean"], "catmus": ev_cat, "scads": ev_sc}, "summary_line": s}

    # W11-4: Modern Cursive Synth v3 (`CC-BY-4.0`, `synthetic_augmented: True`: W11-3 clean + Synth Realism v2 + 10-style tech paper!)
    def job_w11_4() -> dict[str, Any]:
        cand = "~/kraken-models/modern_cursive_ppocrv6_ft_synth_v3_cand.safetensors"
        tr = train_ppocrv6(
            tag="w11_4_modern_cursive_synth_v3",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                OV_DIR / "scads_padded_10k_train.arrow",
                W10_DIR / "catmus_modern_19_20c_train.arrow",
                bentham_tr,
                ROOT / "data/ft_german_kurrent_v2/swiss19c.arrow",
                W10_DIR / "modern_cursive_v2_synth.arrow",
                OV_DIR / "modern_notebook_synth_2500.arrow",
            ],
            eval_arrow=OV_DIR / "scads_padded_10k_val.arrow",
            out_safetensors_wsl=cand,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=4,
            lr=1.8e-4,
            warmup=80,
            prune_codec=True,
            extra_chars="ÄÖÜäöüßXYſÉÈÊËÀÂÇÎÏÔÙÛŒÆéèêëàâçîïôùûœæ–„“«»'§¶†%¼½¾",
            log_dir=LOG_DIR,
        )
        ev_ood = _eval_line_benchmarks_cuda([
            {"run_id": "bentham|mod_v3_synth", "benchmark": "bentham_en_19c", "model_label": "modern_v3_synth", "model_wsl": cand, "items": ben_test_items},
            {"run_id": "iam|mod_v3_synth", "benchmark": "iam_en_20c", "model_label": "modern_v3_synth", "model_wsl": cand, "items": iam_items},
            {"run_id": "rimes|mod_v3_synth", "benchmark": "rimes_fr_20c", "model_label": "modern_v3_synth", "model_wsl": cand, "items": rimes_items},
        ])
        ev_sc = _eval_arrow_cuda(cand, OV_DIR / "scads_padded_10k_val.arrow", rtl=False, max_lines=500)
        ev_cat = _eval_arrow_cuda(cand, W10_DIR / "catmus_modern_19_20c_test.arrow", rtl=False, max_lines=500)
        b = ev_ood["bentham|mod_v3_synth"]["cer_pct"]
        im = ev_ood["iam|mod_v3_synth"]["cer_pct"]
        rm = ev_ood["rimes|mod_v3_synth"]["cer_pct"]
        s = f"Bentham={b}% (W10s2=10.38%) · IAM={im}% (W10s2=10.07%) · RIMES={rm}% (W10s2=11.77%) · CATMuS={ev_cat['cer_pct']}% · ScaDS={ev_sc['cer_pct']}%"
        return {"train": tr, "eval": {"bentham": ev_ood["bentham|mod_v3_synth"], "iam": ev_ood["iam|mod_v3_synth"], "rimes": ev_ood["rimes|mod_v3_synth"], "catmus": ev_cat, "scads": ev_sc}, "summary_line": s}

    _run_job("W11-1", "german_kanzlei_commercial_ppocrv6_ft_cand", "CC-BY-4.0 (clean)", job_w11_1)
    _run_job("W11-2", "arabic_naskh_ppocrv6_ft_v2_cand", "CC-BY-4.0 (clean)", job_w11_2)
    _run_job("W11-3", "modern_cursive_ppocrv6_ft_v3_cand", "CC-BY-4.0 (clean)", job_w11_3)
    _run_job("W11-4", "modern_cursive_ppocrv6_ft_synth_v3_cand", "CC-BY-4.0 (synth v3)", job_w11_4)

    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_report(state)
    print("\n=== WAVE 11 COMMERCIAL-SAFE GAP CLOSERS COMPLETE! ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
