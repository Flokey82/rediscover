"""Track 1 Master Orchestrator: Train & Zero-Leakage A/B Evaluate New Paleographic Specialists.

Runs uncontested on Radeon 890M ROCm GPU (`16-mixed` + pre-pruned single-script codecs per
`docs/FINETUNING_RECIPE.md` Recipe B) across 4 new specialists:
  1. `persian_nastaliq_ppocrv6_ft_cand.safetensors`       (`CC-BY-NC-4.0`, HPMD 2,576 train / 734 test)
  2. `ottoman_riqah_ppocrv6_ft_cand.safetensors`          (`CC-BY-NC-SA-4.0`, OpenITI MAKHZAN 3,160 train / 142 test)
  3. `latin_gothic_mufi_ppocrv6_ft_cand.safetensors`      (`CC-BY-4.0`, CATMuS Gothic + Paris Bible + ÖNB 3891)
  4. `sanskrit_devanagari_ccby_ppocrv6_ft_cand.safetensors` (`CC-BY-4.0`, 16-ep cold-head Himalaya + Heidelberg UB)

Never overwrites existing production checkpoints; outputs full JSON + Markdown zero-leakage scorecards
to `data/eval/track1_specialists_ab.md` & `.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from wave6_ppocrv6_engine import (
    eval_lines_ppocrv6_rocm,
    eval_pack_ppocrv6_rocm,
    train_ppocrv6,
)

BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"
LOG_DIR = ROOT / "data/eval/track1_logs"
OUT_JSON = ROOT / "data/eval/track1_specialists_ab.json"
OUT_MD = ROOT / "data/eval/track1_specialists_ab.md"


def run_persian() -> dict[str, Any]:
    print("\n" + "=" * 72 + "\n[TRACK 1.1] PERSIAN NASTALIQ (HPMD, CC-BY-NC-4.0)\n" + "=" * 72, flush=True)
    d = ROOT / "data/ft_persian_nastaliq_v1"
    cand = "~/kraken-models/persian_nastaliq_ppocrv6_ft_cand.safetensors"
    tr = train_ppocrv6(
        tag="track1_persian_nastaliq",
        base_model_wsl=BASE_PPOCRV6,
        train_arrows=[d / "persian_train.arrow"],
        eval_arrow=d / "persian_val.arrow",
        out_safetensors_wsl=cand,
        base_dir="R",
        device="rocm_fp16",
        max_width=1024,
        batch_size=16,
        acc_grad=1,
        epochs=8,
        lr=2.0e-4,
        warmup=80,
        prune_codec=True,
        log_dir=LOG_DIR,
    )
    print(f"  Trained Persian Nastaliq in {tr['elapsed_min']} min | best_val_acc={tr['best_val_acc']}", flush=True)
    ev_stock = eval_lines_ppocrv6_rocm(model_wsl=BASE_PPOCRV6, lines_dir=d / "test_lines", rtl=True, max_lines=350)
    ev_muh = eval_lines_ppocrv6_rocm(model_wsl="~/kraken-models/muharaf_rec_best.mlmodel", lines_dir=d / "test_lines", rtl=True, max_lines=350, use_gpu_rec=False)
    ev_cand = eval_lines_ppocrv6_rocm(model_wsl=cand, lines_dir=d / "test_lines", rtl=True, max_lines=350)
    print(f"  HPMD Test (N={ev_cand['n_lines']}): Muharaf={ev_muh['cer_pct']}% | 0-shot PPOCRv6={ev_stock['cer_pct']}% | CAND={ev_cand['cer_pct']}% ({ev_cand['exact_pct']}% exact)", flush=True)
    return {"license": "CC-BY-NC-4.0", "train": tr, "eval_muharaf": ev_muh, "eval_0shot": ev_stock, "eval_cand": ev_cand}


def run_ottoman() -> dict[str, Any]:
    print("\n" + "=" * 72 + "\n[TRACK 1.2] OTTOMAN TURKISH DIPLOMATIC (MAKHZAN, CC-BY-NC-SA-4.0)\n" + "=" * 72, flush=True)
    d = ROOT / "data/ft_ottoman_riqah_v1"
    cand = "~/kraken-models/ottoman_riqah_ppocrv6_ft_cand.safetensors"
    tr = train_ppocrv6(
        tag="track1_ottoman_riqah",
        base_model_wsl=BASE_PPOCRV6,
        train_arrows=[d / "ottoman_train.arrow"],
        eval_arrow=d / "ottoman_val.arrow",
        out_safetensors_wsl=cand,
        base_dir="R",
        device="rocm_fp16",
        max_width=1024,
        batch_size=16,
        acc_grad=1,
        epochs=8,
        lr=2.0e-4,
        warmup=80,
        prune_codec=True,
        log_dir=LOG_DIR,
    )
    print(f"  Trained Ottoman Diplomatic in {tr['elapsed_min']} min | best_val_acc={tr['best_val_acc']}", flush=True)
    ev_stock = eval_lines_ppocrv6_rocm(model_wsl=BASE_PPOCRV6, lines_dir=d / "test_lines", rtl=True, max_lines=200)
    ev_muh = eval_lines_ppocrv6_rocm(model_wsl="~/kraken-models/muharaf_rec_best.mlmodel", lines_dir=d / "test_lines", rtl=True, max_lines=200, use_gpu_rec=False)
    ev_cand = eval_lines_ppocrv6_rocm(model_wsl=cand, lines_dir=d / "test_lines", rtl=True, max_lines=200)
    print(f"  MAKHZAN Test (N={ev_cand['n_lines']}): Muharaf={ev_muh['cer_pct']}% | 0-shot PPOCRv6={ev_stock['cer_pct']}% | CAND={ev_cand['cer_pct']}% ({ev_cand['exact_pct']}% exact)", flush=True)
    return {"license": "CC-BY-NC-SA-4.0", "train": tr, "eval_muharaf": ev_muh, "eval_0shot": ev_stock, "eval_cand": ev_cand}


def run_gothic_latin() -> dict[str, Any]:
    print("\n" + "=" * 72 + "\n[TRACK 1.3] ABBREVIATED GOTHIC LATIN + MUFI (CC-BY-4.0)\n" + "=" * 72, flush=True)
    d = ROOT / "data/ft_latin_gothic_mufi_v1"
    cand = "~/kraken-models/latin_gothic_mufi_ppocrv6_ft_cand.safetensors"
    tr = train_ppocrv6(
        tag="track1_latin_gothic_mufi",
        base_model_wsl=BASE_PPOCRV6,
        train_arrows=[d / "gothic_train.arrow"],
        eval_arrow=d / "gothic_val.arrow",
        out_safetensors_wsl=cand,
        base_dir="L",
        device="rocm_fp16",
        max_width=1024,
        batch_size=16,
        acc_grad=1,
        epochs=8,
        lr=2.0e-4,
        warmup=80,
        prune_codec=True,
        log_dir=LOG_DIR,
    )
    print(f"  Trained Gothic Latin + MUFI in {tr['elapsed_min']} min | best_val_acc={tr['best_val_acc']}", flush=True)
    ev_stock = eval_lines_ppocrv6_rocm(model_wsl=BASE_PPOCRV6, lines_dir=d / "test_lines", rtl=False, max_lines=350)
    ev_catmus = eval_lines_ppocrv6_rocm(model_wsl="~/kraken-models/catmus-medieval-1.6.0.mlmodel", lines_dir=d / "test_lines", rtl=False, max_lines=350, use_gpu_rec=False)
    ev_cand = eval_lines_ppocrv6_rocm(model_wsl=cand, lines_dir=d / "test_lines", rtl=False, max_lines=350)
    # Also verify zero regression on frozen gold20_medieval_latin!
    ev_g20_cat = eval_pack_ppocrv6_rocm(model_wsl="~/kraken-models/catmus-medieval-1.6.0.mlmodel", pack_name="gold20_medieval_latin", script="latin", rtl=False, use_gpu_rec=False)
    ev_g20_cand = eval_pack_ppocrv6_rocm(model_wsl=cand, pack_name="gold20_medieval_latin", script="latin", rtl=False, use_gpu_rec=True)
    print(
        f"  Gothic Test (N={ev_cand['n_lines']}): CATMuS={ev_catmus['cer_pct']}% | 0-shot PPOCRv6={ev_stock['cer_pct']}% | CAND={ev_cand['cer_pct']}% ({ev_cand['exact_pct']}% exact)\n"
        f"  gold20_medieval_latin: CATMuS tri_f1={ev_g20_cat['tri_f1']} | CAND tri_f1={ev_g20_cand['tri_f1']}",
        flush=True,
    )
    return {
        "license": "CC-BY-4.0",
        "train": tr,
        "eval_catmus": ev_catmus,
        "eval_0shot": ev_stock,
        "eval_cand": ev_cand,
        "gold20_catmus": {k: v for k, v in ev_g20_cat.items() if k != "per_item"},
        "gold20_cand": {k: v for k, v in ev_g20_cand.items() if k != "per_item"},
    }


def run_sanskrit_coldhead() -> dict[str, Any]:
    print("\n" + "=" * 72 + "\n[TRACK 1.4] SANSKRIT DEVANAGARI PP-OCRv6 16-EP COLD-HEAD (CC-BY-4.0)\n" + "=" * 72, flush=True)
    a_him = ROOT / "data/ft_sanskrit_devanagari_apache_v1/himalaya_train_clean.arrow"
    a_hd = ROOT / "data/ft_sanskrit_heidelberg_ccby/heidelberg_deva_clean.arrow"
    a_val = ROOT / "data/ft_sanskrit_devanagari_apache_v1/himalaya_val.arrow"
    te_dir = ROOT / "data/ft_sanskrit_devanagari_apache_v1/test_lines"
    cand = "~/kraken-models/sanskrit_devanagari_ccby_ppocrv6_ft_cand.safetensors"
    tr = train_ppocrv6(
        tag="track1_sanskrit_ppocrv6_16ep",
        base_model_wsl=BASE_PPOCRV6,
        train_arrows=[a_him, a_hd],
        eval_arrow=a_val,
        out_safetensors_wsl=cand,
        base_dir="L",
        device="rocm_fp16",
        max_width=1024,
        batch_size=16,
        acc_grad=1,
        epochs=16,
        lr=3.5e-4,
        warmup=120,
        prune_codec=True,
        log_dir=LOG_DIR,
    )
    print(f"  Trained Sanskrit 16-ep Cold-Head in {tr['elapsed_min']} min | best_val_acc={tr['best_val_acc']}", flush=True)
    ev_bilstm = eval_lines_ppocrv6_rocm(model_wsl="~/kraken-models/sanskrit_devanagari_ccby_ft.mlmodel", lines_dir=te_dir, rtl=False, max_lines=250, use_gpu_rec=False)
    ev_cand = eval_lines_ppocrv6_rocm(model_wsl=cand, lines_dir=te_dir, rtl=False, max_lines=250)
    print(f"  Himalaya Test (N={ev_cand['n_lines']}): BiLSTM CC-BY={ev_bilstm['cer_pct']}% | PP-OCRv6 16-ep={ev_cand['cer_pct']}% ({ev_cand['exact_pct']}% exact)", flush=True)
    return {"license": "CC-BY-4.0", "train": tr, "eval_bilstm": ev_bilstm, "eval_cand": ev_cand}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default="all", help="Comma-separated subset: persian,ottoman,gothic,sanskrit or all")
    args = ap.parse_args()
    sel = {"persian", "ottoman", "gothic", "sanskrit"} if args.only == "all" else {s.strip().lower() for s in args.only.split(",")}

    results: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    if "persian" in sel:
        results["persian_nastaliq"] = run_persian()
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    if "ottoman" in sel:
        results["ottoman_riqah"] = run_ottoman()
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    if "gothic" in sel:
        results["latin_gothic_mufi"] = run_gothic_latin()
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    if "sanskrit" in sel:
        results["sanskrit_devanagari_ppocrv6"] = run_sanskrit_coldhead()
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render clean Markdown summary
    md = ["# Track 1 New Paleographic Specialists — Zero-Leakage A/B Scorecard", ""]
    md.append("| Specialist | License | Train Min | Baseline CER | 0-Shot PP-OCRv6 CER | **Candidate CER** | Exact % |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    if "persian_nastaliq" in results:
        r = results["persian_nastaliq"]
        md.append(f"| `persian_nastaliq_ppocrv6_ft` | `{r['license']}` | {r['train']['elapsed_min']} | {r['eval_muharaf']['cer_pct']}% *(Muharaf)* | {r['eval_0shot']['cer_pct']}% | **{r['eval_cand']['cer_pct']}%** | {r['eval_cand']['exact_pct']}% |")
    if "ottoman_riqah" in results:
        r = results["ottoman_riqah"]
        md.append(f"| `ottoman_riqah_ppocrv6_ft` | `{r['license']}` | {r['train']['elapsed_min']} | {r['eval_muharaf']['cer_pct']}% *(Muharaf)* | {r['eval_0shot']['cer_pct']}% | **{r['eval_cand']['cer_pct']}%** | {r['eval_cand']['exact_pct']}% |")
    if "latin_gothic_mufi" in results:
        r = results["latin_gothic_mufi"]
        md.append(f"| `latin_gothic_mufi_ppocrv6_ft` | `{r['license']}` | {r['train']['elapsed_min']} | {r['eval_catmus']['cer_pct']}% *(CATMuS 1.6)* | {r['eval_0shot']['cer_pct']}% | **{r['eval_cand']['cer_pct']}%** | {r['eval_cand']['exact_pct']}% |")
    if "sanskrit_devanagari_ppocrv6" in results:
        r = results["sanskrit_devanagari_ppocrv6"]
        md.append(f"| `sanskrit_devanagari_ccby_ppocrv6_ft` *(16-ep)* | `{r['license']}` | {r['train']['elapsed_min']} | {r['eval_bilstm']['cer_pct']}% *(BiLSTM CC-BY)* | — | **{r['eval_cand']['cer_pct']}%** | {r['eval_cand']['exact_pct']}% |")
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved Track 1 scorecard -> {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
