"""Wave 6 Stage D — Tier 2C German Kurrent, Tier 2D Ethiopic (from pp-ocrv6-ethiopic), & Tier 3A Sanskrit Devanagari Backbone Transfer.

Pair 1 (Parallel GPU + CPU):
  - GPU (`rocm_fp16`): `ethiopic_geez_ppocrv6_ft` (warm-started from `pp-ocrv6-ethiopic.safetensors` on 15,000 HHD lines)
  - CPU (`cpu_bf16`): `german_kurrent_ppocrv6_ft` (7,405 Basel + Dresden×2 + Swiss 19c Kurrent lines)

Pair 2 (Parallel GPU + CPU — Cross-Script Backbone Transfer via `--resize new` over HGNet+SVTR!):
  - GPU (`rocm_fp16`): `sanskrit_devanagari_pothi_ppocrv6_ft` (11,001 eGangotri pothī lines, NC track)
  - CPU (`cpu_bf16`): `sanskrit_devanagari_apache_ppocrv6_ft` (4,437 QC himalaya-ai lines, Apache-2.0 commercial-safe!)

Coptic remains explicitly PINNED (prod v1 live) until additional image-bearing Coptic GT (3k-6k lines) is acquired.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path.cwd() / "src"))

from scripts.wave6_ppocrv6_engine import (
    eval_lines_ppocrv6_rocm,
    eval_pack_ppocrv6_rocm,
    train_ppocrv6,
)

OUT_JSON = Path("data/eval/wave6_stage_d_kurrent_ethiopic_sanskrit.json")
OUT_MD = Path("data/eval/wave6_stage_d_kurrent_ethiopic_sanskrit.md")
LOG_DIR = Path("data/eval/wave6_logs")
BASE_MED = "~/kraken-models/pp-ocrv6-medium.safetensors"
BASE_ETH = "~/kraken-models/pp-ocrv6-ethiopic.safetensors"


def main() -> int:
    report: dict[str, Any] = {
        "stage": "wave6_stage_d",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    # --- Pair 1: Ethiopic (ROCm FP16) + German Kurrent (CPU BF16) ---
    eth_arrows = [Path("data/ft_ethiopic_geez_v2/dataset_15k.arrow")]
    kur_arrows = [
        Path("data/ft_german_kurrent_v1/dataset.arrow"),
        Path("data/ft_german_kurrent_v2/dresden.arrow"),
        Path("data/ft_german_kurrent_v2/dresden.arrow"),
        Path("data/ft_german_kurrent_v2/swiss19c.arrow"),
    ]
    eth_out = "~/kraken-models/ethiopic_geez_ppocrv6_ft.safetensors"
    kur_out = "~/kraken-models/german_kurrent_ppocrv6_ft.safetensors"

    print("=== Wave 6 Stage D Pair 1: Ethiopic (ROCm FP16, from pp-ocrv6-ethiopic) + German Kurrent (CPU BF16) ===", flush=True)
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_eth = ex.submit(
            train_ppocrv6,
            tag="ethiopic_geez_ppocrv6_clean",
            base_model_wsl=BASE_ETH,
            train_arrows=eth_arrows,
            eval_arrow=None,
            out_safetensors_wsl=eth_out,
            base_dir="L",
            device="rocm_fp16",
            max_width=1024,
            batch_size=16,
            acc_grad=2,
            epochs=4,
            lr=1.5e-4,
            warmup=100,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        f_kur = ex.submit(
            train_ppocrv6,
            tag="german_kurrent_ppocrv6_clean",
            base_model_wsl=BASE_MED,
            train_arrows=kur_arrows,
            eval_arrow=None,
            out_safetensors_wsl=kur_out,
            base_dir="L",
            device="cpu_bf16",
            max_width=1280,
            batch_size=8,
            acc_grad=2,
            epochs=4,
            lr=2.0e-4,
            warmup=80,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        report["ethiopic_train"] = f_eth.result()
        report["kurrent_train"] = f_kur.result()

    print(f"[DONE] Ethiopic: {report['ethiopic_train']['elapsed_min']}m", flush=True)
    print(f"[DONE] Kurrent: {report['kurrent_train']['elapsed_min']}m", flush=True)

    # Evaluate Ethiopic on HHD test_18th & test_rand
    hhd_18_img = Path("data/corpora_htr/exotic_htr_gt/ethiopic_hhd/test/test_18th/image_18th")
    hhd_18_gt = Path("data/corpora_htr/exotic_htr_gt/ethiopic_hhd/test/test_18th/gt_18th")
    hhd_rd_img = Path("data/corpora_htr/exotic_htr_gt/ethiopic_hhd/test/test_rand/image_rand")
    hhd_rd_gt = Path("data/corpora_htr/exotic_htr_gt/ethiopic_hhd/test/test_rand/gt_rand")
    eth_eval: dict[str, Any] = {}
    for label, mp in [
        ("bilstm_v2_clean", "~/kraken-models/ethiopic_geez_ft.mlmodel"),
        ("ppocrv6_ethiopic_base", BASE_ETH),
        ("ppocrv6_geez_ft", eth_out),
    ]:
        eth_eval[label] = {
            "test_18th": eval_lines_ppocrv6_rocm(model_wsl=mp, lines_dir=hhd_18_img, gt_dir=hhd_18_gt, max_lines=150),
            "test_rand": eval_lines_ppocrv6_rocm(model_wsl=mp, lines_dir=hhd_rd_img, gt_dir=hhd_rd_gt, max_lines=150),
        }
        print(f"  [Ethiopic] {label:22s} | 18th={eth_eval[label]['test_18th']['cer_pct']:.2f}% | rand={eth_eval[label]['test_rand']['cer_pct']:.2f}%", flush=True)
    report["ethiopic_eval"] = eth_eval

    # Evaluate German Kurrent on gold12_german_kurrent & dresden
    kur_eval: dict[str, Any] = {}
    for label, mp in [
        ("bilstm_v2_clean", "~/kraken-models/german_kurrent_ft.mlmodel"),
        ("ppocrv6_0shot", BASE_MED),
        ("ppocrv6_kurrent_ft", kur_out),
    ]:
        kur_eval[label] = {
            "gold12_kurrent": eval_pack_ppocrv6_rocm(model_wsl=mp, pack_name="gold12_german_kurrent", script="german", rtl=False),
            "dresden_1673": eval_pack_ppocrv6_rocm(model_wsl=mp, pack_name="s13_eval_german_dresden_kurrent", script="german", rtl=False),
        }
        g12, dr = kur_eval[label]["gold12_kurrent"], kur_eval[label]["dresden_1673"]
        print(f"  [Kurrent]  {label:22s} | gold12 F1={g12['tri_f1']:.4f} CER={g12['cer']*100:.2f}% | dresden F1={dr['tri_f1']:.4f} CER={dr['cer']*100:.2f}%", flush=True)
    report["kurrent_eval"] = kur_eval

    # --- Pair 2: Sanskrit Devanagari Backbone Transfer (NC Pothī on GPU + Apache-2.0 Print/Doc on CPU) ---
    san_pothi_arrows = [Path("data/ft_sanskrit_devanagari_v2/dataset_11k.arrow")]
    san_apache_train = Path("data/ft_sanskrit_devanagari_apache_v1/himalaya_train_clean.arrow")
    san_apache_val = Path("data/ft_sanskrit_devanagari_apache_v1/himalaya_val.arrow")
    san_pothi_out = "~/kraken-models/sanskrit_devanagari_pothi_ppocrv6_ft.safetensors"
    san_apache_out = "~/kraken-models/sanskrit_devanagari_apache_ppocrv6_ft.safetensors"

    print("\n=== Wave 6 Stage D Pair 2: Sanskrit Devanagari Backbone Transfer (Pothī ROCm FP16 + Apache-2.0 CPU BF16) ===", flush=True)
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_sp = ex.submit(
            train_ppocrv6,
            tag="sanskrit_pothi_ppocrv6_clean",
            base_model_wsl=BASE_MED,
            train_arrows=san_pothi_arrows,
            eval_arrow=None,
            out_safetensors_wsl=san_pothi_out,
            base_dir="L",
            device="rocm_fp16",
            max_width=1280,
            batch_size=16,
            acc_grad=2,
            epochs=6,
            lr=3.0e-4,  # Slightly higher LR for fresh Devanagari CTC head transfer
            warmup=100,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        f_sa = ex.submit(
            train_ppocrv6,
            tag="sanskrit_apache_ppocrv6_clean",
            base_model_wsl=BASE_MED,
            train_arrows=[san_apache_train],
            eval_arrow=san_apache_val,
            out_safetensors_wsl=san_apache_out,
            base_dir="L",
            device="cpu_bf16",
            max_width=1024,
            batch_size=8,
            acc_grad=1,
            epochs=6,
            lr=3.0e-4,
            warmup=80,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        report["sanskrit_pothi_train"] = f_sp.result()
        report["sanskrit_apache_train"] = f_sa.result()

    him_te = Path("data/ft_sanskrit_devanagari_apache_v1/test_lines")
    m635_te = Path("data/corpora_htr/exotic_htr_gt/sanskrit_egangotri/lines/test")
    multi_te = Path("data/corpora_htr/exotic_htr_gt/sanskrit_egangotri/lines/test_multi_ms")
    san_eval: dict[str, Any] = {}
    for label, mp in [
        ("bilstm_apache_clean", "~/kraken-models/sanskrit_devanagari_apache_ft.mlmodel"),
        ("bilstm_pothi_v2_nc", "~/kraken-models/sanskrit_devanagari_ft.mlmodel"),
        ("ppocrv6_apache_ft", san_apache_out),
        ("ppocrv6_pothi_ft", san_pothi_out),
    ]:
        san_eval[label] = {
            "himalaya_test": eval_lines_ppocrv6_rocm(model_wsl=mp, lines_dir=him_te, max_lines=250),
            "pothi_M00635": eval_lines_ppocrv6_rocm(model_wsl=mp, lines_dir=m635_te, max_lines=200),
            "pothi_multi_ms": eval_lines_ppocrv6_rocm(model_wsl=mp, lines_dir=multi_te, max_lines=200),
        }
        print(
            f"  [Sanskrit] {label:22s} | himalaya={san_eval[label]['himalaya_test']['cer_pct']:.2f}% "
            f"| M00635={san_eval[label]['pothi_M00635']['cer_pct']:.2f}% "
            f"| multi={san_eval[label]['pothi_multi_ms']['cer_pct']:.2f}%",
            flush=True,
        )
    report["sanskrit_eval"] = san_eval

    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [
        "# Wave 6 Stage D — German Kurrent, Ethiopic/Ge'ez & Sanskrit Devanagari (`PP-OCRv6`) Scorecard",
        "",
        "## 1. Ethiopic / Ge'ez (`HHD test_18th` N=150 & `test_rand` N=150)",
        "| Model | `test_18th` CER | `test_rand` CER |",
        "|---|---:|---:|",
    ]
    for label, d in eth_eval.items():
        md.append(f"| `{label}` | {d['test_18th']['cer_pct']:.2f}% | {d['test_rand']['cer_pct']:.2f}% |")
    md += [
        "",
        "## 2. German Kurrent (`gold12_german_kurrent` N=12 & `dresden_1673` N=4)",
        "| Model | `gold12` `tri_f1` | `gold12` CER | `dresden` `tri_f1` | `dresden` CER |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, d in kur_eval.items():
        g12, dr = d["gold12_kurrent"], d["dresden_1673"]
        md.append(f"| `{label}` | {g12['tri_f1']:.4f} | {g12['cer']*100:.2f}% | {dr['tri_f1']:.4f} | {dr['cer']*100:.2f}% |")
    md += [
        "",
        "## 3. Sanskrit Devanagari Backbone Transfer (`himalaya` N=250, `M00635` N=200, `multi_ms` N=200)",
        "| Model | `himalaya` CER | `M00635` Pothī CER | `multi_ms` Pothī CER |",
        "|---|---:|---:|---:|",
    ]
    for label, d in san_eval.items():
        md.append(f"| `{label}` | {d['himalaya_test']['cer_pct']:.2f}% | {d['pothi_M00635']['cer_pct']:.2f}% | {d['pothi_multi_ms']['cer_pct']:.2f}% |")
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[OK] Stage D complete! Saved {OUT_JSON} and {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
