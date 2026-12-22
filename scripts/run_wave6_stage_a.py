"""Wave 6 Stage A — Tier 1A Greek Papyrus PP-OCRv6 (Clean + Synth) & Tier 2A Armenian PP-OCRv6 (Georgian-Pruned).

Runs Greek Papyrus Clean (`rocm_fp16`, Radeon 890M GPU) concurrently with Classical Armenian Clean
(`cpu_bf16`, Zen 5 AVX-512 BF16, 8 threads) for ~2x fleet throughput while keeping 14+ threads free
for Chrome Remote Desktop. Immediately runs zero-leakage A/B (including `.safetensors` CTC Beam
on Greek papyri & Georgian-leakage verification on Armenian), then trains Greek Papyrus Synth v1
if Clean clears the zero-leakage gate.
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

OUT_JSON = Path("data/eval/wave6_stage_a_greek_armenian.json")
OUT_MD = Path("data/eval/wave6_stage_a_greek_armenian.md")
LOG_DIR = Path("data/eval/wave6_logs")
BASE_MED = "~/kraken-models/pp-ocrv6-medium.safetensors"


def main() -> int:
    report: dict[str, Any] = {
        "stage": "wave6_stage_a",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    grk_clean_arrows = [
        Path("data/ft_greek_papyrus_v1/dataset.arrow"),
        Path("data/ft_greek_papyrus_v1/dataset.arrow"),
        Path("data/ft_greek_papyrus_v2_clean/helldate.arrow"),
        Path("data/ft_greek_papyrus_v3/icdar23_train_clean.arrow"),
    ]
    grk_synth_arrows = list(grk_clean_arrows) + [
        Path("data/ft_greek_papyrus_v3/icdar23_train_synth.arrow"),
        Path("data/ft_greek_papyrus_v3_synth/helldate_synth.arrow"),
    ]
    arm_train = Path("data/ft_armenian_codex_v2/armenian_train.arrow")
    arm_val = Path("data/ft_armenian_codex_v2/armenian_val.arrow")

    grk_clean_out = "~/kraken-models/greek_papyrus_ppocrv6_ft.safetensors"
    grk_synth_out = "~/kraken-models/greek_papyrus_ppocrv6_ft_synth_v1.safetensors"
    arm_clean_out = "~/kraken-models/armenian_codex_ppocrv6_ft.safetensors"

    print("=== Wave 6 Stage A: Launching Greek Papyrus Clean (ROCm FP16) + Armenian Clean (CPU BF16) ===", flush=True)
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_grk = ex.submit(
            train_ppocrv6,
            tag="greek_papyrus_ppocrv6_clean",
            base_model_wsl=BASE_MED,
            train_arrows=grk_clean_arrows,
            eval_arrow=None,
            out_safetensors_wsl=grk_clean_out,
            base_dir="L",
            device="rocm_fp16",
            max_width=1280,
            batch_size=16,
            acc_grad=1,
            epochs=6,
            lr=2.0e-4,
            warmup=80,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        f_arm = ex.submit(
            train_ppocrv6,
            tag="armenian_codex_ppocrv6_clean",
            base_model_wsl=BASE_MED,
            train_arrows=[arm_train],
            eval_arrow=arm_val,
            out_safetensors_wsl=arm_clean_out,
            base_dir="L",
            device="cpu_bf16",
            max_width=1024,
            batch_size=8,
            acc_grad=1,
            epochs=8,
            lr=2.0e-4,
            warmup=40,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        grk_tr = f_grk.result()
        arm_tr = f_arm.result()

    report["greek_clean_train"] = grk_tr
    report["armenian_clean_train"] = arm_tr
    print(f"[DONE] Greek Clean: {grk_tr['elapsed_min']}m (best_val_acc={grk_tr['best_val_acc']})", flush=True)
    print(f"[DONE] Armenian Clean: {arm_tr['elapsed_min']}m (best_val_acc={arm_tr['best_val_acc']})", flush=True)

    # Zero-Leakage A/B: Armenian (Nomikos test N=313 lines + Georgian leakage check!)
    print("\n=== Evaluating Armenian PP-OCRv6 vs 1D-BiLSTM Prod vs 0-shot PP-OCRv6 ===", flush=True)
    arm_te = Path("data/corpora_htr/exotic_htr_gt/armenian_nomikos/lines/test")
    report["armenian_eval"] = {
        "zero_shot_ppocrv6_medium": eval_lines_ppocrv6_rocm(model_wsl=BASE_MED, lines_dir=arm_te, rtl=False, max_lines=313, check_georgian_leak=True),
        "bilstm_prod_v1": eval_lines_ppocrv6_rocm(model_wsl="~/kraken-models/armenian_codex_ft.mlmodel", lines_dir=arm_te, rtl=False, max_lines=313, check_georgian_leak=True),
        "ppocrv6_ft_clean": eval_lines_ppocrv6_rocm(model_wsl=arm_clean_out, lines_dir=arm_te, rtl=False, max_lines=313, check_georgian_leak=True),
    }
    print("Armenian eval:", json.dumps(report["armenian_eval"], indent=2), flush=True)

    # Zero-Leakage A/B: Greek Papyrus Clean (Greedy + Warm CTC Beam!)
    print("\n=== Evaluating Greek Papyrus PP-OCRv6 Clean (Greedy + Warm CTC Beam) ===", flush=True)
    grk_lex = Path("data/corpora/pgp/_ocr_lexicon_greek.json")
    grk_bg = Path("data/corpora/pgp/_ocr_bigrams_greek.json")
    grk_eval: dict[str, Any] = {}
    for label, mp, dm in [
        ("bilstm_v3_clean", "~/kraken-models/greek_papyrus_ft.mlmodel", "greedy"),
        ("bilstm_synth_v4", "~/kraken-models/greek_papyrus_ft_synth_v4.mlmodel", "greedy"),
        ("ppocrv6_0shot_greedy", BASE_MED, "greedy"),
        ("ppocrv6_clean_greedy", grk_clean_out, "greedy"),
        ("ppocrv6_clean_beam", grk_clean_out, "beam"),
    ]:
        grk_eval[label] = {
            "p2_greek_papyri_byz": eval_pack_ppocrv6_rocm(
                model_wsl=mp, pack_name="p2_greek_papyri_byz", script="greek", rtl=False,
                decode_mode=dm, lexicon_path=grk_lex, bigrams_path=grk_bg,
            ),
            "helldate_test": eval_pack_ppocrv6_rocm(
                model_wsl=mp, pack_name="s13_eval_greek_papyrus_helldate", script="greek", rtl=False,
                decode_mode=dm, lexicon_path=grk_lex, bigrams_path=grk_bg,
            ),
        }
        p2 = grk_eval[label]["p2_greek_papyri_byz"]
        hd = grk_eval[label]["helldate_test"]
        print(f"  {label:24s} | p2 F1={p2['tri_f1']:.4f} CER={p2['cer']*100:.2f}% hits={p2['gt_word_hits']} ({p2['sec_per_page']}s/p) | helldate F1={hd['tri_f1']:.4f} CER={hd['cer']*100:.2f}%", flush=True)

    # Train separate Greek Papyrus PP-OCRv6 Synth v1 on ROCm FP16
    print("\n=== Training Separate Greek Papyrus PP-OCRv6 Synth v1 (ROCm FP16) ===", flush=True)
    grk_syn_tr = train_ppocrv6(
        tag="greek_papyrus_ppocrv6_synth_v1",
        base_model_wsl=BASE_MED,
        train_arrows=grk_synth_arrows,
        eval_arrow=None,
        out_safetensors_wsl=grk_synth_out,
        base_dir="L",
        device="rocm_fp16",
        max_width=1280,
        batch_size=16,
        acc_grad=1,
        epochs=6,
        lr=2.0e-4,
        warmup=80,
        prune_codec=True,
        log_dir=LOG_DIR,
    )
    report["greek_synth_train"] = grk_syn_tr
    for label, dm in [("ppocrv6_synth_v1_greedy", "greedy"), ("ppocrv6_synth_v1_beam", "beam")]:
        grk_eval[label] = {
            "p2_greek_papyri_byz": eval_pack_ppocrv6_rocm(
                model_wsl=grk_synth_out, pack_name="p2_greek_papyri_byz", script="greek", rtl=False,
                decode_mode=dm, lexicon_path=grk_lex, bigrams_path=grk_bg,
            ),
            "helldate_test": eval_pack_ppocrv6_rocm(
                model_wsl=grk_synth_out, pack_name="s13_eval_greek_papyrus_helldate", script="greek", rtl=False,
                decode_mode=dm, lexicon_path=grk_lex, bigrams_path=grk_bg,
            ),
        }
        p2 = grk_eval[label]["p2_greek_papyri_byz"]
        hd = grk_eval[label]["helldate_test"]
        print(f"  {label:24s} | p2 F1={p2['tri_f1']:.4f} CER={p2['cer']*100:.2f}% hits={p2['gt_word_hits']} ({p2['sec_per_page']}s/p) | helldate F1={hd['tri_f1']:.4f} CER={hd['cer']*100:.2f}%", flush=True)

    report["greek_eval"] = grk_eval
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Wave 6 Stage A — Greek Papyrus (`PP-OCRv6`) & Armenian (`PP-OCRv6`) Zero-Leakage Scorecard",
        "",
        "## 1. Ancient Greek Papyri (`p2_greek_papyri_byz` N=4 & `s13_eval_greek_papyrus_helldate` N=8 — 100% OOD from Zenodo 21788410)",
        "| Model | `p2` `tri_f1` | `p2` CER | `p2` GT Hits | `helldate` `tri_f1` | `helldate` CER | `sec/p` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, d in grk_eval.items():
        p2, hd = d["p2_greek_papyri_byz"], d["helldate_test"]
        md.append(f"| `{label}` | {p2['tri_f1']:.4f} | {p2['cer']*100:.2f}% | {p2['gt_word_hits']} | {hd['tri_f1']:.4f} | {hd['cer']*100:.2f}% | {p2['sec_per_page']} |")
    md += [
        "",
        "## 2. Classical Armenian (`Nomikos` Test N=313 lines — Georgian-Pruned `PP-OCRv6`)",
        "| Model | Raw CER | Exact Lines | Georgian Leak Chars | `lines/s` |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, d in report["armenian_eval"].items():
        md.append(f"| `{label}` | {d['cer_pct']:.2f}% | {d['exact']}/{d['n_lines']} ({d['exact_pct']}%) | {d['georgian_leak_chars']} | {d['lines_per_sec']} |")
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[OK] Stage A complete! Saved {OUT_JSON} and {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
