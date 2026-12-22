"""Wave 6 Stage B — Tier 1B Cairo Genizah Hebrew PP-OCRv6 (Clean + Synth) & Tier 1C Commercial-Safe Apache-2.0 Hebrew CC0.

Runs Cairo Genizah Clean (`rocm_fp16`, 20,899 PGP lines) concurrently with Commercial-Safe
`hebrew_print_apache_ppocrv6_ft` (`cpu_bf16`, 8,000 CC0-1.0 HeOCR Vilna/PBY/Tanakh/Dolitzky lines —
100% Apache-2.0 + CC0-1.0, zero BiblIA NC data!). Evaluates zero-leakage A/B including `.safetensors`
CTC Beam on `gold20_genizah_hebrew` + `genizah_heldout` + `tricky_gauntlet`, plus frozen volume-disjoint
`HeOCR CC0` test lines (`N=300`) & zero-shot `gold19_hebrew_biblia_codex`, then trains separate
`hebrew_genizah_ppocrv6_ft_synth_v1` (`25.3%` Phase 5.3e synth).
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

OUT_JSON = Path("data/eval/wave6_stage_b_hebrew.json")
OUT_MD = Path("data/eval/wave6_stage_b_hebrew.md")
LOG_DIR = Path("data/eval/wave6_logs")
BASE_MED = "~/kraken-models/pp-ocrv6-medium.safetensors"


def main() -> int:
    report: dict[str, Any] = {
        "stage": "wave6_stage_b",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    gen_clean_arrows = [
        Path("data/ft_genizah_v4/v3.arrow"),
        Path("data/ft_genizah_v4/v4_new.arrow"),
    ]
    gen_synth_arrows = list(gen_clean_arrows) + [
        Path("data/ft_genizah_v6_synth/synth_v2.arrow"),
    ]
    cc0_train = Path("data/ft_hebrew_apache_cc0_v1/hebrew_cc0_train.arrow")
    cc0_val = Path("data/ft_hebrew_apache_cc0_v1/hebrew_cc0_val.arrow")
    cc0_test_dir = Path("data/ft_hebrew_apache_cc0_v1/test_lines")

    gen_clean_out = "~/kraken-models/hebrew_genizah_ppocrv6_ft.safetensors"
    gen_synth_out = "~/kraken-models/hebrew_genizah_ppocrv6_ft_synth_v1.safetensors"
    cc0_out = "~/kraken-models/hebrew_print_apache_ppocrv6_ft.safetensors"

    print("=== Wave 6 Stage B: Launching Genizah Clean (ROCm FP16) + Commercial-Safe Apache-2.0 Hebrew CC0 (CPU BF16) ===", flush=True)
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_gen = ex.submit(
            train_ppocrv6,
            tag="hebrew_genizah_ppocrv6_clean",
            base_model_wsl=BASE_MED,
            train_arrows=gen_clean_arrows,
            eval_arrow=None,
            out_safetensors_wsl=gen_clean_out,
            base_dir="R",
            device="rocm_fp16",
            max_width=1024,
            batch_size=16,
            acc_grad=2,
            epochs=4,
            lr=1.5e-4,
            warmup=120,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        f_cc0 = ex.submit(
            train_ppocrv6,
            tag="hebrew_print_apache_ppocrv6_clean",
            base_model_wsl=BASE_MED,
            train_arrows=[cc0_train],
            eval_arrow=cc0_val,
            out_safetensors_wsl=cc0_out,
            base_dir="R",
            device="cpu_bf16",
            max_width=1024,
            batch_size=8,
            acc_grad=2,
            epochs=4,
            lr=2.0e-4,
            warmup=80,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        gen_tr = f_gen.result()
        cc0_tr = f_cc0.result()

    report["genizah_clean_train"] = gen_tr
    report["hebrew_apache_cc0_train"] = cc0_tr
    print(f"[DONE] Genizah Clean: {gen_tr['elapsed_min']}m (best_val_acc={gen_tr['best_val_acc']})", flush=True)
    print(f"[DONE] Hebrew Apache CC0: {cc0_tr['elapsed_min']}m (best_val_acc={cc0_tr['best_val_acc']})", flush=True)

    # Evaluate Commercial-Safe Hebrew Apache-2.0 CC0 (volume-disjoint test + zero-shot BiblIA codex)
    print("\n=== Evaluating Commercial-Safe Apache-2.0 Hebrew Print/Historical (CC0-1.0) ===", flush=True)
    report["hebrew_apache_eval"] = {
        "zero_shot_ppocrv6_cc0_lines": eval_lines_ppocrv6_rocm(model_wsl=BASE_MED, lines_dir=cc0_test_dir, rtl=True, max_lines=300),
        "bilstm_biblia_cc0_lines": eval_lines_ppocrv6_rocm(model_wsl="~/kraken-models/hebrew_codex_biblia_ft.mlmodel", lines_dir=cc0_test_dir, rtl=True, max_lines=300),
        "ppocrv6_apache_cc0_lines": eval_lines_ppocrv6_rocm(model_wsl=cc0_out, lines_dir=cc0_test_dir, rtl=True, max_lines=300),
        "ppocrv6_apache_zeroshot_biblia19": eval_pack_ppocrv6_rocm(model_wsl=cc0_out, pack_name="gold19_hebrew_biblia_codex", script="hebrew", rtl=True),
        "ppocrv6_0shot_biblia19": eval_pack_ppocrv6_rocm(model_wsl=BASE_MED, pack_name="gold19_hebrew_biblia_codex", script="hebrew", rtl=True),
    }
    print("Hebrew Apache eval:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_item"} for k, v in report["hebrew_apache_eval"].items()}, indent=2), flush=True)

    # Evaluate Genizah Clean (Greedy + Warm CTC Beam) on gold20 + genizah_heldout + tricky_gauntlet
    print("\n=== Evaluating Genizah PP-OCRv6 Clean (Greedy + Warm CTC Beam) ===", flush=True)
    heb_lex = Path("data/corpora/pgp/_ocr_lexicon_hebrew.json")
    heb_bg = Path("data/corpora/pgp/_ocr_bigrams_hebrew.json")
    gen_eval: dict[str, Any] = {}
    for label, mp, dm in [
        ("bilstm_v4_clean", "~/kraken-models/hebrew_genizah_ft.mlmodel", "greedy"),
        ("ppocrv6_0shot_greedy", BASE_MED, "greedy"),
        ("ppocrv6_0shot_beam", BASE_MED, "beam"),
        ("ppocrv6_clean_greedy", gen_clean_out, "greedy"),
        ("ppocrv6_clean_beam", gen_clean_out, "beam"),
    ]:
        gen_eval[label] = {
            "gold20_genizah": eval_pack_ppocrv6_rocm(
                model_wsl=mp, pack_name="gold20_genizah_hebrew", script="hebrew", rtl=True,
                decode_mode=dm, lexicon_path=heb_lex, bigrams_path=heb_bg,
            ),
            "genizah_heldout": eval_pack_ppocrv6_rocm(
                model_wsl=mp, pack_name="genizah_heldout", script="hebrew", rtl=True,
                decode_mode=dm, lexicon_path=heb_lex, bigrams_path=heb_bg,
            ),
            "tricky_gauntlet": eval_pack_ppocrv6_rocm(
                model_wsl=mp, pack_name="tricky_gauntlet", script="hebrew", rtl=True,
                decode_mode=dm, lexicon_path=heb_lex, bigrams_path=heb_bg,
            ),
        }
        g20 = gen_eval[label]["gold20_genizah"]
        gh = gen_eval[label]["genizah_heldout"]
        tg = gen_eval[label]["tricky_gauntlet"]
        print(f"  {label:22s} | gold20 F1={g20['tri_f1']:.4f} skel={g20['skel_cer']*100:.2f}% hits={g20['gt_word_hits']} | held={gh['tri_f1']:.4f} | tricky={tg['tri_f1']:.4f}", flush=True)

    # Train Separate Genizah PP-OCRv6 Synth v1 on ROCm FP16
    print("\n=== Training Separate Genizah PP-OCRv6 Synth v1 (ROCm FP16) ===", flush=True)
    gen_syn_tr = train_ppocrv6(
        tag="hebrew_genizah_ppocrv6_synth_v1",
        base_model_wsl=BASE_MED,
        train_arrows=gen_synth_arrows,
        eval_arrow=None,
        out_safetensors_wsl=gen_synth_out,
        base_dir="R",
        device="rocm_fp16",
        max_width=1024,
        batch_size=16,
        acc_grad=2,
        epochs=4,
        lr=1.5e-4,
        warmup=120,
        prune_codec=True,
        log_dir=LOG_DIR,
    )
    report["genizah_synth_train"] = gen_syn_tr
    for label, dm in [("ppocrv6_synth_v1_greedy", "greedy"), ("ppocrv6_synth_v1_beam", "beam")]:
        gen_eval[label] = {
            "gold20_genizah": eval_pack_ppocrv6_rocm(
                model_wsl=gen_synth_out, pack_name="gold20_genizah_hebrew", script="hebrew", rtl=True,
                decode_mode=dm, lexicon_path=heb_lex, bigrams_path=heb_bg,
            ),
            "genizah_heldout": eval_pack_ppocrv6_rocm(
                model_wsl=gen_synth_out, pack_name="genizah_heldout", script="hebrew", rtl=True,
                decode_mode=dm, lexicon_path=heb_lex, bigrams_path=heb_bg,
            ),
            "tricky_gauntlet": eval_pack_ppocrv6_rocm(
                model_wsl=gen_synth_out, pack_name="tricky_gauntlet", script="hebrew", rtl=True,
                decode_mode=dm, lexicon_path=heb_lex, bigrams_path=heb_bg,
            ),
        }
        g20 = gen_eval[label]["gold20_genizah"]
        gh = gen_eval[label]["genizah_heldout"]
        tg = gen_eval[label]["tricky_gauntlet"]
        print(f"  {label:22s} | gold20 F1={g20['tri_f1']:.4f} skel={g20['skel_cer']*100:.2f}% hits={g20['gt_word_hits']} | held={gh['tri_f1']:.4f} | tricky={tg['tri_f1']:.4f}", flush=True)

    report["genizah_eval"] = gen_eval
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Wave 6 Stage B — Cairo Genizah (`PP-OCRv6`) & Commercial-Safe Apache-2.0 Hebrew CC0 Scorecard",
        "",
        "## 1. Cairo Genizah Hebrew / Judaeo-Arabic (`gold20_genizah_hebrew` N=20, `genizah_heldout` N=6, `tricky_gauntlet` N=20)",
        "| Model | `gold20` `tri_f1` | `gold20` `skel_CER` | `gold20` GT Hits | `heldout` `tri_f1` | `tricky` `tri_f1` | `sec/p` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, d in gen_eval.items():
        g20, gh, tg = d["gold20_genizah"], d["genizah_heldout"], d["tricky_gauntlet"]
        md.append(f"| `{label}` | {g20['tri_f1']:.4f} | {g20['skel_cer']*100:.2f}% | {g20['gt_word_hits']} | {gh['tri_f1']:.4f} | {tg['tri_f1']:.4f} | {g20['sec_per_page']} |")

    md += [
        "",
        "## 2. Commercial-Safe Apache-2.0 Historical Hebrew (`HeOCR CC0-1.0` Volume-Disjoint Test N=300 & Zero-Shot `gold19_biblia`)",
        "| Eval Metric | Value |",
        "|---|---|",
    ]
    ae = report["hebrew_apache_eval"]
    md.append(f"| `zero_shot_ppocrv6` on CC0 test lines (N=300) | CER **{ae['zero_shot_ppocrv6_cc0_lines']['cer_pct']:.2f}%** (exact {ae['zero_shot_ppocrv6_cc0_lines']['exact']}/{ae['zero_shot_ppocrv6_cc0_lines']['n_lines']}) |")
    md.append(f"| `bilstm_biblia_ft` on CC0 test lines (N=300) | CER **{ae['bilstm_biblia_cc0_lines']['cer_pct']:.2f}%** (exact {ae['bilstm_biblia_cc0_lines']['exact']}/{ae['bilstm_biblia_cc0_lines']['n_lines']}) |")
    md.append(f"| **`hebrew_print_apache_ppocrv6_ft`** on CC0 test lines (N=300) | CER **{ae['ppocrv6_apache_cc0_lines']['cer_pct']:.2f}%** (exact {ae['ppocrv6_apache_cc0_lines']['exact']}/{ae['ppocrv6_apache_cc0_lines']['n_lines']}) |")
    md.append(f"| `ppocrv6_0shot` on `gold19_hebrew_biblia_codex` | `tri_f1={ae['ppocrv6_0shot_biblia19']['tri_f1']:.4f}`, `skel_CER={ae['ppocrv6_0shot_biblia19']['skel_cer']*100:.2f}%` |")
    md.append(f"| `hebrew_print_apache_ppocrv6_ft` zero-shot on `gold19_biblia` | `tri_f1={ae['ppocrv6_apache_zeroshot_biblia19']['tri_f1']:.4f}`, `skel_CER={ae['ppocrv6_apache_zeroshot_biblia19']['skel_cer']*100:.2f}%` |")
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[OK] Stage B complete! Saved {OUT_JSON} and {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
