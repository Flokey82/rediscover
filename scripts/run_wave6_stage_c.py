"""Wave 6 Stage C — Tier 1D Arabic Documentary PP-OCRv6 (Clean + Synth) & Tier 2B Classical Syriac PP-OCRv6.

Runs Arabic Documentary Clean (`rocm_fp16`, 19,714 PGP×2 + RASAM + Muharaf + Agapet lines)
concurrently with Classical Syriac Clean (`cpu_bf16`, 8,781 Serto + Estrangelo + East Syriac
Alqosh 65×5 lines). Enforces Zenodo 21788410 zero-leakage reporting by scoring Arabic on BOTH
full `gold20_arabic_regional` (N=20) AND strict non-21788410 `pgp_only` (N=10), with Greedy +
Warm CTC Beam!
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
    eval_pack_ppocrv6_rocm,
    train_ppocrv6,
)

OUT_JSON = Path("data/eval/wave6_stage_c_arabic_syriac.json")
OUT_MD = Path("data/eval/wave6_stage_c_arabic_syriac.md")
LOG_DIR = Path("data/eval/wave6_logs")
BASE_MED = "~/kraken-models/pp-ocrv6-medium.safetensors"


def main() -> int:
    report: dict[str, Any] = {
        "stage": "wave6_stage_c",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    ara_clean_arrows = [
        Path("data/ft_arabic_doc_v4/pgp.arrow"),
        Path("data/ft_arabic_doc_v4/pgp.arrow"),
        Path("data/ft_arabic_doc_v4/rasam.arrow"),
        Path("data/ft_arabic_doc_v5/muharaf.arrow"),
        Path("data/ft_arabic_doc_v6_clean/s13_arabic_new.arrow"),
    ]
    ara_synth_arrows = list(ara_clean_arrows) + [
        Path("data/ft_arabic_doc_v6_synth/pgp_synth.arrow"),
        Path("data/ft_arabic_doc_v6_synth/rasam_synth.arrow"),
        Path("data/ft_arabic_doc_v6_synth_v3/agapet_synth.arrow"),
    ]
    syr_clean_arrows = [
        Path("data/ft_syriac_codex_v3/serto_estrangelo.arrow"),
        Path("data/ft_syriac_codex_v3/alqosh_east.arrow"),
        Path("data/ft_syriac_codex_v3/alqosh_east.arrow"),
        Path("data/ft_syriac_codex_v3/alqosh_east.arrow"),
        Path("data/ft_syriac_codex_v3/alqosh_east.arrow"),
        Path("data/ft_syriac_codex_v3/alqosh_east.arrow"),
    ]

    ara_clean_out = "~/kraken-models/arabic_documentary_ppocrv6_ft.safetensors"
    ara_synth_out = "~/kraken-models/arabic_documentary_ppocrv6_ft_synth_v1.safetensors"
    syr_clean_out = "~/kraken-models/syriac_codex_ppocrv6_ft.safetensors"

    print("=== Wave 6 Stage C: Launching Arabic Documentary Clean (ROCm FP16) + Syriac Clean (CPU BF16) ===", flush=True)
    with ThreadPoolExecutor(max_workers=2) as ex:
        f_ara = ex.submit(
            train_ppocrv6,
            tag="arabic_doc_ppocrv6_clean",
            base_model_wsl=BASE_MED,
            train_arrows=ara_clean_arrows,
            eval_arrow=None,
            out_safetensors_wsl=ara_clean_out,
            base_dir="R",
            device="rocm_fp16",
            max_width=1280,
            batch_size=16,
            acc_grad=2,
            epochs=4,
            lr=1.5e-4,
            warmup=120,
            prune_codec=True,
            log_dir=LOG_DIR,
        )
        f_syr = ex.submit(
            train_ppocrv6,
            tag="syriac_codex_ppocrv6_clean",
            base_model_wsl=BASE_MED,
            train_arrows=syr_clean_arrows,
            eval_arrow=None,
            out_safetensors_wsl=syr_clean_out,
            base_dir="R",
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
        ara_tr = f_ara.result()
        syr_tr = f_syr.result()

    report["arabic_clean_train"] = ara_tr
    report["syriac_clean_train"] = syr_tr
    print(f"[DONE] Arabic Clean: {ara_tr['elapsed_min']}m (best_val_acc={ara_tr['best_val_acc']})", flush=True)
    print(f"[DONE] Syriac Clean: {syr_tr['elapsed_min']}m (best_val_acc={syr_tr['best_val_acc']})", flush=True)

    # Evaluate Syriac Clean
    print("\n=== Evaluating Syriac PP-OCRv6 Clean ===", flush=True)
    syr_eval: dict[str, Any] = {}
    for label, mp in [
        ("bilstm_v3_clean", "~/kraken-models/syriac_codex_ft.mlmodel"),
        ("ppocrv6_0shot", BASE_MED),
        ("ppocrv6_clean", syr_clean_out),
    ]:
        syr_eval[label] = {
            "gold24_syriac": eval_pack_ppocrv6_rocm(model_wsl=mp, pack_name="gold24_syriac_serto_estrangelo", script="syriac", rtl=True),
            "alqosh65_east": eval_pack_ppocrv6_rocm(model_wsl=mp, pack_name="s13_eval_syriac_east_alqosh65", script="syriac", rtl=True),
        }
        g24 = syr_eval[label]["gold24_syriac"]
        aq = syr_eval[label]["alqosh65_east"]
        print(f"  {label:18s} | gold24 F1={g24['tri_f1']:.4f} CER={g24['cer']*100:.2f}% | alqosh65 F1={aq['tri_f1']:.4f} CER={aq['cer']*100:.2f}%", flush=True)
    report["syriac_eval"] = syr_eval

    # Evaluate Arabic Clean (full gold20 + strict zero-overlap pgp_only + agapet, Greedy + Beam!)
    print("\n=== Evaluating Arabic Documentary PP-OCRv6 Clean (Full + Zero-Overlap PGP-Only, Greedy + Beam) ===", flush=True)
    ara_lex = Path("data/corpora/pgp/_ocr_lexicon_arabic.json")
    ara_bg = Path("data/corpora/pgp/_ocr_bigrams_arabic.json")
    ara_eval: dict[str, Any] = {}
    for label, mp, dm in [
        ("bilstm_v6_clean", "~/kraken-models/arabic_documentary_ft.mlmodel", "greedy"),
        ("bilstm_synth_v3", "~/kraken-models/arabic_documentary_ft_synth_v3.mlmodel", "greedy"),
        ("ppocrv6_0shot_greedy", BASE_MED, "greedy"),
        ("ppocrv6_clean_greedy", ara_clean_out, "greedy"),
        ("ppocrv6_clean_beam", ara_clean_out, "beam"),
    ]:
        ara_eval[label] = {
            "gold20_full": eval_pack_ppocrv6_rocm(
                model_wsl=mp, pack_name="gold20_arabic_regional", script="arabic", rtl=True,
                decode_mode=dm, lexicon_path=ara_lex, bigrams_path=ara_bg,
            ),
            "gold10_pgp_only_ood": eval_pack_ppocrv6_rocm(
                model_wsl=mp, pack_name="gold20_arabic_regional", script="arabic", rtl=True,
                decode_mode=dm, lexicon_path=ara_lex, bigrams_path=ara_bg, subset_filter="pgp_only",
            ),
            "agapet_christian": eval_pack_ppocrv6_rocm(
                model_wsl=mp, pack_name="s13_eval_arabic_agapet", script="arabic", rtl=True,
                decode_mode=dm, lexicon_path=ara_lex, bigrams_path=ara_bg,
            ),
        }
        f20 = ara_eval[label]["gold20_full"]
        p10 = ara_eval[label]["gold10_pgp_only_ood"]
        ag = ara_eval[label]["agapet_christian"]
        print(f"  {label:22s} | full20 F1={f20['tri_f1']:.4f} skel={f20['skel_cer']*100:.2f}% | PGP-OOD10 F1={p10['tri_f1']:.4f} | agapet F1={ag['tri_f1']:.4f}", flush=True)

    # Train separate Arabic Documentary PP-OCRv6 Synth v1 on ROCm FP16
    print("\n=== Training Separate Arabic Documentary PP-OCRv6 Synth v1 (ROCm FP16) ===", flush=True)
    ara_syn_tr = train_ppocrv6(
        tag="arabic_doc_ppocrv6_synth_v1",
        base_model_wsl=BASE_MED,
        train_arrows=ara_synth_arrows,
        eval_arrow=None,
        out_safetensors_wsl=ara_synth_out,
        base_dir="R",
        device="rocm_fp16",
        max_width=1280,
        batch_size=16,
        acc_grad=2,
        epochs=4,
        lr=1.5e-4,
        warmup=120,
        prune_codec=True,
        log_dir=LOG_DIR,
    )
    report["arabic_synth_train"] = ara_syn_tr
    for label, dm in [("ppocrv6_synth_v1_greedy", "greedy"), ("ppocrv6_synth_v1_beam", "beam")]:
        ara_eval[label] = {
            "gold20_full": eval_pack_ppocrv6_rocm(
                model_wsl=ara_synth_out, pack_name="gold20_arabic_regional", script="arabic", rtl=True,
                decode_mode=dm, lexicon_path=ara_lex, bigrams_path=ara_bg,
            ),
            "gold10_pgp_only_ood": eval_pack_ppocrv6_rocm(
                model_wsl=ara_synth_out, pack_name="gold20_arabic_regional", script="arabic", rtl=True,
                decode_mode=dm, lexicon_path=ara_lex, bigrams_path=ara_bg, subset_filter="pgp_only",
            ),
            "agapet_christian": eval_pack_ppocrv6_rocm(
                model_wsl=ara_synth_out, pack_name="s13_eval_arabic_agapet", script="arabic", rtl=True,
                decode_mode=dm, lexicon_path=ara_lex, bigrams_path=ara_bg,
            ),
        }
        f20 = ara_eval[label]["gold20_full"]
        p10 = ara_eval[label]["gold10_pgp_only_ood"]
        ag = ara_eval[label]["agapet_christian"]
        print(f"  {label:22s} | full20 F1={f20['tri_f1']:.4f} skel={f20['skel_cer']*100:.2f}% | PGP-OOD10 F1={p10['tri_f1']:.4f} | agapet F1={ag['tri_f1']:.4f}", flush=True)

    report["arabic_eval"] = ara_eval
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Wave 6 Stage C — Arabic Documentary (`PP-OCRv6`) & Classical Syriac (`PP-OCRv6`) Scorecard",
        "",
        "## 1. Arabic Documentary (`gold20_arabic_regional` Full N=20, Strict Zero-Overlap `PGP-Only` N=10, & `Agapet` N=12)",
        "| Model | Full20 `tri_f1` | Full20 `skel_CER` | **PGP-OOD10 `tri_f1`** | `Agapet` `tri_f1` | `sec/p` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, d in ara_eval.items():
        f20, p10, ag = d["gold20_full"], d["gold10_pgp_only_ood"], d["agapet_christian"]
        md.append(f"| `{label}` | {f20['tri_f1']:.4f} | {f20['skel_cer']*100:.2f}% | **{p10['tri_f1']:.4f}** | {ag['tri_f1']:.4f} | {f20['sec_per_page']} |")

    md += [
        "",
        "## 2. Classical Syriac (`gold24_syriac_serto_estrangelo` N=24 & East Syriac `alqosh65` N=2)",
        "| Model | `gold24` `tri_f1` | `gold24` CER | `alqosh65` `tri_f1` | `alqosh65` CER | `sec/p` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, d in syr_eval.items():
        g24, aq = d["gold24_syriac"], d["alqosh65_east"]
        md.append(f"| `{label}` | {g24['tri_f1']:.4f} | {g24['cer']*100:.2f}% | {aq['tri_f1']:.4f} | {aq['cer']*100:.2f}% | {g24['sec_per_page']} |")
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n[OK] Stage C complete! Saved {OUT_JSON} and {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
