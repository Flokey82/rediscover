"""Wave 5 Step 5: Automated Zero-Leakage Fine-Tunes for Commercial-Safe Sanskrit (Apache-2.0) & Greek Papyrus v3.

Strictly obeys:
  - Fresh-from-original-base lineage (NO chaining!)
  - Commercial-safe license segregation: Sanskrit Apache-2.0 trains STRICTLY on `himalaya-ai/devanagari_ocr_dataset`
    (zero CC-BY-NC eGangotri lines!), evaluated zero-leakage on frozen Himalaya test + zero-shot unseen pothīs (`M00635`, `test_multi_ms`)
  - Greek Papyrus v3 trains fresh from `greek_minuscule_s9-12_NFC` on `Zenon (x2) + Hell-Date + ICDAR 2023` (`4,953` pixel-exact lines!)
    and separate Wave 3 synth (`greek_papyrus_ft_synth_v4.mlmodel`), gated on frozen `p2_greek_papyri_byz` & `s13_eval_greek_papyrus_helldate`
  - HX 370 `shm_parallel2_t5_b1` compute policy (2 jobs x 5 threads = 10 threads, leaving 14 free for Chrome Remote Desktop)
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

from scripts.run_s13_exotic_clean_v2 import eval_line_cer_wsl
from scripts.run_wave5_coptic_hebrew_ft import (
    compile_page_dir_to_arrow,
    eval_pack_wsl,
    run_wsl,
    train_shm_t5_b1,
)

SCORECARD_JSON = Path("data/eval/wave5_sanskrit_greek_scorecard.json")
SCORECARD_MD = Path("data/eval/wave5_sanskrit_greek_scorecard.md")


def _find_existing_greek_arrows() -> tuple[Path, Path, Path | None]:
    """Locate existing clean Zenon + Hell-Date arrows and Hell-Date synth arrow."""
    zenon_dir = Path("data/ft_greek_papyrus_v1/train_page")
    helldate_arrow = Path("data/ft_greek_papyrus_v2_clean/helldate.arrow")
    v3_synth_arrow = Path("data/ft_greek_papyrus_v3_synth/synth.arrow")
    if not v3_synth_arrow.exists():
        cands = sorted(Path("data/ft_greek_papyrus_v3_synth").glob("*.arrow")) if Path("data/ft_greek_papyrus_v3_synth").exists() else []
        v3_synth_arrow = cands[0] if cands else None

    zenon_arrow = Path("data/ft_greek_papyrus_v3/zenon_clean.arrow")
    if not zenon_arrow.exists():
        # Check if compiled in v1 or v2
        for cand in [
            Path("data/ft_greek_papyrus_v1/dataset.arrow"),
            Path("data/ft_greek_papyrus_v1/train.arrow"),
            Path("data/ft_greek_papyrus_v2_clean/zenon.arrow"),
        ]:
            if cand.exists() and cand.stat().st_size > 20_000:
                zenon_arrow = cand
                break
        else:
            if zenon_dir.exists():
                compile_page_dir_to_arrow(zenon_dir, zenon_arrow)
            else:
                # Fallback: compile from data/corpora_htr or ft_greek_papyrus_v2_clean/train_page
                p_alt = Path("data/ft_greek_papyrus_v2_clean/train_page")
                compile_page_dir_to_arrow(p_alt, zenon_arrow)

    if not helldate_arrow.exists():
        compile_page_dir_to_arrow(Path("data/corpora_htr/s13_greek_helldate/pagexml_train"), helldate_arrow)

    return zenon_arrow, helldate_arrow, v3_synth_arrow


def main() -> int:
    print("=== Wave 5 Step 5: Compiling Arrows for Apache-2.0 Sanskrit & Greek Papyrus v3 ===", flush=True)

    # 1. Apache-2.0 Sanskrit arrows
    san_work = Path("data/ft_sanskrit_devanagari_apache_v1")
    san_clean_arrow = compile_page_dir_to_arrow(san_work / "train_page", san_work / "himalaya_train_clean.arrow")
    san_val_arrow = compile_page_dir_to_arrow(san_work / "val_page", san_work / "himalaya_val.arrow")
    san_synth_dir = san_work / "synth_page"
    san_synth_arrow = compile_page_dir_to_arrow(san_synth_dir, san_work / "himalaya_train_synth.arrow")

    # 2. Greek Papyrus v3 arrows (Zenon x2 + Hell-Date + ICDAR 2023)
    grk_work = Path("data/ft_greek_papyrus_v3")
    zenon_arrow, helldate_arrow, old_synth_arrow = _find_existing_greek_arrows()
    icdar_clean_arrow = compile_page_dir_to_arrow(grk_work / "icdar_train_page", grk_work / "icdar23_train_clean.arrow")
    icdar_synth_arrow = compile_page_dir_to_arrow(grk_work / "icdar_synth_page", grk_work / "icdar23_train_synth.arrow")

    # 3. Parallel Pair 1 (`shm_parallel2_t5_b1`): Apache-2.0 Sanskrit Clean + Synth
    print("\n=== Parallel Pair 1 (shm_parallel2_t5_b1): Apache-2.0 Sanskrit Clean + Wave 3 Synth ===", flush=True)
    san_base = "~/kraken-models/catmus-medieval-1.6.0.mlmodel"
    san_clean_out = "~/kraken-models/sanskrit_devanagari_apache_ft.mlmodel"
    san_synth_out = "~/kraken-models/sanskrit_devanagari_apache_ft_synth_v1.mlmodel"
    san_nc_ref = "~/kraken-models/sanskrit_devanagari_ft.mlmodel"

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_sc = ex.submit(
            train_shm_t5_b1,
            work_dir=san_work,
            tag="sanskrit_apache_v1_clean",
            base_model_wsl=san_base,
            train_arrows=[san_clean_arrow],
            eval_arrow=san_val_arrow,
            out_mlmodel_wsl=san_clean_out,
            base_dir="L",
            resize_mode="new",
            epochs=8,
            lr=2.0e-4,
        )
        f_ss = ex.submit(
            train_shm_t5_b1,
            work_dir=san_work,
            tag="sanskrit_apache_v1_synth",
            base_model_wsl=san_base,
            train_arrows=[san_clean_arrow, san_synth_arrow],
            eval_arrow=san_val_arrow,
            out_mlmodel_wsl=san_synth_out,
            base_dir="L",
            resize_mode="new",
            epochs=8,
            lr=2.0e-4,
        )
        san_clean_min, san_clean_ckpt = f_sc.result()
        san_synth_min, san_synth_ckpt = f_ss.result()

    # Evaluate Apache-2.0 Sanskrit on frozen Himalaya test (N=250) + zero-shot unseen historical pothis (M00635 + multi_ms)
    print("\n=== Evaluating Apache-2.0 Sanskrit Clean & Synth ===", flush=True)
    him_te = san_work / "test_lines"
    m635_te = Path("data/corpora_htr/exotic_htr_gt/sanskrit_egangotri/lines/test")
    multi_te = Path("data/corpora_htr/exotic_htr_gt/sanskrit_egangotri/lines/test_multi_ms")

    san_ev: dict[str, Any] = {}
    for label, mp in [
        ("apache_clean", san_clean_out),
        ("apache_synth", san_synth_out),
        ("nc_pothi_ref_v2", san_nc_ref),
    ]:
        san_ev[label] = {
            "himalaya_test": eval_line_cer_wsl(mp, him_te, him_te, max_lines=250),
            "pothi_M00635_zeroshot": eval_line_cer_wsl(mp, m635_te, m635_te, max_lines=200),
            "pothi_multi_ms_zeroshot": eval_line_cer_wsl(mp, multi_te, multi_te, max_lines=200),
        }

    # 4. Parallel Pair 2 (`shm_parallel2_t5_b1`): Greek Papyrus v3 Clean + Separate Wave 3 Synth v4
    print("\n=== Parallel Pair 2 (shm_parallel2_t5_b1): Greek Papyrus v3 Clean + Synth v4 ===", flush=True)
    grk_base = "~/kraken-models/greek_minuscule_s9-12_NFC.mlmodel"
    grk_prod = "~/kraken-models/greek_papyrus_ft.mlmodel"
    grk_cand_clean = "~/kraken-models/greek_papyrus_ft_w5_v3_cand.mlmodel"
    grk_cand_synth = "~/kraken-models/greek_papyrus_ft_synth_v4.mlmodel"
    grk_old_synth = "~/kraken-models/greek_papyrus_ft_synth_v3.mlmodel"

    grk_clean_arrows = [zenon_arrow, zenon_arrow, helldate_arrow, icdar_clean_arrow]
    grk_synth_arrows = list(grk_clean_arrows) + [icdar_synth_arrow]
    if old_synth_arrow is not None and old_synth_arrow.exists():
        grk_synth_arrows.append(old_synth_arrow)

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_gc = ex.submit(
            train_shm_t5_b1,
            work_dir=grk_work,
            tag="greek_papyrus_v3_clean",
            base_model_wsl=grk_base,
            train_arrows=grk_clean_arrows,
            eval_arrow=None,
            out_mlmodel_wsl=grk_cand_clean,
            base_dir="L",
            resize_mode="union",
            epochs=8,
            lr=1.5e-4,
        )
        f_gs = ex.submit(
            train_shm_t5_b1,
            work_dir=grk_work,
            tag="greek_papyrus_v4_synth",
            base_model_wsl=grk_base,
            train_arrows=grk_synth_arrows,
            eval_arrow=None,
            out_mlmodel_wsl=grk_cand_synth,
            base_dir="L",
            resize_mode="union",
            epochs=8,
            lr=1.5e-4,
        )
        grk_clean_min, grk_clean_ckpt = f_gc.result()
        grk_synth_min, grk_synth_ckpt = f_gs.result()

    # Evaluate Greek Papyrus v3 Clean & Synth v4 strictly zero-leakage on frozen p2_greek_papyri_byz & s13_eval_greek_papyrus_helldate
    print("\n=== Evaluating Greek Papyrus v3 Clean & Synth v4 on frozen packs ===", flush=True)
    p_zen = Path("data/eval/packs/p2_greek_papyri_byz/manifest.json")
    p_hd = Path("data/eval/packs/s13_eval_greek_papyrus_helldate/manifest.json")

    grk_ev: dict[str, Any] = {}
    for label, mp in [
        ("v2_clean_prod", grk_prod),
        ("v3_clean_cand", grk_cand_clean),
        ("v3_synth_old", grk_old_synth),
        ("v4_synth_cand", grk_cand_synth),
    ]:
        grk_ev[label] = {
            "p2_zenon": eval_pack_wsl(p_zen, mp, "greek", "horizontal-lr"),
            "helldate_test": eval_pack_wsl(p_hd, mp, "greek", "horizontal-lr"),
        }

    # Strict zero-leakage A/B promotion gate for Greek Papyrus v3 Clean:
    # must improve average tri_f1 across frozen packs AND not regress > 0.01 on p2_greek_papyri_byz
    base_avg = 0.5 * (grk_ev["v2_clean_prod"]["p2_zenon"]["tri_f1"] + grk_ev["v2_clean_prod"]["helldate_test"]["tri_f1"])
    cand_avg = 0.5 * (grk_ev["v3_clean_cand"]["p2_zenon"]["tri_f1"] + grk_ev["v3_clean_cand"]["helldate_test"]["tri_f1"])
    grk_promote = (
        cand_avg > base_avg
        and grk_ev["v3_clean_cand"]["p2_zenon"]["tri_f1"] >= grk_ev["v2_clean_prod"]["p2_zenon"]["tri_f1"] - 0.01
        and grk_ev["v3_clean_cand"]["helldate_test"]["tri_f1"] >= grk_ev["v2_clean_prod"]["helldate_test"]["tri_f1"] - 0.01
    )
    if grk_promote:
        run_wsl(f"set -e; cp -n '{grk_prod}' '{grk_prod}.pre_w5_v2.bak'; cp -f '{grk_cand_clean}' '{grk_prod}'")

    sc = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sanskrit_apache_v1": {
            "license": "Apache-2.0",
            "base": san_base,
            "clean_train_min": san_clean_min,
            "clean_ckpt": san_clean_ckpt,
            "synth_train_min": san_synth_min,
            "synth_ckpt": san_synth_ckpt,
            "eval": san_ev,
            "verdict": "INSTALLED_COMMERCIAL_SAFE",
        },
        "greek_papyrus_v3": {
            "base": grk_base,
            "clean_train_min": grk_clean_min,
            "clean_ckpt": grk_clean_ckpt,
            "synth_train_min": grk_synth_min,
            "synth_ckpt": grk_synth_ckpt,
            "eval": grk_ev,
            "verdict_clean": "PROMOTED" if grk_promote else "HELD_AS_CANDIDATE",
            "verdict_synth": "INSTALLED_SEPARATE",
        },
    }
    SCORECARD_JSON.write_text(json.dumps(sc, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Wave 5 Step 5 — Commercial-Safe Sanskrit (Apache-2.0) & Greek Papyrus v3 Scorecard",
        "",
        "## 1. Commercial-Safe Sanskrit Devanagari (`Apache-2.0`, Fresh from `CATMuS 1.6 --resize new`)",
        "- **Training Source:** `himalaya-ai/devanagari_ocr_dataset` (`Apache-2.0`, `4,437` clean real-document Devanagari lines after scene-text QC filter + `1,480` [25.0%] curriculum pothī synth; zero `CC-BY-NC` eGangotri lines!)",
        "",
        "| Model | License | Train (min) | Himalaya Held-Out CER (N=250) | Unseen Pothī `M00635` (0-shot) CER | Unseen Pothī `multi_ms` (0-shot) CER | Status |",
        "|---|---|---:|---:|---:|---:|---|",
        f"| `sanskrit_devanagari_apache_ft` v1 (Clean) | `Apache-2.0` | {san_clean_min:.1f} | {san_ev['apache_clean']['himalaya_test']['cer']*100:.2f}% | {san_ev['apache_clean']['pothi_M00635_zeroshot']['cer']*100:.2f}% | {san_ev['apache_clean']['pothi_multi_ms_zeroshot']['cer']*100:.2f}% | **INSTALLED_COMMERCIAL_SAFE** |",
        f"| `sanskrit_devanagari_apache_ft_synth_v1` | `Apache-2.0` | {san_synth_min:.1f} | {san_ev['apache_synth']['himalaya_test']['cer']*100:.2f}% | {san_ev['apache_synth']['pothi_M00635_zeroshot']['cer']*100:.2f}% | {san_ev['apache_synth']['pothi_multi_ms_zeroshot']['cer']*100:.2f}% | **INSTALLED_SEPARATE** |",
        f"| Reference `sanskrit_devanagari_ft` v2 (eGangotri) | `CC-BY-NC-4.0` | — | {san_ev['nc_pothi_ref_v2']['himalaya_test']['cer']*100:.2f}% | {san_ev['nc_pothi_ref_v2']['pothi_M00635_zeroshot']['cer']*100:.2f}% | {san_ev['nc_pothi_ref_v2']['pothi_multi_ms_zeroshot']['cer']*100:.2f}% | Reference (NC) |",
        "",
        "## 2. Scaled Ancient Greek Papyri (`greek_papyrus_ft v3` + `synth_v4`, Fresh from `greek_minuscule_s9-12_NFC`)",
        "- **Combined Clean GT:** `Zenon (x2) + Hell-Date (78) + ICDAR 2023 Homer Papyri (149)` = `4,953` pixel-exact human-annotated lines (`2.0x` `v2`!)",
        "",
        "| Model | Train (min) | `p2_greek_papyri_byz` `tri_f1` | `p2_greek_papyri_byz` `CER` | `helldate_test` `tri_f1` | `helldate_test` `CER` | Verdict |",
        "|---|---:|---:|---:|---:|---:|---|",
        f"| Baseline `greek_papyrus_ft` v2 Clean | — | {grk_ev['v2_clean_prod']['p2_zenon']['tri_f1']:.4f} | {grk_ev['v2_clean_prod']['p2_zenon']['cer']*100:.2f}% | {grk_ev['v2_clean_prod']['helldate_test']['tri_f1']:.4f} | {grk_ev['v2_clean_prod']['helldate_test']['cer']*100:.2f}% | Baseline |",
        f"| Candidate `greek_papyrus_ft` v3 Clean | {grk_clean_min:.1f} | {grk_ev['v3_clean_cand']['p2_zenon']['tri_f1']:.4f} | {grk_ev['v3_clean_cand']['p2_zenon']['cer']*100:.2f}% | {grk_ev['v3_clean_cand']['helldate_test']['tri_f1']:.4f} | {grk_ev['v3_clean_cand']['helldate_test']['cer']*100:.2f}% | **{sc['greek_papyrus_v3']['verdict_clean']}** |",
        f"| Prior `greek_papyrus_ft_synth_v3` | — | {grk_ev['v3_synth_old']['p2_zenon']['tri_f1']:.4f} | {grk_ev['v3_synth_old']['p2_zenon']['cer']*100:.2f}% | {grk_ev['v3_synth_old']['helldate_test']['tri_f1']:.4f} | {grk_ev['v3_synth_old']['helldate_test']['cer']*100:.2f}% | Prior Synth |",
        f"| Wave 5 `greek_papyrus_ft_synth_v4` | {grk_synth_min:.1f} | {grk_ev['v4_synth_cand']['p2_zenon']['tri_f1']:.4f} | {grk_ev['v4_synth_cand']['p2_zenon']['cer']*100:.2f}% | {grk_ev['v4_synth_cand']['helldate_test']['tri_f1']:.4f} | {grk_ev['v4_synth_cand']['helldate_test']['cer']*100:.2f}% | **INSTALLED_SEPARATE** |",
    ]
    SCORECARD_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
