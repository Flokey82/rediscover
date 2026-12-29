#!/usr/bin/env python3
"""Stage-2 Diplomatic Polish for German Kanzlei Synth v2 (RTX 5060 Ti CUDA, ~14 min).

Tests the Two-Stage Transfer hypothesis discovered from `kanzlei_comm_synth_v2_ab`:
  - Stage 1 (`synth_v2_cand`, already trained fresh from `pp-ocrv6-medium` with 3,242 real
    1524-1575 Upper German Bullinger letters) slashed `Ludwig V. rubric_glossary` CER from
    `7.19% -> 2.99%` and `Bullinger DE OOD` from `32.87% -> 13.02%`, proving its visual
    encoder learned strong 16th-century lettershapes — BUT Bullinger's modernized critical-
    edition labels (`Vnd vff -> und uff`, `bulluer -> bullver`, `j -> 1`, lowercase/commas)
    drifted the decoder off diplomatic conventions and regressed `Bozen` (`6.50% -> 7.38%`).
  - Stage 2 (`synth_v2_diplomatic_cand`) warm-starts from Stage 1 and runs 2 low-LR epochs
    (`lr=1.0e-4`, `bf16-mixed`, `B=24`) strictly on 100% DIPLOMATIC data (`s13_kanzlei_norm`
    + `dresden` + `rubric_apothecary_2600` + `arcless_u_short_r_1200`, ZERO Bullinger labels)
    to snap the decoder back to pure diplomatic output + apothecary symbols (`℞ ʒ ℥`) while
    retaining the Stage-1 16th-century visual encoder gains!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_external_ood_gauntlet import WORK_DIR, _eval_line_benchmarks_cuda
from run_kanzlei_comm_synth_v1_upgrade import eval_ludwig_detailed_cuda
from wave6_ppocrv6_engine import eval_pack_ppocrv6_rocm, train_ppocrv6

OV_DIR = ROOT / "data/ft_overnight_20261226"
V2_DIR = ROOT / "data/ft_kanzlei_comm_v2"
SYNTH_V1_ARROW = ROOT / "data/ft_kanzlei_rubric_apothecary_2600/kanzlei_rubric_apothecary_synth.arrow"
SYNTH_V2_ARROW = V2_DIR / "kanzlei_arcless_u_short_r_synth.arrow"
BULL_OOD_ITEMS = ROOT / "data/eval/bullinger_16c_de_ood/items.json"
LUDWIG_ITEMS = ROOT / "data/eval/ludwig_v_medizin_qc/gold_ood_lines/items.json"

OUT_DIR = ROOT / "data/eval/kanzlei_comm_synth_v2_diplomatic_ab"
LOG_DIR = OUT_DIR / "logs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

PREV_V1 = "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_synth_v1.safetensors"
STAGE1_V2 = "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_synth_v2_cand.safetensors"
STAGE2_DIP = "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_synth_v2_diplomatic_cand.safetensors"
SEG_MODEL = "~/kraken-models/blla_wave10_commercial.mlmodel"


def main() -> int:
    t0 = time.time()
    render_only = "--render-only" in sys.argv
    if render_only:
        report = json.loads((OUT_DIR / "ab_scorecard.json").read_text(encoding="utf-8"))
        tr = report["train"]
        ev_lines = report["line_ood"]
        ev_packs = report["frozen_packs"]
        lud_dip = report["ludwig_v2_dip"]
        prev_rep = report["prev_v1_v2_raw"]
    else:
        bozen_items = json.loads((WORK_DIR / "read2016_bozen_habsburg/items.json").read_text(encoding="utf-8"))
        bull_ood_items = json.loads(BULL_OOD_ITEMS.read_text(encoding="utf-8"))
        ludwig_items = json.loads(LUDWIG_ITEMS.read_text(encoding="utf-8"))

        print("=== [1/3] Stage-2 Diplomatic Polish from synth_v2_cand (2 epochs, lr=1e-4, 100% diplomatic) ===", flush=True)
        tr = train_ppocrv6(
            tag="kanzlei_comm_synth_v2_diplomatic",
            base_model_wsl=STAGE1_V2,
            train_arrows=[
                OV_DIR / "s13_kanzlei_norm.arrow",
                ROOT / "data/ft_german_kurrent_v2/dresden.arrow",
                SYNTH_V1_ARROW,
                SYNTH_V2_ARROW,
            ],
            eval_arrow=None,
            out_safetensors_wsl=STAGE2_DIP,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=2,
            lr=1.0e-4,
            warmup=40,
            prune_codec=False,
            extra_chars="ÄÖÜäöüßXYſ–„“§¶†%¼½¾℞ʒ℥℈℔",
            log_dir=LOG_DIR,
        )
        print(f"  Stage-2 Polish done in {tr.get('elapsed_min', 0):.1f}m | best_val_acc={tr.get('best_val_acc')}", flush=True)

        print("\n=== [2/3] 6-Pack Zero-Leakage Evaluation for Stage-2 Diplomatic Polish ===", flush=True)
        ev_lines = _eval_line_benchmarks_cuda([
            {"run_id": "bozen|v2_dip", "benchmark": "read2016_bozen_habsburg", "model_label": "kanzlei_comm_synth_v2_dip", "model_wsl": STAGE2_DIP, "items": bozen_items},
            {"run_id": "bullinger_de|v2_dip", "benchmark": "bullinger_16c_de_ood", "model_label": "kanzlei_comm_synth_v2_dip", "model_wsl": STAGE2_DIP, "items": bull_ood_items},
        ])

        ev_packs: dict[str, Any] = {}
        for pk in ("s13_eval_german_icfhr2016", "s13_eval_german_bbaw_kanzlei", "s13_eval_german_bbaw_waterdamaged"):
            ev_packs[pk] = eval_pack_ppocrv6_rocm(
                model_wsl=STAGE2_DIP, pack_name=pk, script="latin", rtl=False, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda"
            )

        lud_dip = eval_ludwig_detailed_cuda(STAGE2_DIP, ludwig_items, "v2_dip")

        # Load previous v1 vs v2_raw numbers for a clean 3-way comparison!
        prev_rep = json.loads((ROOT / "data/eval/kanzlei_comm_synth_v2_ab/ab_scorecard.json").read_text(encoding="utf-8"))

        report = {
            "train": tr,
            "line_ood": ev_lines,
            "frozen_packs": ev_packs,
            "ludwig_v2_dip": lud_dip,
            "prev_v1_v2_raw": prev_rep,
        }
        (OUT_DIR / "ab_scorecard.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    b_v1 = prev_rep["line_ood"]["bozen|v1"]["cer_pct"]
    b_v2 = prev_rep["line_ood"]["bozen|v2"]["cer_pct"]
    b_dp = ev_lines["bozen|v2_dip"]["cer_pct"]

    bl_v1 = prev_rep["line_ood"]["bullinger_de|v1"]["cer_pct"]
    bl_v2 = prev_rep["line_ood"]["bullinger_de|v2"]["cer_pct"]
    bl_dp = ev_lines["bullinger_de|v2_dip"]["cer_pct"]

    lud_v1 = prev_rep["ludwig_v_ood"]["v1"]
    lud_v2 = prev_rep["ludwig_v_ood"]["v2"]

    md = [
        "# Commercial German Kanzlei Synth v2 — Two-Stage Diplomatic Polish 3-Way A/B Scorecard\n",
        f"- **Stage 2 Polish:** Warm-started from `synth_v2_cand`, `12,498` 100% diplomatic lines (ZERO Bullinger normalized labels), `2` epochs, `lr=1e-4`, `B=24`, `bf16-mixed` (`{tr.get('elapsed_min', 0):.1f}m`, `best_val_acc={tr.get('best_val_acc')}`).\n",
        "| Benchmark | `synth_v1` (Prev Best) | `synth_v2` (Raw + Bullinger) | **`synth_v2_dip` (Stage-2 Polish)** | Delta (`v2_dip` vs `v1`) |",
        "|---|---:|---:|---:|---:|",
        f"| `READ 2016 Bozen` OOD CER (400L) | {b_v1:.2f}% | {b_v2:.2f}% | **{b_dp:.2f}%** | **{b_dp - b_v1:+.2f} pp** |",
        f"| `Bullinger 1524-1575 DE` OOD CER (246L) | {bl_v1:.2f}% | {bl_v2:.2f}% | **{bl_dp:.2f}%** | **{bl_dp - bl_v1:+.2f} pp** |",
    ]
    for pk in ("s13_eval_german_icfhr2016", "s13_eval_german_bbaw_kanzlei", "s13_eval_german_bbaw_waterdamaged"):
        f1 = prev_rep["frozen_packs"]["v1"][pk]["tri_f1"]
        f2 = prev_rep["frozen_packs"]["v2"][pk]["tri_f1"]
        fd = ev_packs[pk]["tri_f1"]
        md.append(f"| `{pk}` `tri_f1` | {f1:.4f} | {f2:.4f} | **{fd:.4f}** | **{fd - f1:+.4f}** |")

    lv1, lv2, ldp = lud_v1["cer_pct"], lud_v2["cer_pct"], lud_dip["cer_pct"]
    md.append(f"| **`Ludwig V. Medical OOD` Total CER (33L)** | {lv1:.2f}% | {lv2:.2f}% | **{ldp:.2f}%** | **{ldp - lv1:+.2f} pp** |")
    for bk in sorted(lud_v1["buckets"].keys()):
        c1 = lud_v1["buckets"][bk]["cer_pct"]
        c2 = lud_v2["buckets"][bk]["cer_pct"]
        cd = lud_dip["buckets"][bk]["cer_pct"]
        n = lud_v1["buckets"][bk]["n"]
        md.append(f"| ↳ Ludwig V. `{bk}` ({n}L) | {c1:.2f}% | {c2:.2f}% | **{cd:.2f}%** | **{cd - c1:+.2f} pp** |")

    md.append("\n## Line-by-Line Ludwig V. OOD Diff (`v1` vs `v2_dip`)\n")
    md.append("| ID | Bucket | Gold GT | `synth_v1` | `synth_v2_dip` |")
    md.append("|---|---|---|---|---|")
    for p1, pd in zip(lud_v1["predictions"], lud_dip["predictions"]):
        if p1["pred"] != pd["pred"]:
            md.append(
                f"| `{p1['id']}` | `{p1['bucket']}` | `{p1['gt']}` | `{p1['pred']}` ({p1['cer_pct']:.1f}%) | `{pd['pred']}` ({pd['cer_pct']:.1f}%) |"
            )

    (OUT_DIR / "ab_scorecard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n=== [3/3] DONE in {(time.time() - t0)/60:.1f}m -> {OUT_DIR / 'ab_scorecard.md'} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
