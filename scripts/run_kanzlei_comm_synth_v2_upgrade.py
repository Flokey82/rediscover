#!/usr/bin/env python3
"""Commercial-Safe German Kanzlei Synth v2 Upgrade (`CC-BY-SA-4.0` / `CC-BY-4.0`, RTX 5060 Ti CUDA `B=24`, `bf16-mixed`).

Directly closes the top cross-corpus 1500-1580 failure modes uncovered by `cross_corpus_htr_error_audit.json`
(arcless-`u` -> `n`, 16c short/round `r` in `für`/`wurtz*`, Roman numeral `j` -> `I/1`, looped initial `s`):
  - Invariant #1 (Fresh-From-Original-Base, ZERO chaining): trains fresh from `pp-ocrv6-medium.safetensors`.
  - Clean Human GT (`11,940` lines, 100% commercial-safe):
      * `s13_kanzlei_norm.arrow` (`8,387`L, `CC-BY-4.0`)
      * `dresden.arrow` (`311`L, `CC-BY-4.0`)
      * `bullinger_16c_de_train.arrow` (`3,242`L, `1524-1575` Upper German letters, `CC-BY-SA-4.0`!)
  - Synth Lab Curriculum (`3,800` lines = `24.1%` mix, Recipe D sweet spot):
      * `kanzlei_rubric_apothecary_synth.arrow` (`2,600`L: red Gothic headings, polychrome initials, `℞ ʒ ℥ ℈ ℔`)
      * `kanzlei_arcless_u_short_r_synth.arrow` (`1,200`L: arcless-`u` minim pairs, `für`/`wurtz*`, Roman `j` + units)
  - Strict 6-Pack Zero-Leakage A/B Gate (`synth_v1` vs. `synth_v2`):
      1. `READ 2016 Bozen` Habsburg OOD (`400`L)
      2. `Bullinger 1524-1575 German` held-out OOD (`246`L)
      3. `Ludwig V. Medical OOD` (`33`L, broken down by bucket!)
      4. `s13_eval_german_icfhr2016`
      5. `s13_eval_german_bbaw_kanzlei`
      6. `s13_eval_german_bbaw_waterdamaged`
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
BULL_DE_ARROW = V2_DIR / "bullinger_16c_de_train.arrow"
BULL_OOD_ITEMS = ROOT / "data/eval/bullinger_16c_de_ood/items.json"
LUDWIG_ITEMS = ROOT / "data/eval/ludwig_v_medizin_qc/gold_ood_lines/items.json"

OUT_DIR = ROOT / "data/eval/kanzlei_comm_synth_v2_ab"
LOG_DIR = OUT_DIR / "logs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"
PREV_MODEL = "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_synth_v1.safetensors"
CAND_MODEL = "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_synth_v2_cand.safetensors"
SEG_MODEL = "~/kraken-models/blla_wave10_commercial.mlmodel"


def main() -> int:
    t0 = time.time()
    eval_only = "--eval-only" in sys.argv
    for p in (SYNTH_V1_ARROW, SYNTH_V2_ARROW, BULL_DE_ARROW, BULL_OOD_ITEMS, LUDWIG_ITEMS):
        if not p.exists():
            raise FileNotFoundError(f"Missing required artifact: {p}")

    bozen_items = json.loads((WORK_DIR / "read2016_bozen_habsburg/items.json").read_text(encoding="utf-8"))
    bull_ood_items = json.loads(BULL_OOD_ITEMS.read_text(encoding="utf-8"))
    ludwig_items = json.loads(LUDWIG_ITEMS.read_text(encoding="utf-8"))

    if eval_only:
        print("=== [1/3] Skipping training (--eval-only) ===", flush=True)
        tr = {"elapsed_min": 0.0, "best_val_acc": None}
    else:
        print("=== [1/3] Training german_kanzlei_commercial_ppocrv6_ft_synth_v2_cand (FRESH from pp-ocrv6-medium) ===", flush=True)
        tr = train_ppocrv6(
            tag="kanzlei_comm_synth_v2_bullinger_minim",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                OV_DIR / "s13_kanzlei_norm.arrow",
                ROOT / "data/ft_german_kurrent_v2/dresden.arrow",
                BULL_DE_ARROW,
                SYNTH_V1_ARROW,
                SYNTH_V2_ARROW,
            ],
            eval_arrow=None,
            out_safetensors_wsl=CAND_MODEL,
            base_dir="L",
            device="cuda_bf16",
            max_width=1024,
            batch_size=24,
            acc_grad=1,
            epochs=4,
            lr=2.0e-4,
            warmup=100,
            prune_codec=True,
            extra_chars="ÄÖÜäöüßXYſ–„“§¶†%¼½¾℞ʒ℥℈℔",
            log_dir=LOG_DIR,
        )
        print(f"  Training done in {tr.get('elapsed_min', 0):.1f}m | best_val_acc={tr.get('best_val_acc')}", flush=True)

    print("\n=== [2/3] 6-Pack Zero-Leakage A/B Evaluation: Synth v1 vs. Synth v2 ===", flush=True)
    ev_lines = _eval_line_benchmarks_cuda([
        {"run_id": "bozen|v1", "benchmark": "read2016_bozen_habsburg", "model_label": "kanzlei_comm_synth_v1", "model_wsl": PREV_MODEL, "items": bozen_items},
        {"run_id": "bozen|v2", "benchmark": "read2016_bozen_habsburg", "model_label": "kanzlei_comm_synth_v2", "model_wsl": CAND_MODEL, "items": bozen_items},
        {"run_id": "bullinger_de|v1", "benchmark": "bullinger_16c_de_ood", "model_label": "kanzlei_comm_synth_v1", "model_wsl": PREV_MODEL, "items": bull_ood_items},
        {"run_id": "bullinger_de|v2", "benchmark": "bullinger_16c_de_ood", "model_label": "kanzlei_comm_synth_v2", "model_wsl": CAND_MODEL, "items": bull_ood_items},
    ])

    ev_packs: dict[str, dict[str, Any]] = {"v1": {}, "v2": {}}
    for label, mwsl in (("v1", PREV_MODEL), ("v2", CAND_MODEL)):
        for pk in ("s13_eval_german_icfhr2016", "s13_eval_german_bbaw_kanzlei", "s13_eval_german_bbaw_waterdamaged"):
            ev_packs[label][pk] = eval_pack_ppocrv6_rocm(
                model_wsl=mwsl, pack_name=pk, script="latin", rtl=False, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda"
            )

    lud_v1 = eval_ludwig_detailed_cuda(PREV_MODEL, ludwig_items, "v1_cmp")
    lud_v2 = eval_ludwig_detailed_cuda(CAND_MODEL, ludwig_items, "v2_cand")

    report = {
        "train": tr,
        "line_ood": ev_lines,
        "frozen_packs": ev_packs,
        "ludwig_v_ood": {"v1": lud_v1, "v2": lud_v2},
        "elapsed_total_min": round((time.time() - t0) / 60.0, 2),
    }
    (OUT_DIR / "ab_scorecard.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Commercial German Kanzlei Synth v2 (Bullinger 1524-1575 DE + Arcless-u / Short-r Hard Negatives) — 6-Pack A/B Scorecard\n",
        f"- **Training:** Fresh from `pp-ocrv6-medium`, `11,940` clean (`s13_kanzlei_norm` + `dresden` + `Bullinger 16c DE`) + `3,800` Synth Lab (`24.1%` synth), `4` epochs, `lr=2e-4`, `B=24`, `bf16-mixed` (`{tr.get('elapsed_min', 0):.1f}m`, `best_val_acc={tr.get('best_val_acc')}`).\n",
        "| Benchmark | Prev (`synth_v1`) | Candidate (`synth_v2`) | Delta |",
        "|---|---:|---:|---:|",
    ]
    for key, label in (("bozen", "`READ 2016 Bozen` OOD CER (400L)"), ("bullinger_de", "`Bullinger 1524-1575 DE` OOD CER (246L)")):
        c1, c2 = ev_lines[f"{key}|v1"]["cer_pct"], ev_lines[f"{key}|v2"]["cer_pct"]
        md.append(f"| {label} | {c1:.2f}% | **{c2:.2f}%** | **{c2 - c1:+.2f} pp** |")
    for pk in ("s13_eval_german_icfhr2016", "s13_eval_german_bbaw_kanzlei", "s13_eval_german_bbaw_waterdamaged"):
        f1_a, f1_b = ev_packs["v1"][pk]["tri_f1"], ev_packs["v2"][pk]["tri_f1"]
        md.append(f"| `{pk}` `tri_f1` | {f1_a:.4f} | **{f1_b:.4f}** | {f1_b - f1_a:+.4f} |")

    md.append(f"| **`Ludwig V. Medical OOD` Total CER (33L)** | {lud_v1['cer_pct']:.2f}% | **{lud_v2['cer_pct']:.2f}%** | **{lud_v2['cer_pct'] - lud_v1['cer_pct']:+.2f} pp** |")
    for bk in sorted(lud_v1["buckets"]):
        c1, c2 = lud_v1["buckets"][bk]["cer_pct"], lud_v2["buckets"][bk]["cer_pct"]
        md.append(f"| ↳ Ludwig V. `{bk}` ({lud_v1['buckets'][bk]['n']}L) | {c1:.2f}% | **{c2:.2f}%** | **{c2 - c1:+.2f} pp** |")

    md.append("\n## Line-by-Line Ludwig V. OOD Diff (`v1` vs. `v2`)\n")
    md.append("| ID | Bucket | Gold GT | `synth_v1` | `synth_v2` |")
    md.append("|---|---|---|---|---|")
    for p1, p2 in zip(lud_v1["predictions"], lud_v2["predictions"]):
        if p1["edits"] != p2["edits"] or p1["bucket"] in ("apothecary_latin", "red_heading"):
            md.append(f"| `{p1['id']}` | `{p1['bucket']}` | `{p1['gt']}` | `{p1['pred']}` ({p1['cer_pct']}%) | `{p2['pred']}` ({p2['cer_pct']}%) |")

    (OUT_DIR / "ab_scorecard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n=== [3/3] DONE in {report['elapsed_total_min']:.1f}m -> {OUT_DIR / 'ab_scorecard.md'} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
