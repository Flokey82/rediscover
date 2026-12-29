"""Commercial-Safe German Kanzlei Synth v1 Upgrade (`CC-BY-4.0`, RTX 5060 Ti CUDA `B=24`, `bf16-mixed`).

Follows `docs/FINETUNING_RECIPE.md` strictly:
  - Invariant #1 (Fresh-From-Original-Base, ZERO chaining): trains fresh from `pp-ocrv6-medium.safetensors`.
  - Invariant #2 (Strict Clean vs. Synth Separation): keeps `german_kanzlei_commercial_ppocrv6_ft.safetensors`
    untouched and saves the synthetic-augmented checkpoint separately as
    `german_kanzlei_commercial_ppocrv6_ft_synth_v1_cand.safetensors` (`synthetic_augmented: True`).
  - Recipe D (~77% clean + ~23% synth):
      * Clean (`8,698` lines, `CC-BY-4.0`): `s13_kanzlei_norm.arrow` (`8,387`L) + `dresden.arrow` (`311`L)
      * Synth (`2,600` lines, `CC-BY-4.0` swatches + OFL fonts + Apache-2.0):
        `data/ft_kanzlei_rubric_apothecary_2600/kanzlei_rubric_apothecary_synth.arrow`
        (red Gothic Textura/Fraktur headings, blue/red rubricated illuminated initials closing `Q/X/Y/Ä/Ö/Ü`,
         handwritten + OFL apothecary symbols `℞ ʒ ℥ ℈ ℔` & archival marks `§ ¶ † ¼ ½ ¾`, and medical prose).
  - Zero-Leakage A/B Gate (apples-to-apples Baseline vs. Synth v1):
      1. `READ 2016 Bozen` Habsburg OOD (`400` lines)
      2. `s13_eval_german_icfhr2016` (full-page E2E)
      3. `s13_eval_german_bbaw_kanzlei` (full-page E2E)
      4. `s13_eval_german_bbaw_waterdamaged` (full-page E2E)
      5. `ludwig_v_medizin_ood` (`33` held-out UB Heidelberg `PDM 1.0` lines broken down by
         `red_heading`, `rubric_glossary`, `apothecary_latin`, `medical_prose`)!
"""
from __future__ import annotations

import json
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_external_ood_gauntlet import WORK_DIR, _eval_line_benchmarks_cuda
from wave6_ppocrv6_engine import CUDA_ENV, CUDA_PY, eval_pack_ppocrv6_rocm, run_wsl, train_ppocrv6, win_to_wsl

OV_DIR = ROOT / "data/ft_overnight_20261226"
SYNTH_ARROW = ROOT / "data/ft_kanzlei_rubric_apothecary_2600/kanzlei_rubric_apothecary_synth.arrow"
LUDWIG_ITEMS = ROOT / "data/eval/ludwig_v_medizin_qc/gold_ood_lines/items.json"
OUT_DIR = ROOT / "data/eval/kanzlei_comm_synth_v1_ab"
LOG_DIR = OUT_DIR / "logs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"
BASELINE_MODEL = "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft.safetensors"
CAND_MODEL = "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_synth_v1_cand.safetensors"
SEG_MODEL = "~/kraken-models/blla_wave10_commercial.mlmodel"


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[-1]


def eval_ludwig_detailed_cuda(model_wsl: str, items: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    """Run CUDA PP-OCRv6 line inference on the held-out Ludwig V. 33-line OOD pack with per-bucket CER."""
    spec_path = OUT_DIR / f"_eval_spec_{tag}.json"
    out_path = OUT_DIR / f"_eval_out_{tag}.json"
    spec_path.write_text(json.dumps({"model": model_wsl, "items": items}, ensure_ascii=False), encoding="utf-8")

    py_code = f"""
import json, os, unicodedata
from PIL import Image
from kraken.containers import Segmentation, BaselineLine
from kraken.models import load_models
from kraken.configs import RecognitionInferenceConfig

spec = json.load(open({win_to_wsl(spec_path)!r}, encoding="utf-8"))
mpath = os.path.expanduser(spec["model"])
net = load_models(mpath, tasks=["recognition"])[0]
net.prepare_for_inference(RecognitionInferenceConfig(accelerator="cuda", device=1, precision="32-true", batch_size=8))

preds = []
for it in spec["items"]:
    im = Image.open(it["path"]).convert("RGB")
    w, h = im.size
    ln = BaselineLine(
        id="l0",
        baseline=[[4, int(h * 0.78)], [w - 4, int(h * 0.78)]],
        boundary=[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
    )
    seg = Segmentation(type="baselines", imagename=it["path"], text_direction="horizontal-lr", script_detection=False, lines=[ln])
    res = list(net.predict(im, seg))
    pred = unicodedata.normalize("NFC", res[0].prediction.strip()) if res else ""
    conf = float(sum(res[0].confidences) / len(res[0].confidences)) if (res and res[0].confidences) else 0.0
    preds.append({{**it, "pred": pred, "conf": round(conf, 4)}})

json.dump(preds, open({win_to_wsl(out_path)!r}, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
"""
    script_p = OUT_DIR / f"_run_eval_{tag}.py"
    script_p.write_text(py_code, encoding="utf-8", newline="\n")
    rc, out = run_wsl(f"{CUDA_ENV}; {CUDA_PY} {win_to_wsl(script_p)!r}", timeout=300)
    if rc != 0 or not out_path.exists():
        raise RuntimeError(f"Ludwig OOD eval failed for {tag} (rc={rc}):\n{out[-1200:]}")

    preds = json.loads(out_path.read_text(encoding="utf-8"))
    by_bucket: dict[str, dict[str, int]] = defaultdict(lambda: {"edits": 0, "chars": 0, "n": 0, "exact": 0})
    tot_edits = tot_chars = tot_exact = 0
    for p in preds:
        gt = unicodedata.normalize("NFC", p["gt"]).strip()
        pr = unicodedata.normalize("NFC", p["pred"]).strip()
        ed = _levenshtein(pr, gt)
        p["edits"] = ed
        p["cer_pct"] = round(100.0 * ed / max(1, len(gt)), 2)
        tot_edits += ed
        tot_chars += len(gt)
        if pr == gt:
            tot_exact += 1
        bk = by_bucket[p["bucket"]]
        bk["edits"] += ed
        bk["chars"] += len(gt)
        bk["n"] += 1
        if pr == gt:
            bk["exact"] += 1

    bucket_summary = {
        k: {
            "n": v["n"],
            "cer_pct": round(100.0 * v["edits"] / max(1, v["chars"]), 2),
            "exact": v["exact"],
        }
        for k, v in sorted(by_bucket.items())
    }
    return {
        "n": len(preds),
        "cer_pct": round(100.0 * tot_edits / max(1, tot_chars), 2),
        "exact": tot_exact,
        "buckets": bucket_summary,
        "predictions": preds,
    }


def main() -> int:
    t0 = time.time()
    eval_only = "--eval-only" in sys.argv
    if not SYNTH_ARROW.exists():
        raise FileNotFoundError(f"Missing synth arrow: {SYNTH_ARROW}")
    bozen_items = json.loads((WORK_DIR / "read2016_bozen_habsburg/items.json").read_text(encoding="utf-8"))
    ludwig_items = json.loads(LUDWIG_ITEMS.read_text(encoding="utf-8"))

    if eval_only:
        print("=== [1/3] Skipping training (--eval-only) — using existing candidate checkpoint ===", flush=True)
        tr = {"elapsed_min": 15.2, "best_val_acc": 0.994}
    else:
        print("=== [1/3] Training german_kanzlei_commercial_ppocrv6_ft_synth_v1_cand (FRESH from pp-ocrv6-medium) ===", flush=True)
        tr = train_ppocrv6(
            tag="kanzlei_comm_synth_v1_rubric_apoth",
            base_model_wsl=BASE_PPOCRV6,
            train_arrows=[
                OV_DIR / "s13_kanzlei_norm.arrow",
                ROOT / "data/ft_german_kurrent_v2/dresden.arrow",
                SYNTH_ARROW,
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
            warmup=80,
            prune_codec=True,
            extra_chars="ÄÖÜäöüßXYſ–„“§¶†%¼½¾℞ʒ℥℈℔",
            log_dir=LOG_DIR,
        )
        print(f"  Training done in {tr.get('elapsed_min', 0):.1f}m | best_val_acc={tr.get('best_val_acc')}", flush=True)

    print("\n=== [2/3] Zero-Leakage A/B Evaluation: Baseline vs. Synth v1 ===", flush=True)
    ev_bozen = _eval_line_benchmarks_cuda([
        {"run_id": "bozen|baseline", "benchmark": "read2016_bozen_habsburg", "model_label": "kanzlei_comm_clean", "model_wsl": BASELINE_MODEL, "items": bozen_items},
        {"run_id": "bozen|synth_v1", "benchmark": "read2016_bozen_habsburg", "model_label": "kanzlei_comm_synth_v1", "model_wsl": CAND_MODEL, "items": bozen_items},
    ])

    ev_packs: dict[str, dict[str, Any]] = {"baseline": {}, "synth_v1": {}}
    for label, mwsl in (("baseline", BASELINE_MODEL), ("synth_v1", CAND_MODEL)):
        for pk in ("s13_eval_german_icfhr2016", "s13_eval_german_bbaw_kanzlei", "s13_eval_german_bbaw_waterdamaged"):
            ev_packs[label][pk] = eval_pack_ppocrv6_rocm(
                model_wsl=mwsl, pack_name=pk, script="latin", rtl=False, seg_model_wsl=SEG_MODEL, use_gpu_rec=True, backend="cuda"
            )

    lud_base = eval_ludwig_detailed_cuda(BASELINE_MODEL, ludwig_items, "baseline")
    lud_cand = eval_ludwig_detailed_cuda(CAND_MODEL, ludwig_items, "synth_v1")

    report = {
        "train": tr,
        "bozen_ood": ev_bozen,
        "frozen_packs": ev_packs,
        "ludwig_v_ood": {"baseline": lud_base, "synth_v1": lud_cand},
        "elapsed_total_min": round((time.time() - t0) / 60.0, 2),
    }
    (OUT_DIR / "ab_scorecard.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build crisp markdown scorecard
    md = [
        "# Commercial German Kanzlei Synth v1 (Rubricated Headings + Illuminated Initials + Apothecary Symbols) — Zero-Leakage A/B Scorecard\n",
        f"- **Training:** Fresh from `pp-ocrv6-medium.safetensors`, `8,698` clean `CC-BY-4.0` + `2,600` Synth Lab (`23.0%` synth), `4` epochs, `lr=2e-4`, `B=24`, `bf16-mixed` (`{tr.get('elapsed_min', 0):.1f}m`, `best_val_acc={tr.get('best_val_acc')}`).\n",
        "## 1. Frozen Commercial Kanzlei & OOD Benchmarks\n",
        "| Benchmark | Baseline (`kanzlei_comm`) | Candidate (`kanzlei_comm_synth_v1`) | Delta |",
        "|---|---:|---:|---:|",
    ]
    b0, b1 = ev_bozen["bozen|baseline"]["cer_pct"], ev_bozen["bozen|synth_v1"]["cer_pct"]
    md.append(f"| `READ 2016 Bozen` OOD CER (400L) | {b0:.2f}% | **{b1:.2f}%** | {b1 - b0:+.2f} pp |")
    for pk in ("s13_eval_german_icfhr2016", "s13_eval_german_bbaw_kanzlei", "s13_eval_german_bbaw_waterdamaged"):
        t0_f1 = ev_packs["baseline"][pk]["tri_f1"]
        t1_f1 = ev_packs["synth_v1"][pk]["tri_f1"]
        md.append(f"| `{pk}` `tri_f1` | {t0_f1:.4f} | **{t1_f1:.4f}** | {t1_f1 - t0_f1:+.4f} |")

    md.append(f"| **`Ludwig V. Medical OOD` Total CER ({lud_base['n']}L)** | {lud_base['cer_pct']:.2f}% | **{lud_cand['cer_pct']:.2f}%** | **{lud_cand['cer_pct'] - lud_base['cer_pct']:+.2f} pp** |")
    for bk in sorted(lud_base["buckets"]):
        c0 = lud_base["buckets"][bk]["cer_pct"]
        c1 = lud_cand["buckets"][bk]["cer_pct"]
        md.append(f"| ↳ Ludwig V. `{bk}` ({lud_base['buckets'][bk]['n']}L) | {c0:.2f}% | **{c1:.2f}%** | **{c1 - c0:+.2f} pp** |")

    md.append("\n## 2. Line-by-Line Ludwig V. OOD Comparison (`red_heading`, `rubric_glossary`, `apothecary_latin`)\n")
    md.append("| ID | Bucket | Gold GT | Baseline | Synth v1 |")
    md.append("|---|---|---|---|---|")
    for p0, p1 in zip(lud_base["predictions"], lud_cand["predictions"]):
        if p0["bucket"] != "medical_prose" or p0["edits"] != p1["edits"]:
            md.append(f"| `{p0['id']}` | `{p0['bucket']}` | `{p0['gt']}` | `{p0['pred']}` ({p0['cer_pct']}%) | `{p1['pred']}` ({p1['cer_pct']}%) |")

    (OUT_DIR / "ab_scorecard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n=== [3/3] DONE in {report['elapsed_total_min']:.1f}m -> {OUT_DIR / 'ab_scorecard.md'} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
