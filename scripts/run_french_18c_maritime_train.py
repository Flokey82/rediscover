#!/usr/bin/env python3
"""Train & Zero-Leakage A/B Gate: Commercial-Safe 18th-Century French / Maritime + Ledger Digit Specialist (`CC-BY-4.0`).

Trains fresh from `pp-ocrv6-medium.safetensors` on RTX 5060 Ti CUDA (`B=24`, `bf16-mixed`, 4 epochs):
  - Clean Human GT (`CC-BY-4.0`):
      * `french_18c_clean_train.arrow` (`8,206`L: CREMMA-MSS-18 + CREMMA-MSS-17 + CATMuS-Modern FR train)
      * `lectaurep_18c_train.arrow` (`~3,500`L: 18c-19c French tabular notary registers, if staged)
  - Synth Lab Ledger & Maritime Curriculum (`2,200`L = ~16-21% mix, Recipe D sweet spot):
      * `french_18c_ledger_synth.arrow` (`2,200`L: Old Regime livres/sous/deniers amounts, `,,` spacers,
        mixed fractions `¼ ½ ¾`, French cursive `r` cargo commodities on real CC-BY-4.0 paper swatches)

Strict Zero-Leakage A/B Gate (`ppocrv6_0shot` vs `modern_cursive_v3` vs `french_18c_maritime_synth_v1`):
  1. `CREMMA-MSS-18` held-out 18th-century French MSS OOD (`300`L)
  2. `LECTAUREP` held-out 18c-19c French notary registers OOD (`300`L, if staged)
  3. `RIMES` unseen French cursive OOD (`400`L)
  4. Live full-page E2E 2D Table Reconstruction + Old Regime `livres/sous/deniers` Checksum on the real
     1744 French Prize Papers cargo sales ledger (`pp_fre_a60f313f-b_p01.jpg`)!
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from rediscover.ocr.tables import reconstruct_archival_table
from run_external_ood_gauntlet import WORK_DIR, _eval_line_benchmarks_cuda
from wave6_ppocrv6_engine import CUDA_ENV, CUDA_PY, train_ppocrv6, win_to_wsl

FT_DIR = ROOT / "data/ft_french_18c_maritime"
CLEAN_ARROW = FT_DIR / "french_18c_clean_train.arrow"
LECT_ARROW = FT_DIR / "lectaurep_18c_train.arrow"
SYNTH_ARROW = FT_DIR / "french_18c_ledger_synth.arrow"

EVAL_ROOT = ROOT / "data/eval/french_18c_ood"
OUT_DIR = ROOT / "data/eval/french_18c_maritime_ab"
LOG_DIR = OUT_DIR / "logs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

BASE_PPOCRV6 = "~/kraken-models/pp-ocrv6-medium.safetensors"
MODERN_V3 = "~/kraken-models/modern_cursive_ppocrv6_ft_synth_v3.safetensors"
CAND_MODEL = "~/kraken-models/french_18c_maritime_ppocrv6_ft_synth_v1_cand.safetensors"
SEG_MODEL = "~/kraken-models/blla_wave10_commercial.mlmodel"

PP_LEDGER_IMG = ROOT / "data/eval/prizepapers_qc/samples/pp_fre_a60f313f-b_p01.jpg"


def _eval_prizepapers_ledger_live(models: list[tuple[str, str]]) -> dict[str, Any]:
    """Run BLLA Wave 10 + candidate models on the real 1744 French cargo ledger and run 2D table reconstruction."""
    spec_path = OUT_DIR / "_pp_ledger_spec.json"
    out_json = OUT_DIR / "_pp_ledger_preds.json"
    worker_py = OUT_DIR / "_pp_ledger_worker.py"
    spec_path.write_text(
        json.dumps(
            {
                "image_wsl": win_to_wsl(PP_LEDGER_IMG),
                "seg_model": SEG_MODEL,
                "models": models,
                "out_json_wsl": win_to_wsl(out_json),
            }
        ),
        encoding="utf-8",
    )
    worker_py.write_text(
        r'''
import json, os, unicodedata
from pathlib import Path
import numpy as np
from PIL import Image
from kraken import blla
from kraken.lib import vgsl
from kraken.models import load_models
from kraken.configs import RecognitionInferenceConfig

spec = json.loads(Path(os.environ["PP_LEDGER_SPEC"]).read_text(encoding="utf-8"))
im = Image.open(spec["image_wsl"]).convert("RGB")
arr = np.array(im)
h, w = arr.shape[:2]
gray = arr.mean(axis=2)
row_mean = gray.mean(axis=1)
dark_rows = [y for y in range(int(h * 0.06), int(h * 0.26)) if row_mean[y] < 58.0]
cut_y = max(dark_rows) if (dark_rows and gray[max(dark_rows) + 10 :].mean() > 55.0) else 0
if cut_y > 0:
    im = im.crop((0, cut_y, w, h))

seg_net = vgsl.TorchVGSLModel.load_model(os.path.expanduser(spec["seg_model"]))
seg = blla.segment(im, model=seg_net, device="cpu")

out = {"cut_y": cut_y, "image_size": [im.width, im.height], "n_lines": len(seg.lines), "models": {}}
for tag, mwsl in spec["models"]:
    net = load_models(os.path.expanduser(mwsl), tasks=["recognition"])[0]
    cfg = RecognitionInferenceConfig(accelerator="cuda", device=1, precision="32-true", batch_size=24)
    net.prepare_for_inference(cfg)
    preds = list(net.predict(im, seg))
    lines_detailed = []
    confs = []
    for idx_p, p in enumerate(preds):
        txt = unicodedata.normalize("NFC", p.prediction.strip())
        if not txt:
            continue
        lc = float(sum(p.confidences) / len(p.confidences)) if p.confidences else 0.0
        confs.append(lc)
        pts = list(seg.lines[idx_p].boundary or []) or list(seg.lines[idx_p].baseline or [])
        xs = [int(pt[0]) for pt in pts]
        ys = [int(pt[1]) for pt in pts]
        bbox = [min(xs), min(ys), max(xs), max(ys)] if pts else None
        lines_detailed.append({"text": txt, "confidence": round(lc, 4), "bbox": bbox})
    confs.sort()
    out["models"][tag] = {
        "median_conf": round(confs[len(confs) // 2], 4) if confs else 0.0,
        "lines_detailed": lines_detailed,
    }
    del net
Path(spec["out_json_wsl"]).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
'''.strip() + "\n",
        encoding="utf-8",
        newline="\n",
    )
    cmd = f"{CUDA_ENV}; PP_LEDGER_SPEC={win_to_wsl(spec_path)!r} {CUDA_PY} {win_to_wsl(worker_py)!r}"
    subprocess.run(["wsl", "--", "bash", "-lc", cmd], check=True)
    raw = json.loads(out_json.read_text(encoding="utf-8"))

    bgr = cv2.imread(str(PP_LEDGER_IMG))
    if raw["cut_y"] > 0:
        bgr = bgr[raw["cut_y"] :, :]

    tables = {}
    for tag, info in raw["models"].items():
        t_res = reconstruct_archival_table(info["lines_detailed"], bgr=bgr, currency_system="lsd")
        tables[tag] = {
            "median_conf": info["median_conf"],
            "is_table": t_res.is_table,
            "n_rows": t_res.n_rows,
            "n_cols": t_res.n_cols,
            "summary_totals": [st.text for st in t_res.summary_totals],
            "checksum": t_res.checksum,
            "markdown": t_res.markdown,
        }
    return tables


def main() -> int:
    t0 = time.time()
    for p in (CLEAN_ARROW, SYNTH_ARROW):
        if not p.exists():
            raise FileNotFoundError(f"Missing arrow: {p}")

    train_arrows = [CLEAN_ARROW]
    if LECT_ARROW.exists():
        train_arrows.append(LECT_ARROW)
    train_arrows.append(SYNTH_ARROW)

    print(f"=== [1/3] Training french_18c_maritime_ppocrv6_ft_synth_v1_cand (FRESH from pp-ocrv6-medium) ===", flush=True)
    print(f"  Arrows: {[p.name for p in train_arrows]}", flush=True)
    tr = train_ppocrv6(
        tag="french_18c_maritime_synth_v1",
        base_model_wsl=BASE_PPOCRV6,
        train_arrows=train_arrows,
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
        extra_chars="éèêëàâçùûôîïœæÉÈÊËÀÂÇÙÛÔÎÏŒÆ°£₶¼½¾ſ–—„“«»§†",
        log_dir=LOG_DIR,
    )
    print(f"  Training done in {tr.get('elapsed_min', 0):.1f}m | best_val_acc={tr.get('best_val_acc')}", flush=True)

    print("\n=== [2/3] Zero-Leakage Multi-Benchmark A/B Evaluation ===", flush=True)
    eval_jobs = []
    benches = [
        ("cremma18", EVAL_ROOT / "cremma18_ood/items.json"),
        ("lectaurep", EVAL_ROOT / "lectaurep_ood/items.json"),
        ("rimes_fr", WORK_DIR / "rimes_fr_cursive/items.json"),
    ]
    active_benches = []
    for bname, bpath in benches:
        if bpath.exists():
            items = json.loads(bpath.read_text(encoding="utf-8"))
            if items:
                active_benches.append((bname, len(items)))
                for mtag, mwsl in (("0shot", BASE_PPOCRV6), ("modern_v3", MODERN_V3), ("fr18_v1", CAND_MODEL)):
                    eval_jobs.append({
                        "run_id": f"{bname}|{mtag}",
                        "benchmark": bname,
                        "model_label": mtag,
                        "model_wsl": mwsl,
                        "items": items,
                    })
    ev_lines = _eval_line_benchmarks_cuda(eval_jobs)

    print("\n=== [3/3] Live 2D Table + Old Regime Checksum on Real 1744 French Cargo Ledger ===", flush=True)
    pp_tables = _eval_prizepapers_ledger_live([
        ("0shot", BASE_PPOCRV6),
        ("modern_v3", MODERN_V3),
        ("fr18_v1", CAND_MODEL),
    ])

    report = {
        "train": tr,
        "arrows": [p.name for p in train_arrows],
        "line_ood": ev_lines,
        "prizepapers_ledger_live": pp_tables,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (OUT_DIR / "ab_scorecard.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# 18th-Century French / Maritime + Ledger Digit Specialist (`CC-BY-4.0`) — Zero-Leakage A/B Scorecard\n",
        f"- **Training:** Fresh from `pp-ocrv6-medium`, arrows=`{[p.name for p in train_arrows]}`, 4 epochs, `lr=2e-4`, `B=24`, `bf16-mixed` (`{tr.get('elapsed_min', 0):.1f}m`, `best_val_acc={tr.get('best_val_acc')}`).\n",
        "| OOD Benchmark | `ppocrv6_0shot` | `modern_cursive_v3` | **`french_18c_maritime_v1`** | Delta vs Best Prev |",
        "|---|---:|---:|---:|---:|",
    ]
    for bname, n_items in active_benches:
        c0 = ev_lines[f"{bname}|0shot"]["cer_pct"]
        cm = ev_lines[f"{bname}|modern_v3"]["cer_pct"]
        cf = ev_lines[f"{bname}|fr18_v1"]["cer_pct"]
        best_prev = min(c0, cm)
        md.append(f"| `{bname}` ({n_items}L) | {c0:.2f}% | {cm:.2f}% | **{cf:.2f}%** | **{cf - best_prev:+.2f} pp** |")

    md.append("\n## Live Real 1744 French Cargo Sales Ledger (`pp_fre_a60f313f-b_p01.jpg`)\n")
    for tag in ("0shot", "modern_v3", "fr18_v1"):
        tb = pp_tables[tag]
        md.append(f"### `{tag}` (med_conf=`{tb['median_conf']:.4f}`, rows=`{tb['n_rows']}`, spanning_totals=`{tb['summary_totals']}`)\n")
        md.append(tb["markdown"] or "<not detected as table>")
        md.append("")

    (OUT_DIR / "ab_scorecard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nDONE in {(time.time()-t0)/60:.1f}m -> {OUT_DIR / 'ab_scorecard.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
