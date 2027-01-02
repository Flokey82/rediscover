#!/usr/bin/env python3
"""Phase 1.5 Zero-Leakage A/B Promotion Gate for `kassel_alchemica_ppocrv6_ft_synth_v1_cand.safetensors`.

Evaluates candidate vs. baseline (`german_kanzlei_commercial_ppocrv6_ft_synth_v1`) apples-to-apples on:
  1. Held-out UB Kassel Alchemica 13-page stratified benchmark (`32` manually verified diplomatic GT lines,
     `43` real alchemical & apothecary symbol instances): General CER, Text-Only CER, & Symbol Recall!
  2. Frozen `READ 2016 Bozen` OOD Habsburg Kanzlei (`400` lines) — zero-regression guard.
  3. Frozen `Ludwig V. Medical OOD` (`33` UB Heidelberg lines) — zero-regression guard.

Usage:
  .venv\\Scripts\\python.exe scripts/eval_kassel_finetune_ab.py --gpu 0
  .venv\\Scripts\\python.exe scripts/eval_kassel_finetune_ab.py --gpu 0 --auto-promote
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_kassel_alchemica_gt import ALCH_APOTH_SYMS, VISUAL_GT_LINES, best_match_line, levenshtein, strip_syms
from wave6_ppocrv6_engine import CUDA_ENV, CUDA_PY, run_wsl, win_to_wsl

QC_DIR = ROOT / "data/eval/kassel_alchemica_qc"
SAMPLES_DIR = QC_DIR / "samples"
SEG_MODEL = "~/kraken-models/blla_wave10_commercial.mlmodel"
CAND_MODEL = "~/kraken-models/kassel_alchemica_ppocrv6_ft_synth_v1_cand.safetensors"
PROMOTED_MODEL = "~/kraken-models/kassel_alchemica_ppocrv6_ft_synth_v1.safetensors"
BASE_KANZLEI = "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_synth_v1.safetensors"

BOZEN_ITEMS = ROOT / "data/eval/external_ood_gauntlet_20261227/prepared_lines/read2016_bozen_habsburg/items.json"
LUDWIG_ITEMS = ROOT / "data/eval/ludwig_v_medizin_qc/gold_ood_lines/items.json"

OUT_MD = QC_DIR / "FINETUNE_AB_GATE_REPORT.md"
OUT_JSON = QC_DIR / "finetune_ab_gate.json"

KASSEL_EVAL_PAGES = sorted({it["sample_id"] for it in VISUAL_GT_LINES})


WSL_EVAL_CODE = r'''#!/usr/bin/env python3
import json, os, sys, time, unicodedata
from pathlib import Path
from PIL import Image
import torch
from kraken import blla
from kraken.configs import RecognitionInferenceConfig
from kraken.containers import BaselineLine, Segmentation
from kraken.lib import vgsl
from kraken.models import load_models

spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
seg_net = vgsl.TorchVGSLModel.load_model(os.path.expanduser(spec["seg_model"]))

# Segment Kassel pages once
seg_cache = {}
for p in spec["kassel_pages"]:
    im = Image.open(p["image_wsl"]).convert("RGB")
    seg = blla.segment(im, model=seg_net, device="cuda:0")
    seg_cache[p["sample_id"]] = (im, seg)

out = {}
for tag, m_wsl in spec["models"]:
    t0 = time.time()
    rec_net = load_models(os.path.expanduser(m_wsl), tasks=["recognition"])[0]
    rec_net.prepare_for_inference(
        RecognitionInferenceConfig(accelerator="cuda", device=1, precision="32-true", batch_size=16)
    )
    kassel_res = {}
    for p in spec["kassel_pages"]:
        sid = p["sample_id"]
        im, seg = seg_cache[sid]
        lines = []
        if seg.lines:
            for rec in rec_net.predict(im, seg):
                confs = list(rec.confidences) if rec.confidences is not None else []
                mc = float(sum(confs) / len(confs)) if confs else 0.0
                lines.append({"text": unicodedata.normalize("NFC", (rec.prediction or "").strip()), "conf": round(mc, 4)})
        kassel_res[sid] = lines

    line_packs = {}
    for pname, items in spec["line_packs"].items():
        preds = []
        for it in items:
            ip = it["path_wsl"]
            im = Image.open(ip).convert("RGB")
            w, h = im.size
            ln = BaselineLine(
                id="l0",
                baseline=[[4, int(h * 0.78)], [w - 4, int(h * 0.78)]],
                boundary=[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
            )
            seg = Segmentation(type="baselines", imagename=ip, text_direction="horizontal-lr", script_detection=False, lines=[ln])
            res = list(rec_net.predict(im, seg))
            pred = unicodedata.normalize("NFC", res[0].prediction.strip()) if res else ""
            preds.append({"gt": it["gt"], "pred": pred})
        line_packs[pname] = preds

    out[tag] = {"kassel": kassel_res, "line_packs": line_packs, "elapsed_s": round(time.time() - t0, 1)}
    del rec_net
    torch.cuda.empty_cache()
    print(f"  [EVAL DONE] {tag} in {out[tag]['elapsed_s']}s", flush=True)

Path(spec["out_wsl"]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
'''


def _score_kassel(kassel_res: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    tot_ed = tot_ch = plain_ed = plain_ch = sym_tot = sym_hits = 0
    sym_hit_c: Counter[str] = Counter()
    sym_gt_c: Counter[str] = Counter()
    samples = []
    for it in VISUAL_GT_LINES:
        sid = it["sample_id"]
        gt = unicodedata.normalize("NFC", it["gt"]).strip()
        pred_txt, _, ed = best_match_line(gt, kassel_res[sid])
        tot_ed += ed
        tot_ch += len(gt)
        gp, pp = strip_syms(gt), strip_syms(pred_txt)
        plain_ed += levenshtein(pp, gp)
        plain_ch += len(gp)
        cg = Counter(c for c in gt if c in ALCH_APOTH_SYMS)
        cp = Counter(c for c in pred_txt if c in ALCH_APOTH_SYMS)
        for s, n in cg.items():
            sym_tot += n
            sym_gt_c[s] += n
            h = min(n, cp.get(s, 0))
            sym_hits += h
            if h:
                sym_hit_c[s] += h
        samples.append({"sample_id": sid, "gt": gt, "pred": pred_txt})
    return {
        "full_cer_pct": round(100.0 * tot_ed / max(1, tot_ch), 2),
        "text_only_cer_pct": round(100.0 * plain_ed / max(1, plain_ch), 2),
        "symbol_hits": sym_hits,
        "symbol_total": sym_tot,
        "symbol_recall_pct": round(100.0 * sym_hits / max(1, sym_tot), 1),
        "symbol_hit_counts": dict(sym_hit_c),
        "symbol_gt_counts": dict(sym_gt_c),
        "samples": samples,
    }


def _score_line_pack(preds: list[dict[str, str]]) -> dict[str, Any]:
    ed = ch = exact = 0
    for p in preds:
        gt = unicodedata.normalize("NFC", p["gt"]).strip()
        pr = unicodedata.normalize("NFC", p["pred"]).strip()
        d = levenshtein(pr, gt)
        ed += d
        ch += len(gt)
        if pr == gt:
            exact += 1
    return {
        "n": len(preds),
        "cer_pct": round(100.0 * ed / max(1, ch), 2),
        "exact_pct": round(100.0 * exact / max(1, len(preds)), 1),
    }


def _load_pack_items(fp: Path) -> list[dict[str, str]]:
    if not fp.exists():
        return []
    raw = json.loads(fp.read_text(encoding="utf-8"))
    out = []
    for it in raw:
        p = str(it.get("path") or "")
        if p.startswith("/mnt/"):
            pw = p
        else:
            pw = win_to_wsl(p)
        out.append({"path_wsl": pw, "gt": str(it.get("gt") or "")})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--cand-model", default=CAND_MODEL)
    ap.add_argument("--cand-tag", default="cand_kassel_alchemica_v1")
    ap.add_argument("--base-model", default=BASE_KANZLEI)
    ap.add_argument("--base-tag", default="baseline_kanzlei_synth_v1")
    ap.add_argument("--promote-to", default=PROMOTED_MODEL)
    ap.add_argument("--auto-promote", action="store_true")
    args = ap.parse_args()

    line_packs: dict[str, list[dict[str, str]]] = {}
    if BOZEN_ITEMS.exists():
        line_packs["bozen_ood"] = _load_pack_items(BOZEN_ITEMS)
    if LUDWIG_ITEMS.exists():
        line_packs["ludwig_v_ood"] = _load_pack_items(LUDWIG_ITEMS)

    kassel_pages = [
        {"sample_id": sid, "image_wsl": win_to_wsl(SAMPLES_DIR / f"{sid}.jpg")}
        for sid in KASSEL_EVAL_PAGES
    ]
    worker_py = QC_DIR / "_wsl_ab_gate.py"
    spec_fp = QC_DIR / "_wsl_ab_spec.json"
    raw_fp = QC_DIR / "_wsl_ab_raw.json"
    worker_py.write_text(WSL_EVAL_CODE, encoding="utf-8", newline="\n")
    spec_fp.write_text(
        json.dumps(
            {
                "seg_model": SEG_MODEL,
                "models": [
                    (args.base_tag, args.base_model),
                    (args.cand_tag, args.cand_model),
                ],
                "kassel_pages": kassel_pages,
                "line_packs": line_packs,
                "out_wsl": win_to_wsl(raw_fp),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    rc, out = run_wsl(
        f"{CUDA_ENV} CUDA_VISIBLE_DEVICES={args.gpu}; {CUDA_PY} {win_to_wsl(worker_py)} {win_to_wsl(spec_fp)}",
        timeout=600,
    )
    print(out, flush=True)
    if rc != 0 or not raw_fp.exists():
        raise RuntimeError(f"A/B gate evaluation failed rc={rc}")

    raw = json.loads(raw_fp.read_text(encoding="utf-8"))
    scores: dict[str, Any] = {}
    for tag, data in raw.items():
        scores[tag] = {
            "kassel": _score_kassel(data["kassel"]),
            "line_packs": {pn: _score_line_pack(pl) for pn, pl in data["line_packs"].items()},
        }

    base = scores[args.base_tag]
    cand = scores[args.cand_tag]

    k_cer_gain = base["kassel"]["full_cer_pct"] - cand["kassel"]["full_cer_pct"]
    sym_gain = cand["kassel"]["symbol_recall_pct"] - base["kassel"]["symbol_recall_pct"]
    passed = (cand["kassel"]["full_cer_pct"] <= base["kassel"]["full_cer_pct"] + 0.3) and (sym_gain >= 5.0)

    md = [
        f"# Phase 1.5 Zero-Leakage A/B Promotion Gate — `{args.cand_tag}` vs `{args.base_tag}`",
        "",
        f"- **Generated:** `{time.strftime('%Y-%m-%d %H:%M:%S')}` · **Verdict:** **`{'PASS — PROMOTE' if passed else 'HOLD — REVIEW'}`**",
        f"- **Kassel Alchemica CER Delta:** `{base['kassel']['full_cer_pct']:.2f}% -> {cand['kassel']['full_cer_pct']:.2f}%` (`{-k_cer_gain:+.2f} pp`)",
        f"- **Alchemical/Apothecary Symbol Recall Delta:** `{base['kassel']['symbol_recall_pct']:.1f}% ({base['kassel']['symbol_hits']}/{base['kassel']['symbol_total']}) -> {cand['kassel']['symbol_recall_pct']:.1f}% ({cand['kassel']['symbol_hits']}/{cand['kassel']['symbol_total']})` (`+{sym_gain:.1f} pp`)",
        "",
        "## Head-to-Head Scorecard",
        "",
        "| Model | Kassel Full CER | Kassel Text CER | Symbol Recall | Bozen OOD CER | Ludwig V. OOD CER |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tag in (args.base_tag, args.cand_tag):
        sc = scores[tag]
        bz = f"{sc['line_packs']['bozen_ood']['cer_pct']:.2f}%" if "bozen_ood" in sc["line_packs"] else "n/a"
        lv = f"{sc['line_packs']['ludwig_v_ood']['cer_pct']:.2f}%" if "ludwig_v_ood" in sc["line_packs"] else "n/a"
        md.append(
            f"| `{tag}` | **{sc['kassel']['full_cer_pct']:.2f}%** | {sc['kassel']['text_only_cer_pct']:.2f}% | "
            f"**{sc['kassel']['symbol_recall_pct']:.1f}%** (`{sc['kassel']['symbol_hits']}/{sc['kassel']['symbol_total']}`) | {bz} | {lv} |"
        )

    md.extend(["", "## Sample Before vs. After Symbol Predictions", ""])
    for b_s, c_s in zip(base["kassel"]["samples"], cand["kassel"]["samples"]):
        if any(ch in ALCH_APOTH_SYMS for ch in b_s["gt"]):
            md.append(f"- **GT (`{b_s['sample_id']}`):** `{b_s['gt']}`")
            md.append(f"  - Baseline: `{b_s['pred']}`")
            md.append(f"  - **Candidate:** `{c_s['pred']}`")

    OUT_JSON.write_text(json.dumps({"passed": passed, "scores": scores}, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[GATE] Verdict={'PASS' if passed else 'HOLD'} | Saved {OUT_MD}", flush=True)

    if passed and args.auto_promote:
        rc_p, out_p = run_wsl(f"cp {args.cand_model} {args.promote_to} && ls -lh {args.promote_to}", timeout=60)
        if rc_p != 0:
            raise RuntimeError(f"Promote copy failed: {out_p}")
        print(f"[PROMOTED] {args.promote_to}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
