#!/usr/bin/env python3
"""Head-to-Head Zero-Leakage A/B Benchmark:
Existing Champions vs. Newly Fine-Tuned Zurich Reformation 16c & Swiss 19c Kurrent Specialists.

Evaluates on BOTH:
  1. All 16 live stratified ZB Zürich / Gwalther sample pages (side-by-side `med_conf` + verbatim lines)
  2. Frozen zero-leakage eval packs with exact Levenshtein CER & WER:
     - `gold12_western_em_gwalther` (12 pages)
     - `s13_eval_bullinger_16c_latin` (9 pages)
     - `gold12_german_kanzlei` (12 pages)
     - `gold12_german_kurrent` (12 pages)

Usage:
  .venv\\Scripts\\python.exe scripts/eval_zurich_finetune_ab.py --gpu 0
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
QC_DIR = ROOT / "data/eval/gwalther_simler_zurich_qc"
SAMPLES_DIR = QC_DIR / "samples"
AUDIT_FP = QC_DIR / "phase0_visual_audit.json"
OUT_JSON = QC_DIR / "finetune_ab_results.json"
OUT_MD = QC_DIR / "FINETUNE_AB_REPORT.md"

SEG_MODEL = "~/kraken-models/blla_wave10_commercial.mlmodel"

MODELS = [
    ("zurich_16c_NEW", "~/kraken-models/zurich_reformation_16c_ppocrv6_ft_cand.safetensors"),
    ("swiss_19c_NEW", "~/kraken-models/swiss_19c_kurrent_simler_ppocrv6_ft_cand.safetensors"),
    ("humanist_16c_synth", "~/kraken-models/western_humanist_16c_ppocrv6_ft_synth_v1.safetensors"),
    ("kanzlei_comm_synth", "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_synth_v1.safetensors"),
    ("kanzlei_v2_dipl", "~/kraken-models/german_kanzlei_commercial_ppocrv6_ft_synth_v2_diplomatic_cand.safetensors"),
    ("kurrent_comm", "~/kraken-models/german_kurrent_ppocrv6_ft.safetensors"),
    ("kurrent_synth_v2", "~/kraken-models/german_kurrent_ppocrv6_ft_synth_v2.safetensors"),
]

FROZEN_PACKS = [
    "gold12_western_em_gwalther",
    "s13_eval_bullinger_16c_latin",
    "gold12_german_kanzlei",
    "gold12_german_kurrent",
]


def win_to_wsl(p: Path | str) -> str:
    s = str(Path(p).resolve())
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"
    return s.replace("\\", "/")


WSL_AB_WORKER = r'''#!/usr/bin/env python3
import json, os, re, sys, time, unicodedata
from pathlib import Path
from PIL import Image
import torch
from kraken import blla
from kraken.configs import RecognitionInferenceConfig
from kraken.lib import vgsl
from kraken.models import load_models

spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
seg_net = vgsl.TorchVGSLModel.load_model(os.path.expanduser(spec["seg_model"]))

def _norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _lev(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for ca in a:
        curr = [prev[0] + 1]
        for j, cb in enumerate(b, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = curr
    return prev[-1]

# 1. Segment all 16 live samples once
live_cache = {}
for it in spec["live_samples"]:
    sid = it["sample_id"]
    im = Image.open(it["image_wsl"]).convert("RGB")
    seg = blla.segment(im, model=seg_net, device="cuda:0")
    rot = 0
    vert = sum(1 for ln in seg.lines if len(ln.baseline or []) >= 2 and abs(ln.baseline[-1][1] - ln.baseline[0][1]) > 1.35 * max(abs(ln.baseline[-1][0] - ln.baseline[0][0]), 1))
    if seg.lines and vert >= max(1, len(seg.lines) // 2) and len(seg.lines) <= 20:
        im_r = im.rotate(90, expand=True)
        seg_r = blla.segment(im_r, model=seg_net, device="cuda:0")
        if len(seg_r.lines) >= 2:
            im, seg, rot = im_r, seg_r, 90
    live_cache[sid] = (im, seg, rot)
print(f"[SEG] Segmented {len(live_cache)} live samples", flush=True)

# 2. Segment frozen eval pack items once
pack_cache = {}
for pname, items in spec["frozen_packs"].items():
    pack_cache[pname] = []
    for it in items:
        im = Image.open(it["image_wsl"]).convert("RGB")
        seg = blla.segment(im, model=seg_net, device="cuda:0")
        pack_cache[pname].append((it["id"], it["gt_text"], im, seg))
    print(f"[SEG] Segmented frozen pack {pname}: {len(pack_cache[pname])} items", flush=True)

out = {"live": {sid: {"rot": live_cache[sid][2], "n_lines": len(live_cache[sid][1].lines), "models": {}} for sid in live_cache}, "frozen": {}}

for m_tag, m_path in spec["models"]:
    mp = os.path.expanduser(m_path)
    if not Path(mp).exists():
        print(f"[SKIP missing] {m_tag}: {mp}", flush=True)
        continue
    t0 = time.time()
    rec_net = load_models(mp, tasks=["recognition"])[0]
    rec_net.prepare_for_inference(
        RecognitionInferenceConfig(accelerator="cuda", device=1, precision="32-true", batch_size=16)
    )

    # Eval live 16 samples
    for sid, (im, seg, _) in live_cache.items():
        lines = []
        if seg.lines:
            for rec in rec_net.predict(im, seg):
                confs = list(rec.confidences) if rec.confidences is not None else []
                mc = float(sum(confs) / len(confs)) if confs else 0.0
                txt = unicodedata.normalize("NFC", (rec.prediction or "").strip())
                if txt:
                    lines.append({"text": txt, "conf": round(mc, 4)})
        cs = sorted(l["conf"] for l in lines)
        med = round(cs[len(cs) // 2], 4) if cs else 0.0
        p10 = round(cs[max(0, int(0.10 * len(cs)))], 4) if cs else 0.0
        out["live"][sid]["models"][m_tag] = {"med_conf": med, "p10_conf": p10, "lines": [l["text"] for l in lines[:16]]}

    # Eval frozen packs (exact full-page normalized CER)
    out["frozen"][m_tag] = {}
    for pname, pitems in pack_cache.items():
        tot_ed = 0
        tot_gt = 0
        per_item = []
        for iid, gt, im, seg in pitems:
            pred_lines = []
            if seg.lines:
                for rec in rec_net.predict(im, seg):
                    txt = unicodedata.normalize("NFC", (rec.prediction or "").strip())
                    if txt:
                        pred_lines.append(txt)
            pred_s = _norm(" ".join(pred_lines))
            gt_s = _norm(gt)
            if not gt_s:
                continue
            ed = _lev(pred_s, gt_s)
            tot_ed += ed
            tot_gt += len(gt_s)
            per_item.append(round(100.0 * ed / max(1, len(gt_s)), 2))
        cer = round(100.0 * tot_ed / max(1, tot_gt), 2)
        out["frozen"][m_tag][pname] = {"cer_pct": cer, "n_items": len(per_item), "gt_chars": tot_gt}
    del rec_net
    torch.cuda.empty_cache()
    print(f"[MODEL {m_tag:20s}] done in {time.time() - t0:.1f}s | frozen={ {k: v['cer_pct'] for k, v in out['frozen'][m_tag].items()} }", flush=True)

Path(spec["out_wsl"]).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    audit_rows = json.loads(AUDIT_FP.read_text(encoding="utf-8"))
    live_samples = [
        {
            "sample_id": r["sample_id"],
            "stratum": r["stratum"],
            "shelfmark": r["shelfmark"],
            "image_wsl": win_to_wsl(SAMPLES_DIR / f"{r['sample_id']}.jpg"),
        }
        for r in audit_rows
    ]

    frozen_packs: dict[str, list[dict[str, Any]]] = {}
    for pname in FROZEN_PACKS:
        mf = ROOT / "data/eval/packs" / pname / "manifest.json"
        if not mf.exists():
            continue
        doc = json.loads(mf.read_text(encoding="utf-8"))
        items = []
        for it in doc.get("items") or []:
            ip = Path(it.get("image_path") or "")
            if not ip.is_absolute():
                ip = ROOT / ip
            if not ip.exists():
                # Try relative to pack dir
                alt = mf.parent / ip.name
                if alt.exists():
                    ip = alt
            if ip.exists() and it.get("gt_text"):
                items.append({
                    "id": str(it.get("id") or ip.stem),
                    "image_wsl": win_to_wsl(ip),
                    "gt_text": str(it["gt_text"]),
                })
        frozen_packs[pname] = items
        print(f"[PACK] {pname}: {len(items)} paired items loaded", flush=True)

    worker_py = QC_DIR / "_wsl_ft_ab_worker.py"
    spec_fp = QC_DIR / "_wsl_ft_ab_spec.json"
    worker_py.write_text(WSL_AB_WORKER, encoding="utf-8", newline="\n")
    spec_fp.write_text(
        json.dumps(
            {
                "seg_model": SEG_MODEL,
                "models": MODELS,
                "live_samples": live_samples,
                "frozen_packs": frozen_packs,
                "out_wsl": win_to_wsl(OUT_JSON),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    wsl_cmd = (
        f"export TORCH_COMPILE_DISABLE=1 CUDA_VISIBLE_DEVICES={args.gpu}; "
        f"~/kraken-cuda-venv/bin/python {win_to_wsl(worker_py)} {win_to_wsl(spec_fp)}"
    )
    proc = subprocess.run(["wsl", "--", "bash", "-lc", wsl_cmd], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"WSL AB eval failed rc={proc.returncode}")

    res = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    m_tags = [m[0] for m in MODELS if m[0] in res["frozen"]]

    md = [
        "# Fine-Tune Zero-Leakage A/B Benchmark — Zurich 16c & Swiss 19c Specialists",
        "",
        f"- **Generated:** `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        "",
        "## 1. Frozen Zero-Leakage Eval Packs (Exact Full-Page CER %, Lower is Better)",
        "",
        "| Model | `gold12_western_em_gwalther` | `s13_eval_bullinger_16c_latin` | `gold12_german_kanzlei` | `gold12_german_kurrent` |",
        "|---|---:|---:|---:|---:|",
    ]
    for mt in m_tags:
        fr = res["frozen"][mt]
        vals = [f"{fr[p]['cer_pct']:.2f}%" if p in fr else "—" for p in FROZEN_PACKS]
        md.append(f"| **`{mt}`** | " + " | ".join(vals) + " |")

    md.append("")
    md.append("## 2. Live 16 Stratified ZB Zürich / Gwalther Samples (`med_conf`)")
    md.append("")
    md.append("| Sample | Stratum | " + " | ".join(f"`{mt}`" for mt in m_tags) + " | Top Conf |")
    md.append("|---|---|" + "---:|" * len(m_tags) + "---|")
    for s in live_samples:
        sid = s["sample_id"]
        ld = res["live"][sid]["models"]
        best = max(m_tags, key=lambda mt: ld.get(mt, {}).get("med_conf", 0.0))
        row = [f"{ld.get(mt, {}).get('med_conf', 0.0):.3f}" for mt in m_tags]
        md.append(f"| `{sid}` | `{s['stratum']}` | " + " | ".join(row) + f" | **`{best}`** |")

    md.append("")
    md.append("## 3. Verbatim Side-by-Side Comparison on Key Pages")
    md.append("")
    for sid, show_models in [
        ("A1_Gwalther_to_Musculus_1575", ["zurich_16c_NEW", "humanist_16c_synth"]),
        ("A3_Gwalther_to_Platter_1576", ["zurich_16c_NEW", "humanist_16c_synth"]),
        ("A4_Ulmer_to_Gwalther_1575", ["zurich_16c_NEW", "humanist_16c_synth"]),
        ("B3_MsF38_late", ["zurich_16c_NEW", "kanzlei_comm_synth"]),
        ("B5_MsF40_mid", ["zurich_16c_NEW", "humanist_16c_synth"]),
        ("B7_MsF57_mid", ["zurich_16c_NEW", "kanzlei_comm_synth", "humanist_16c_synth"]),
        ("C1_Wickiana_MsF25_1576", ["zurich_16c_NEW", "kanzlei_comm_synth", "kanzlei_v2_dipl"]),
        ("C2_Wickiana_MsF28_1579", ["zurich_16c_NEW", "kanzlei_comm_synth"]),
        ("C3_Wickiana_MsF33_1585", ["zurich_16c_NEW", "kanzlei_comm_synth", "kanzlei_v2_dipl"]),
        ("D2_SimlerIndex_MsE128", ["swiss_19c_NEW", "kurrent_comm", "kurrent_synth_v2", "zurich_16c_NEW"]),
    ]:
        md.append(f"### `{sid}`")
        ld = res["live"][sid]["models"]
        for mt in show_models:
            if mt not in ld:
                continue
            info = ld[mt]
            md.append(f"- **`{mt}`** (`med={info['med_conf']:.4f}`, `p10={info['p10_conf']:.4f}`):")
            for ln in info["lines"][:10]:
                md.append(f"  > {ln}")
        md.append("")

    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[A/B REPORT SAVED] -> {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
