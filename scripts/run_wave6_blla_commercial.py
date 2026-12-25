"""Train & Zero-Leakage A/B Evaluate Commercial-Safe `blla_wave6_commercial_cand.mlmodel`.

Follows `docs/FINETUNING_RECIPE.md` Recipe C & Lessons #1, #11, #12 strictly:
  - Fresh from stock Kraken `blla.mlmodel` (`Apache-2.0`)
  - Exact 4-channel output head (`--resize fail`, NEVER `--resize union`)
  - Radeon 890M ROCm GPU (`~/kraken-rocm-venv`, `-d cuda:0 --precision bf16-mixed`, `TORCH_COMPILE_DISABLE=1`)
  - Exports `~/kraken-models/blla_wave6_commercial_cand.mlmodel` (never overwrites `blla_wave5_commercial.mlmodel`!)
  - Evaluates head-to-head vs `stock_blla` AND `blla_wave5_commercial` on:
      1. All 3 frozen zero-leakage BLLA A/B packs (`gold20_arabic_regional`, `gold20_genizah_hebrew`, `s13_eval_german_bbaw_waterdamaged`)
      2. Weird-Layout Stress Suite (5 Basel `AN III 11` Catena pages region-separation & red-initial recall + `T-S NS J404` ruler rejection + `syriac_vatsir111_f20` 3-col + `csg_751` prose+3-col)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_wave4_blla_ab import PACKS, _run_batch
from rediscover.ocr.adapters.kraken_wsl import windows_to_wsl_path
from rediscover.ocr.eval_matrix import score_prediction_vs_gt

DATA_DIR = ROOT / "data/ft_blla_wave6_commercial"
OUT_JSON = ROOT / "data/eval/wave6_blla_commercial_ab.json"
OUT_MD = ROOT / "data/eval/wave6_blla_commercial_ab.md"
CAND_WSL = "/home/frohrweck/kraken-models/blla_wave6_commercial_cand.mlmodel"
WAVE5_WSL = "/home/frohrweck/kraken-models/blla_wave5_commercial.mlmodel"
ROCM_PY = "/home/frohrweck/kraken-rocm-venv/bin/python"

CATENA_PAGES = [
    ROOT / "data/scans" / f"dent_grk_ubb_AN_III_11_{p}" / "folio_0001.jpg"
    for p in ("p040", "p140", "p280", "p440", "p620")
]

STRESS_WSL_CODE = r'''
import json, sys
from pathlib import Path
from PIL import Image
import torch
import kraken
from kraken import blla
from kraken.lib import vgsl

req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
seg_dev = "cuda:0" if torch.cuda.is_available() else "cpu"

nets = {}
for sid, sp in req["models"].items():
    p = str(Path(kraken.__file__).parent / "blla.mlmodel") if sp == "STOCK" else sp
    nets[sid] = vgsl.TorchVGSLModel.load_model(p)

out = {}
for item in req["items"]:
    im = Image.open(item["wsl_img"]).convert("RGB")
    w, h = im.size
    out[item["id"]] = {}
    for sid, net in nets.items():
        seg = blla.segment(im, model=net, text_direction=item["tdir"], device=seg_dev)
        major_regs = 0
        for rt, rl in (seg.regions or {}).items():
            for r in rl:
                pts = getattr(r, "boundary", None) or []
                if pts:
                    xs = [int(p[0]) for p in pts]; ys = [int(p[1]) for p in pts]
                    if (max(xs) - min(xs)) * (max(ys) - min(ys)) > 10000:
                        major_regs += 1
        # Check for spurious baselines on bottom 15% ruler area (e.g. T-S NS J404)
        ruler_lines = 0
        for ln in seg.lines:
            pts = ln.boundary or ln.baseline or []
            if pts:
                ys = [p[1] for p in pts]
                if (sum(ys) / len(ys)) > h * 0.85:
                    ruler_lines += 1
        out[item["id"]][sid] = {
            "n_lines": len(seg.lines),
            "major_regions": major_regs,
            "ruler_lines_bot15": ruler_lines,
        }

Path(sys.argv[2]).write_text(json.dumps(out, indent=2), encoding="utf-8")
'''


def _run_wsl_train(epochs: int, lr: float) -> float:
    train_list = "train_wave6_220.txt"
    val_list = "val_wave6_34.txt"
    wsl_data = windows_to_wsl_path(DATA_DIR)
    work_dir = "/tmp/blla_wave6_comm_run"

    sh_path = DATA_DIR / "run_segtrain_wsl.sh"
    sh_code = f"""#!/usr/bin/env bash
set -euo pipefail
export HSA_ENABLE_DXG_DETECTION=1
export HSA_TOOLS_DISABLE_REGISTER=1
export MIOPEN_FIND_MODE=FAST
export TORCH_COMPILE_DISABLE=1

rm -rf "{work_dir}"
mkdir -p "{work_dir}"
trap 'rm -rf "{work_dir}"' EXIT

BLLA_BASE="$(/home/frohrweck/kraken-rocm-venv/bin/python -c 'import kraken, pathlib; print(pathlib.Path(kraken.__file__).parent / "blla.mlmodel")')"
echo "[BLLA Wave 6 Commercial] Base: $BLLA_BASE"
echo "[BLLA Wave 6 Commercial] Data: {wsl_data} ({train_list} / {val_list})"

cd "{wsl_data}"
/home/frohrweck/kraken-rocm-venv/bin/ketos -d cuda:0 --precision bf16-mixed --threads 4 --workers 2 -s 42 \\
  segtrain -f page -i "$BLLA_BASE" --resize fail \\
  -r {lr} --schedule cosine --cos-max {epochs} \\
  -q fixed -N {epochs} -F 1.0 \\
  -o "{work_dir}/blla_w6_comm" \\
  -t "{train_list}" -e "{val_list}"

BEST_CKPT="$(find "{work_dir}" -type f \\( -name "best_*.safetensors" -o -name "best_*.mlmodel" -o -name "*_best*" \\) 2>/dev/null | xargs -r ls -1t | head -n 1 || true)"
if [ -z "$BEST_CKPT" ]; then
  BEST_CKPT="$(find "{work_dir}" -type f \\( -name "*.safetensors" -o -name "*.mlmodel" \\) 2>/dev/null | xargs -r ls -1t | head -n 1 || true)"
fi
if [ -z "$BEST_CKPT" ]; then
  echo "[ERROR] No exported checkpoint found under {work_dir}:"
  find "{work_dir}" -maxdepth 3 -ls || true
  exit 2
fi
echo "[BLLA Wave 6 Commercial] Exporting $BEST_CKPT -> {CAND_WSL}"
rm -f "{CAND_WSL}"
if [[ "$BEST_CKPT" == *.mlmodel ]]; then
  cp -f "$BEST_CKPT" "{CAND_WSL}"
else
  /home/frohrweck/kraken-rocm-venv/bin/ketos convert -o "{CAND_WSL}" --weights-format coreml "$BEST_CKPT"
fi
ls -lh "{CAND_WSL}"
"""
    sh_path.write_text(sh_code.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    wsl_sh = windows_to_wsl_path(sh_path)
    t0 = time.perf_counter()
    proc = subprocess.run(["wsl", "-e", "bash", wsl_sh], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"BLLA Wave 6 training failed (rc={proc.returncode})")
    return time.perf_counter() - t0


def _evaluate_weird_layout_stress() -> dict[str, Any]:
    stress_items = [
        {"id": p.parent.name, "wsl_img": windows_to_wsl_path(p), "tdir": "horizontal-lr"}
        for p in CATENA_PAGES
        if p.exists()
    ]
    extras = [
        ("syriac_vatsir111_f20", ROOT / "data/scans/wild_sanity_check/syriac_vatsir111_f20.jpg", "horizontal-rl"),
        ("csg_751_p040", ROOT / "data/scans/dent_lat_csg_751_p040/folio_0001.jpg", "horizontal-lr"),
        ("csg_752_p080", ROOT / "data/scans/dent_lat_csg_752_p080/folio_0001.jpg", "horizontal-lr"),
        ("T-S_NS_J404_ruler", ROOT / "data/scans/join_pgp_565_partA/folio_0001.jpg", "horizontal-rl"),
        ("MS_Heb_d66_47_goblet", ROOT / "data/scans/join_pgp_576_partA/folio_0001.jpg", "horizontal-rl"),
    ]
    for iid, ep, td in extras:
        if ep.exists():
            stress_items.append({"id": iid, "wsl_img": windows_to_wsl_path(ep), "tdir": td})

    with tempfile.TemporaryDirectory(prefix="wave6_stress_") as td:
        tdp = Path(td)
        wpy = tdp / "stress.py"
        req = tdp / "req.json"
        out = tdp / "out.json"
        wpy.write_text(STRESS_WSL_CODE, encoding="utf-8", newline="\n")
        req.write_text(
            json.dumps(
                {
                    "models": {
                        "stock_blla": "STOCK",
                        "blla_wave5_commercial": WAVE5_WSL,
                        "blla_wave6_commercial_cand": CAND_WSL,
                    },
                    "items": stress_items,
                }
            ),
            encoding="utf-8",
        )
        cmd = [
            "wsl", "-e", "bash", "-lc",
            f'HSA_ENABLE_DXG_DETECTION=1 HSA_TOOLS_DISABLE_REGISTER=1 MIOPEN_FIND_MODE=FAST TORCH_COMPILE_DISABLE=1 '
            f'{ROCM_PY} "{windows_to_wsl_path(wpy)}" "{windows_to_wsl_path(req)}" "{windows_to_wsl_path(out)}"'
        ]
        subprocess.run(cmd, check=True)
        return json.loads(out.read_text(encoding="utf-8"))


def _evaluate_ab() -> dict[str, Any]:
    report: dict[str, Any] = {"candidate": CAND_WSL, "packs": {}, "stress": {}}
    md_lines = [
        "# Wave 6 Commercial-Safe BLLA (`blla_wave6_commercial_cand`, `CC-BY-4.0`) — Zero-Leakage A/B Scorecard",
        "",
        "## 1. Frozen Held-Out Zero-Leakage Packs",
        "",
        "| Eval Pack | N | Stock `blla` tri_f1 | Wave 5 Comm `blla` tri_f1 | **Wave 6 Cand `blla` tri_f1** | Δ vs Stock | Δ vs W5 | GT Hits (Stock → W5 → W6) | W/L/T vs Stock | W/L/T vs W5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pack in PACKS:
        pid = pack["pack_id"]
        mf = json.loads((ROOT / pack["manifest"]).read_text(encoding="utf-8"))
        raw_items = mf.get("items", mf) if isinstance(mf, dict) else mf
        items = []
        gt_map = {}
        for it in raw_items:
            iid = str(it.get("item_id") or it.get("id") or Path(it["image_path"]).stem)
            img_p = ROOT / it["image_path"] if not Path(it["image_path"]).is_absolute() else Path(it["image_path"])
            items.append({"item_id": iid, "image_path": str(img_p)})
            gt_map[iid] = str(it.get("gt_text") or it.get("ground_truth") or "")

        print(f"\n[A/B Eval] {pid} (N={len(items)})...")
        res_stock = _run_batch("STOCK", pack["rec_model"], pack["text_direction"], items)
        res_w5 = _run_batch(WAVE5_WSL, pack["rec_model"], pack["text_direction"], items)
        res_w6 = _run_batch(CAND_WSL, pack["rec_model"], pack["text_direction"], items)

        def _agg(res_map: dict) -> tuple[float, float, int, dict[str, float]]:
            tf1s, cers, hits = [], [], 0
            per_item: dict[str, float] = {}
            for iid, gt in gt_map.items():
                pred = (res_map.get(iid) or {}).get("text", "")
                sc = score_prediction_vs_gt(pred, gt, pack["script"])
                tf1 = float(sc.get("tri_f1", 0.0))
                tf1s.append(tf1)
                cers.append(float(sc.get("skel_cer", 1.0)))
                hits += int(sc.get("gt_word_hits", 0))
                per_item[iid] = tf1
            return (
                sum(tf1s) / max(1, len(tf1s)),
                sum(cers) / max(1, len(cers)),
                hits,
                per_item,
            )

        st_f1, st_cer, st_hits, st_map = _agg(res_stock)
        w5_f1, w5_cer, w5_hits, w5_map = _agg(res_w5)
        w6_f1, w6_cer, w6_hits, w6_map = _agg(res_w6)

        def _wlt(a: dict[str, float], b: dict[str, float]) -> str:
            w = sum(1 for k in a if a[k] > b[k] + 0.005)
            l = sum(1 for k in a if a[k] < b[k] - 0.005)
            t = len(a) - w - l
            return f"{w}W/{l}L/{t}T"

        wlt_st = _wlt(w6_map, st_map)
        wlt_w5 = _wlt(w6_map, w5_map)
        report["packs"][pid] = {
            "n": len(items),
            "stock": {"tri_f1": round(st_f1, 4), "skel_cer": round(st_cer, 4), "gt_hits": st_hits},
            "wave5_comm": {"tri_f1": round(w5_f1, 4), "skel_cer": round(w5_cer, 4), "gt_hits": w5_hits},
            "wave6_cand": {"tri_f1": round(w6_f1, 4), "skel_cer": round(w6_cer, 4), "gt_hits": w6_hits},
            "delta_vs_stock": round(w6_f1 - st_f1, 4),
            "delta_vs_w5": round(w6_f1 - w5_f1, 4),
            "wlt_vs_stock": wlt_st,
            "wlt_vs_w5": wlt_w5,
        }
        md_lines.append(
            f"| `{pid}` | {len(items)} | {st_f1:.4f} | {w5_f1:.4f} | **{w6_f1:.4f}** | "
            f"{w6_f1 - st_f1:+.4f} | {w6_f1 - w5_f1:+.4f} | {st_hits} → {w5_hits} → **{w6_hits}** | {wlt_st} | {wlt_w5} |"
        )
        print(
            f"  {pid}: stock={st_f1:.4f} ({st_hits}) | w5={w5_f1:.4f} ({w5_hits}) | "
            f"w6={w6_f1:.4f} ({w6_hits}) | Δst={w6_f1-st_f1:+.4f} | Δw5={w6_f1-w5_f1:+.4f} | {wlt_st} / {wlt_w5}"
        )

    print("\n[Weird-Layout Stress Suite] Evaluating Catena region separation, 3-col, diagram & ruler rejection...")
    stress = _evaluate_weird_layout_stress()
    report["stress"] = stress
    md_lines += [
        "",
        "## 2. Weird-Layout Stress Suite (Region Separation & Ruler Rejection)",
        "",
        "| Manuscript | Stock `blla` (regs / lines / bot15) | Wave 5 Comm (regs / lines / bot15) | **Wave 6 Cand (regs / lines / bot15)** |",
        "|---|---|---|---|",
    ]
    for iid, row in stress.items():
        s0 = row["stock_blla"]
        s5 = row["blla_wave5_commercial"]
        s6 = row["blla_wave6_commercial_cand"]
        md_lines.append(
            f"| `{iid}` | {s0['major_regions']} / {s0['n_lines']} / {s0['ruler_lines_bot15']} | "
            f"{s5['major_regions']} / {s5['n_lines']} / {s5['ruler_lines_bot15']} | "
            f"**{s6['major_regions']} / {s6['n_lines']} / {s6['ruler_lines_bot15']}** |"
        )
        print(
            f"  {iid:28s}: stock={s0['major_regions']}r/{s0['n_lines']}l | "
            f"w5={s5['major_regions']}r/{s5['n_lines']}l | w6={s6['major_regions']}r/{s6['n_lines']}l (bot15={s6['ruler_lines_bot15']})"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved scorecard: {OUT_MD}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    if not args.eval_only:
        sec = _run_wsl_train(epochs=args.epochs, lr=args.lr)
        print(f"\n[DONE] BLLA Wave 6 Commercial training finished in {sec/60.0:.1f} min")
    _evaluate_ab()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
